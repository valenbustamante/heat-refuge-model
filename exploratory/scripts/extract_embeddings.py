# Archived experiment from the original project (see exploratory/README.md).
# It reads the original project layout, not this repository's data/ folder.
import json
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision.models as tvm

ROOT = Path(".")  # the original project root; see exploratory/README.md
INPUT = ROOT / "data" / "file5.json"
IDENTITIES = ROOT / "data" / "annotators.csv"
SHEET = ROOT / "data" / "selected.xlsx"
OUT = ROOT / "modeling" / "embeddings"
VF = ['frac_tree', 'frac_vegetation', 'frac_open_sky', 'frac_street',
      'frac_sidewalk', 'frac_building', 'frac_vehicle', 'frac_urban_furniture',
      'frac_shade_structure', 'frac_water', 'sky_blue', 'ground_shadow']
LABELS = ['Poor/Limited', 'Moderate', 'Good/Excellent']
MERGE = {'Poor': 'Poor/Limited', 'Limited': 'Poor/Limited', 'Moderate': 'Moderate',
         'Good': 'Good/Excellent', 'Excellent': 'Good/Excellent'}
PROB_COLS = [f'prob_{i}' for i in range(1, 4)]


def build_targets():
    tasks = json.loads(INPUT.read_text(encoding='utf-8'))
    images, votes = [], []
    for task in tasks:
        if task['id'] in {2}:
            continue
        d = task.get('data') or {}
        images.append({'task_id': task['id'], 'image_id': d.get('image_id'), 'filename': d.get('filename')})
        for ann in task.get('annotations', []):
            if ann.get('was_cancelled'):
                continue
            rs = [r for r in ann.get('result', []) if r.get('from_name') == 'rating']
            if len(rs) != 1 or len(rs[0].get('value', {}).get('choices', [])) != 1:
                continue
            raw = rs[0]['value']['choices'][0]
            if raw not in MERGE or ann.get('completed_by') is None:
                continue
            votes.append({'task_id': task['id'], 'user_id': str(ann['completed_by']), 'label': MERGE[raw]})
    images, votes = pd.DataFrame(images), pd.DataFrame(votes)
    votes = votes.drop_duplicates(['task_id', 'user_id'], keep='last')
    users = pd.read_csv(IDENTITIES, dtype=str).fillna('')
    users['user_id'] = users.user_id.str.strip()
    users['email'] = users.email.str.strip().str.casefold()
    users = users.loc[users.user_id.ne('')].drop_duplicates('user_id')
    votes = votes.merge(users[['user_id', 'email']], on='user_id', validate='many_to_one')
    elig = votes.groupby('task_id').size().loc[lambda s: s.eq(5)].index
    votes = votes.loc[votes.task_id.isin(elig)].copy()
    images = images.loc[images.task_id.isin(elig)].copy()
    counts = pd.crosstab(votes.task_id, votes.label).reindex(index=images.task_id, columns=LABELS, fill_value=0)
    top = counts.max(axis=1)
    ut = counts.eq(top, axis=0).sum(axis=1).eq(1)
    t = images.merge((counts.div(5).set_axis(PROB_COLS, axis=1)).reset_index(), on='task_id')
    t['hard_label'] = np.where(ut, counts.idxmax(axis=1), None)
    t['expected_score'] = t[PROB_COLS].to_numpy().dot(np.arange(1, 4))
    t['scoreLabel'] = np.floor(t.expected_score + 0.5).map(dict(enumerate(LABELS, start=1)))
    t['hybrid'] = t.hard_label.fillna(t.scoreLabel)
    t['label'] = t['hybrid']
    sel = pd.read_excel(SHEET)
    sel['filename'] = sel['file'].astype(str).str.rsplit('/', n=1).str[-1]
    t = t.merge(sel[['filename'] + VF], on='filename')
    t[VF] = t[VF].apply(pd.to_numeric, errors='coerce')
    t['image_path'] = t.filename.map(lambda n: str(ROOT / 'images' / n))
    return t.loc[t.label.notna()].sort_values('image_id').reset_index(drop=True)


class ImgDS(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
        return self.tf(im)


def extract(paths, model, transform, batch=32):
    model.eval()
    dl = DataLoader(ImgDS(paths, transform), batch_size=batch, num_workers=0)
    feats = []
    with torch.no_grad():
        for xb in dl:
            xb = xb.cuda()
            f = model(xb).cpu().numpy()
            feats.append(f)
    return np.concatenate(feats, axis=0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = build_targets()
    paths = t['image_path'].tolist()
    print("images:", len(paths))

    # DINOv2 ViT-B/14
    dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14').cuda().eval()
    dino_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dino_feats = extract(paths, dino, dino_tf)
    print("dino feats:", dino_feats.shape)

    # ResNet50
    class R50(torch.nn.Module):
        def __init__(self):
            super().__init__()
            base = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
            self.body = torch.nn.Sequential(*list(base.children())[:-1])  # drop fc

        def forward(self, x):
            return self.body(x).flatten(1)

    r50 = R50().cuda().eval()
    r50_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    r50_feats = extract(paths, r50, r50_tf)
    print("r50 feats:", r50_feats.shape)

    np.savez(OUT / "embeddings.npz",
             image_id=np.array(t['image_id'].tolist()),
             dino=dino_feats.astype(np.float32),
             r50=r50_feats.astype(np.float32))
    print("saved to", OUT / "embeddings.npz")


if __name__ == '__main__':
    main()
