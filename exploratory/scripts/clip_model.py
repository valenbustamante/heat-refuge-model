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
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(".")  # the original project root; see exploratory/README.md
INPUT = ROOT / "data" / "file5.json"
IDENTITIES = ROOT / "data" / "annotators.csv"
SHEET = ROOT / "data" / "selected.xlsx"
SOLUTION = ROOT / "modeling" / "private" / "3_class_hybrid" / "solution.csv"
IMAGES = ROOT / "images"
SEED = 304
LABELS = ['Poor/Limited', 'Moderate', 'Good/Excellent']
CODE = {l: i for i, l in enumerate(LABELS)}
MERGE = {'Poor': 'Poor/Limited', 'Limited': 'Poor/Limited', 'Moderate': 'Moderate',
         'Good': 'Good/Excellent', 'Excellent': 'Good/Excellent'}
PROB_COLS = [f'prob_{i}' for i in range(1, 4)]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

PROMPTS = {
    0: ["a hot exposed street with no shade", "paved surface in direct sunlight",
        "an urban place with no relief from the heat", "a bare unshaded sidewalk"],
    1: ["a partly shaded urban street", "a place with some trees and partial shade",
        "a moderately comfortable outdoor place"],
    2: ["a cool shady tree-covered park", "a lush green place with shade and water",
        "a comfortable shaded refuge from the heat", "a verdant park with heavy tree canopy"],
}


def build_split():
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
    t['y'] = t['label'].map(CODE)
    t['path'] = t['filename'].map(lambda n: str(IMAGES / n))
    t = t.loc[t.label.notna()].copy()
    tp, te = train_test_split(t, test_size=0.20, stratify=t.label, random_state=SEED)
    tr, va = train_test_split(tp, test_size=0.15 / 0.80, stratify=tp.label, random_state=SEED)
    for s in (tr, va, te):
        s.sort_values('image_id', inplace=True)
    return tr, va, te


def mf(y, p):
    return f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0)


def encode_images(model, proc, paths, batch=32):
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = []
            for p in paths[i:i + batch]:
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im).convert('RGB')
                imgs.append(im)
            inp = proc(images=imgs, return_tensors='pt').to(DEVICE)
            f = model.get_image_features(**inp).pooler_output
            f = f / f.norm(dim=-1, keepdim=True)
            feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    print("DEVICE:", DEVICE)
    for clip_name in ["openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14"]:
        print(f"\n===== {clip_name} =====")
        model = CLIPModel.from_pretrained(clip_name).to(DEVICE).eval()
        proc = CLIPProcessor.from_pretrained(clip_name)

        tr, va, te = build_split()
        tv = pd.concat([tr, va], ignore_index=True)
        sol = pd.read_csv(SOLUTION, dtype=str)
        priv = sol['Usage'].eq('Private').to_numpy()
        y_te = te['y'].to_numpy()
        y_tv = tv['y'].to_numpy()

        all_paths = tv['path'].tolist() + te['path'].tolist()
        all_feats = encode_images(model, proc, all_paths)
        F_tv = all_feats[:len(tv)]
        F_te = all_feats[len(tv):]

        # zero-shot text embeddings
        text_feats = []
        for c in range(3):
            inp = proc(text=PROMPTS[c], return_tensors='pt', padding=True, truncation=True).to(DEVICE)
            f = model.get_text_features(**inp).pooler_output
            f = f / f.norm(dim=-1, keepdim=True)
            text_feats.append(f.mean(dim=0, keepdim=True))
        T = torch.cat(text_feats, dim=0).detach().cpu().numpy()  # 3 x D

        # zero-shot: cosine similarity
        sim = F_te @ T.T
        zs_pred = sim.argmax(1)
        print(f"zero-shot      test_mf={mf(y_te, zs_pred):.4f} priv_mf={mf(y_te[priv], zs_pred[priv]):.4f} acc={accuracy_score(y_te, zs_pred):.4f}")

        # linear probe (logistic) on frozen CLIP features
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED))
        probe.fit(F_tv, y_tv)
        lp = probe.predict(F_te)
        print(f"linear probe   test_mf={mf(y_te, lp):.4f} priv_mf={mf(y_te[priv], lp[priv]):.4f} acc={accuracy_score(y_te, lp):.4f}")

        # CV of linear probe
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
        cv = []
        for a, b in rskf.split(F_tv, y_tv):
            p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED))
            p.fit(F_tv[a], y_tv[a]); cv.append(mf(y_tv[b], p.predict(F_tv[b])))
        print(f"linear probe   cv_mf={np.mean(cv):.4f} +- {np.std(cv):.4f}")

        np.savez(ROOT / "modeling" / "embeddings" / f"clip_{clip_name.split('/')[-1]}.npz",
                 image_id=np.array(tv['image_id'].tolist() + te['image_id'].tolist()),
                 feats=all_feats.astype(np.float32))


if __name__ == '__main__':
    main()
