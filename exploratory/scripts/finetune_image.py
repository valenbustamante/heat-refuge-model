# Archived experiment from the original project (see exploratory/README.md).
# It reads the original project layout, not this repository's data/ folder.
import json
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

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


NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class DS(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.tf = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(row['path']) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
        return self.tf(im), int(row['y'])


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=[0, 1, 2], average='macro', zero_division=0)


def predict_proba(model, df, transform, tta=False, batch=64):
    model.eval()
    ds = DS(df, transform)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    probs = []
    with torch.no_grad():
        for xb, _ in dl:
            xb = xb.to(DEVICE)
            p = torch.softmax(model(xb), dim=1)
            if tta:
                pf = torch.softmax(model(torch.flip(xb, dims=[3])), dim=1)
                p = (p + pf) / 2
            probs.append(p.cpu().numpy())
    return np.concatenate(probs, axis=0)


def evaluate(model, df, transform, tta=False):
    y = df['y'].to_numpy()
    probs = predict_proba(model, df, transform, tta=tta)
    pred = probs.argmax(1)
    return macro_f1(y, pred), accuracy_score(y, pred), probs


def make_backbone(name):
    if name == 'resnet50':
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, 3)
        return m
    if name == 'resnet18':
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, 3)
        return m
    raise ValueError(name)


def train(backbone_name, epochs=30, lr=1e-4, wd=1e-4, batch=32, seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, te = build_split()

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(), NORM,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), NORM,
    ])

    tr_dl = DataLoader(DS(tr, train_tf), batch_size=batch, shuffle=True, num_workers=0, drop_last=True)
    va_dl = DataLoader(DS(va, eval_tf), batch_size=batch, shuffle=False, num_workers=0)

    model = make_backbone(backbone_name).to(DEVICE)
    # class weights
    counts = tr['y'].value_counts().sort_index()
    w = torch.tensor([1.0 / counts.get(i, 1) for i in range(3)], dtype=torch.float32).to(DEVICE)
    w = w / w.sum() * 3
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_mf = -1
    best_state = None
    patience, bad = 6, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        # val
        model.eval()
        yv, pv = [], []
        with torch.no_grad():
            for xb, yb in va_dl:
                xb = xb.to(DEVICE)
                pv.append(torch.softmax(model(xb), 1).cpu().numpy())
                yv.append(yb.numpy())
        pv = np.concatenate(pv).argmax(1)
        yv = np.concatenate(yv)
        vm = macro_f1(yv, pv)
        if vm > best_val_mf:
            best_val_mf = vm
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    test_mf, test_acc, probs = evaluate(model, te, eval_tf, tta=True)
    test_mf_notta, _, _ = evaluate(model, te, eval_tf, tta=False)
    sol = pd.read_csv(SOLUTION, dtype=str)
    priv = sol['Usage'].eq('Private').to_numpy()
    y_te = te['y'].to_numpy()
    priv_mf = macro_f1(y_te[priv], probs.argmax(1)[priv])
    print(f"[{backbone_name}] seed={seed} val_mf={best_val_mf:.4f} "
          f"test_mf={test_mf:.4f} (noTTA={test_mf_notta:.4f}) priv_mf={priv_mf:.4f} acc={test_acc:.4f}")
    return dict(val_mf=best_val_mf, test_mf=test_mf, test_mf_notta=test_mf_notta, priv_mf=priv_mf, acc=test_acc)


if __name__ == '__main__':
    print("DEVICE:", DEVICE)
    for name in ['resnet50', 'resnet18']:
        for seed in [42, 304]:
            train(name, epochs=30, lr=1e-4, wd=1e-4, batch=32, seed=seed)
