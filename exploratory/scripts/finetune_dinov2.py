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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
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
        self.df = df.reset_index(drop=True); self.tf = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(row['path']) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
        return self.tf(im), int(row['y'])


def macro_f1(y, p):
    return f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0)


def predict(model, df, tf, tta=False, batch=32):
    model.eval()
    dl = DataLoader(DS(df, tf), batch_size=batch, shuffle=False)
    ps = []
    with torch.no_grad():
        for xb, _ in dl:
            xb = xb.to(DEVICE)
            p = torch.softmax(model(xb), 1)
            if tta:
                p = (p + torch.softmax(model(torch.flip(xb, dims=[3])), 1)) / 2
            ps.append(p.cpu().numpy())
    return np.concatenate(ps)


def evaluate(model, df, tf, tta=True):
    y = df['y'].to_numpy(); p = predict(model, df, tf, tta).argmax(1)
    return macro_f1(y, p), accuracy_score(y, p)


def load_dinov2_head():
    m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
    m.head = nn.Sequential(nn.Linear(768, 3))
    return m


def train(seed, epochs=25, lr=1e-4, unfreeze_last=4, batch=16):
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va, te = build_split()

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(), NORM])
    eval_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), NORM])

    tr_dl = DataLoader(DS(tr, train_tf), batch_size=batch, shuffle=True, drop_last=True)
    model = load_dinov2_head().to(DEVICE)

    # unfreeze last N blocks + head
    if unfreeze_last > 0:
        for blk in model.blocks[-unfreeze_last:]:
            for p in blk.parameters():
                p.requires_grad = True
    for p in model.head.parameters():
        p.requires_grad = True

    counts = tr['y'].value_counts().sort_index()
    w = torch.tensor([1.0 / counts.get(i, 1) for i in range(3)], dtype=torch.float32).to(DEVICE)
    w = w / w.sum() * 3
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # EMA / weight averaging
    ema_state = {k: v.clone() for k, v in model.state_dict().items()}
    ema_decay = 0.999
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for k in ema_state:
                    ema_state[k].mul_(ema_decay).add_(model.state_dict()[k], alpha=1 - ema_decay)
        sched.step()

    model.load_state_dict(ema_state)
    vm, va_acc = evaluate(model, va, eval_tf, tta=True)
    tm, ta_acc = evaluate(model, te, eval_tf, tta=True)
    # private
    sol = pd.read_csv(SOLUTION, dtype=str); priv = sol['Usage'].eq('Private').to_numpy()
    y_te = te['y'].to_numpy(); p_te = predict(model, te, eval_tf, tta=True).argmax(1)
    pm = macro_f1(y_te[priv], p_te[priv])
    print(f"[dinov2-ft] seed={seed} unfreeze={unfreeze_last} val_mf={vm:.4f} test_mf={tm:.4f} priv_mf={pm:.4f} acc={ta_acc:.4f}")
    return tm, pm


if __name__ == '__main__':
    print("DEVICE:", DEVICE)
    for seed in (42, 304):
        train(seed, epochs=25, lr=1e-4, unfreeze_last=4, batch=16)
