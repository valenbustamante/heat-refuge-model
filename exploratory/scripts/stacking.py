# Archived experiment from the original project (see exploratory/README.md).
# It reads the original project layout, not this repository's data/ folder.
import json
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

ROOT = Path(".")  # the original project root; see exploratory/README.md
INPUT = ROOT / "data" / "file5.json"
IDENTITIES = ROOT / "data" / "annotators.csv"
SHEET = ROOT / "data" / "selected.xlsx"
SOLUTION = ROOT / "modeling" / "private" / "3_class_hybrid" / "solution.csv"
EMB = ROOT / "modeling" / "embeddings" / "embeddings.npz"
CLIP_B = ROOT / "modeling" / "embeddings" / "clip_clip-vit-base-patch32.npz"
SEED = 304
VF = ['frac_tree', 'frac_vegetation', 'frac_open_sky', 'frac_street',
      'frac_sidewalk', 'frac_building', 'frac_vehicle', 'frac_urban_furniture',
      'frac_shade_structure', 'frac_water', 'sky_blue', 'ground_shadow']
LABELS = ['Poor/Limited', 'Moderate', 'Good/Excellent']
CODE = {l: i for i, l in enumerate(LABELS)}
MERGE = {'Poor': 'Poor/Limited', 'Limited': 'Poor/Limited', 'Moderate': 'Moderate',
         'Good': 'Good/Excellent', 'Excellent': 'Good/Excellent'}
PROB_COLS = [f'prob_{i}' for i in range(1, 4)]


def build():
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
    t = t.loc[t.label.notna()].copy()
    tp, te = train_test_split(t, test_size=0.20, stratify=t.label, random_state=SEED)
    tr, va = train_test_split(tp, test_size=0.15 / 0.80, stratify=tp.label, random_state=SEED)
    for s in (tr, va, te):
        s.sort_values('image_id', inplace=True)
    return tr, va, te


def mf(y, p):
    return f1_score(y, p, labels=[0, 1, 2], average='macro', zero_division=0)


def main():
    tr, va, te = build()
    tv = pd.concat([tr, va], ignore_index=True)
    sol = pd.read_csv(SOLUTION, dtype=str)
    priv = sol['Usage'].eq('Private').to_numpy()
    y_te = te['label'].map(CODE).to_numpy()
    y_tv = tv['label'].map(CODE).to_numpy()

    dino = np.load(EMB)
    id2idx = {iid: k for k, iid in enumerate(dino['image_id'])}
    dino_f, r50_f = dino['dino'], dino['r50']
    clip = np.load(CLIP_B)
    clip_id2idx = {iid: k for k, iid in enumerate(clip['image_id'])}
    clip_f = clip['feats']

    def get(emb, id2, iids):
        return np.stack([emb[id2[iid]] for iid in iids])

    Xtab_tv = SimpleImputer(strategy='median').fit_transform(tv[VF].to_numpy(np.float64))
    Xtab_te = SimpleImputer(strategy='median').fit_transform(te[VF].to_numpy(np.float64))
    dino_tv, dino_te = get(dino_f, id2idx, tv['image_id']), get(dino_f, id2idx, te['image_id'])
    r50_tv, r50_te = get(r50_f, id2idx, tv['image_id']), get(r50_f, id2idx, te['image_id'])
    clip_tv, clip_te = get(clip_f, clip_id2idx, tv['image_id']), get(clip_f, clip_id2idx, te['image_id'])

    def pca(Xtr, Xte, n):
        p = PCA(n_components=n, random_state=SEED)
        allx = np.vstack([Xtr, Xte]); p.fit(allx)
        return p.transform(Xtr), p.transform(Xte)

    dino_tv128, dino_te128 = pca(dino_tv, dino_te, 128)
    clip_tv128, clip_te128 = pca(clip_tv, clip_te, 128)
    r50_tv128, r50_te128 = pca(r50_tv, r50_te, 128)

    def ev(est, Xtv, Xte, name):
        est.fit(Xtv, y_tv)
        p = est.predict(Xte)
        print(f"{name:30s} test_mf={mf(y_te,p):.4f} priv_mf={mf(y_te[priv],p[priv]):.4f} acc={accuracy_score(y_te,p):.4f}")

    def lgbm():
        return lgb.LGBMClassifier(n_estimators=400, num_leaves=15, learning_rate=0.05, class_weight='balanced',
                                  random_state=42, verbose=-1, n_jobs=-1)

    print("=== nonlinear GBMs on combined features ===")
    import xgboost as xgb
    combos = {
        'lgb_tab': (lgbm(), Xtab_tv, Xtab_te),
        'lgb_tab+dino128': (lgbm(), np.hstack([Xtab_tv, dino_tv128]), np.hstack([Xtab_te, dino_te128])),
        'lgb_tab+clip128': (lgbm(), np.hstack([Xtab_tv, clip_tv128]), np.hstack([Xtab_te, clip_te128])),
        'lgb_tab+r50_128': (lgbm(), np.hstack([Xtab_tv, r50_tv128]), np.hstack([Xtab_te, r50_te128])),
        'lgb_all': (lgbm(), np.hstack([Xtab_tv, dino_tv128, clip_tv128, r50_tv128]),
                    np.hstack([Xtab_te, dino_te128, clip_te128, r50_te128])),
        'xgb_all': (xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric='mlogloss', random_state=42, n_jobs=-1),
                    np.hstack([Xtab_tv, dino_tv128, clip_tv128, r50_tv128]),
                    np.hstack([Xtab_te, dino_te128, clip_te128, r50_te128])),
    }
    for name, (est, Xtv, Xte) in combos.items():
        ev(est, Xtv, Xte, name)

    # ---- stacking ----
    print("\n=== stacking (logistic meta on OOF probs) ===")
    base = {
        'rf_tab': (RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features=0.7, class_weight='balanced', random_state=42, n_jobs=-1), Xtab_tv, Xtab_te),
        'lr_dino': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)), dino_tv128, dino_te128),
        'lr_clip': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)), clip_tv128, clip_te128),
        'lr_r50': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)), r50_tv128, r50_te128),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = {n: np.zeros((len(y_tv), 3)) for n in base}
    test_prob = {}
    for n, (est, Xtv, Xte) in base.items():
        est.fit(Xtv, y_tv)
        test_prob[n] = est.predict_proba(Xte)
        for a, b in skf.split(Xtv, y_tv):
            m = clone(est); m.fit(Xtv[a], y_tv[a]); oof[n][b] = m.predict_proba(Xtv[b])

    Xm_oof = np.hstack([oof[n] for n in base])
    Xm_test = np.hstack([test_prob[n] for n in base])
    meta = LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)
    meta.fit(Xm_oof, y_tv)
    pm = meta.predict(Xm_test)
    print(f"stack_logistic  test_mf={mf(y_te,pm):.4f} priv_mf={mf(y_te[priv],pm[priv]):.4f} acc={accuracy_score(y_te,pm):.4f}")

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    cv = []
    for a, b in rskf.split(Xm_oof, y_tv):
        mm = LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)
        mm.fit(Xm_oof[a], y_tv[a]); cv.append(mf(y_tv[b], mm.predict(Xm_oof[b])))
    print(f"stack_logistic  cv_mf={np.mean(cv):.4f} +- {np.std(cv):.4f}")


if __name__ == '__main__':
    main()
