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
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, Normalizer
import lightgbm as lgb

ROOT = Path(".")  # the original project root; see exploratory/README.md
INPUT = ROOT / "data" / "file5.json"
IDENTITIES = ROOT / "data" / "annotators.csv"
SHEET = ROOT / "data" / "selected.xlsx"
SOLUTION = ROOT / "modeling" / "private" / "3_class_hybrid" / "solution.csv"
EMB = ROOT / "modeling" / "embeddings" / "embeddings.npz"
CLIP_B = ROOT / "modeling" / "embeddings" / "clip_clip-vit-base-patch32.npz"
CLIP_L = ROOT / "modeling" / "embeddings" / "clip_clip-vit-large-patch14.npz"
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

    def loadnpz(p):
        d = np.load(p)
        return {iid: k for k, iid in enumerate(d['image_id'])}, d

    dino_idx, dino = loadnpz(EMB)
    clipb_idx, clipb = loadnpz(CLIP_B)
    clipl_idx, clipl = loadnpz(CLIP_L)

    def get(feats, idx, iids):
        return np.stack([feats[idx[iid]] for iid in iids])

    Xtab_tv = SimpleImputer(strategy='median').fit_transform(tv[VF].to_numpy(np.float64))
    Xtab_te = SimpleImputer(strategy='median').fit_transform(te[VF].to_numpy(np.float64))
    dino_tv, dino_te = get(dino['dino'], dino_idx, tv['image_id']), get(dino['dino'], dino_idx, te['image_id'])
    r50_tv, r50_te = get(dino['r50'], dino_idx, tv['image_id']), get(dino['r50'], dino_idx, te['image_id'])
    clipb_tv, clipb_te = get(clipb['feats'], clipb_idx, tv['image_id']), get(clipb['feats'], clipb_idx, te['image_id'])
    clipl_tv, clipl_te = get(clipl['feats'], clipl_idx, tv['image_id']), get(clipl['feats'], clipl_idx, te['image_id'])

    def report(name, y_te, pred):
        print(f"{name:32s} test_mf={mf(y_te,pred):.4f} priv_mf={mf(y_te[priv],pred[priv]):.4f} acc={accuracy_score(y_te,pred):.4f}")

    print("=== k-NN on embeddings (cosine) ===")
    for name, Ftv, Fte in [('knn_dino', dino_tv, dino_te), ('knn_clipB', clipb_tv, clipb_te),
                           ('knn_clipL', clipl_tv, clipl_te), ('knn_r50', r50_tv, r50_te)]:
        for k in (1, 3, 5, 10, 20):
            m = make_pipeline(StandardScaler(), Normalizer(), KNeighborsClassifier(n_neighbors=k, metric='cosine', weights='distance'))
            m.fit(Ftv, y_tv); p = m.predict(Fte)
            print(f"{name}_k{k:2d}  test_mf={mf(y_te,p):.4f} priv_mf={mf(y_te[priv],p[priv]):.4f} acc={accuracy_score(y_te,p):.4f}")

    print("\n=== nearest centroid (cosine) ===")
    for name, Ftv, Fte in [('nc_dino', dino_tv, dino_te), ('nc_clipB', clipb_tv, clipb_te)]:
        m = make_pipeline(StandardScaler(), NearestCentroid())
        m.fit(Ftv, y_tv); p = m.predict(Fte)
        print(f"{name}  test_mf={mf(y_te,p):.4f} priv_mf={mf(y_te[priv],p[priv]):.4f} acc={accuracy_score(y_te,p):.4f}")

    # ---- GBM stacking meta-model ----
    print("\n=== GBM stacking meta ===")
    base = {
        'rf_tab': (RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features=0.7, class_weight='balanced', random_state=42, n_jobs=-1), Xtab_tv, Xtab_te),
        'lr_dino': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)), dino_tv, dino_te),
        'lr_clipb': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)), clipb_tv, clipb_te),
        'lr_clipl': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)), clipl_tv, clipl_te),
        'lr_r50': (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)), r50_tv, r50_te),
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
    for meta_name, meta in [
        ('lgbm', lgb.LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1)),
        ('logreg', LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)),
        ('rf', RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight='balanced', random_state=42, n_jobs=-1)),
    ]:
        meta.fit(Xm_oof, y_tv)
        p = meta.predict(Xm_test)
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
        cv = []
        for a, b in rskf.split(Xm_oof, y_tv):
            mm = clone(meta); mm.fit(Xm_oof[a], y_tv[a]); cv.append(mf(y_tv[b], mm.predict(Xm_oof[b])))
        print(f"stack_{meta_name:6s} test_mf={mf(y_te,p):.4f} priv_mf={mf(y_te[priv],p[priv]):.4f} cv_mf={np.mean(cv):.4f}")


if __name__ == '__main__':
    main()
