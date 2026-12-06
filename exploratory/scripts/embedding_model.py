# Archived experiment from the original project (see exploratory/README.md).
# It reads the original project layout, not this repository's data/ folder.
import json
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(".")  # the original project root; see exploratory/README.md
INPUT = ROOT / "data" / "file5.json"
IDENTITIES = ROOT / "data" / "annotators.csv"
SHEET = ROOT / "data" / "selected.xlsx"
SOLUTION = ROOT / "modeling" / "private" / "3_class_hybrid" / "solution.csv"
EMB = ROOT / "modeling" / "embeddings" / "embeddings.npz"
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

    emb = np.load(EMB)
    id2idx = {iid: k for k, iid in enumerate(emb['image_id'])}
    dino = emb['dino']
    r50 = emb['r50']

    def tab_mat(df):
        return SimpleImputer(strategy='median').fit_transform(df[VF].to_numpy(np.float64))

    def emb_mat(df, key):
        return np.stack([emb[key][id2idx[iid]] for iid in df['image_id']])

    Xtab_tv, Xtab_te = tab_mat(tv), tab_mat(te)
    dino_tv, dino_te = emb_mat(tv, 'dino'), emb_mat(te, 'dino')
    r50_tv, r50_te = emb_mat(tv, 'r50'), emb_mat(te, 'r50')

    def make_clf(emb_arr_tv, emb_arr_te, n_pca, clf):
        pre = ColumnTransformer([
            ('tab', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), list(range(12))),
            ('emb', Pipeline([('sc', StandardScaler()), ('pca', PCA(n_components=n_pca, random_state=SEED))]), list(range(12, 12 + emb_arr_tv.shape[1]))),
        ])
        return Pipeline([('pre', pre), ('clf', clf)])

    def cv_mf(clf, X, y, n_splits=5, n_repeats=3):
        rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
        sc = []
        for a, b in rskf.split(X, y):
            m = clone(clf); m.fit(X[a], y[a]); sc.append(mf(y[b], m.predict(X[b])))
        return float(np.mean(sc)), float(np.std(sc))

    candidates = {}
    def add(name, clf, Xtv, Xte):
        candidates[name] = (clf, Xtv, Xte)

    # tabular baseline
    add('rf_tab', Pipeline([('imp', SimpleImputer(strategy='median')),
                            ('clf', RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features=0.7, class_weight='balanced', random_state=42, n_jobs=-1))]),
        Xtab_tv, Xtab_te)

    # DINOv2 alone
    add('lr_dino128', make_clf(dino_tv, dino_te, 128, LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)),
        np.hstack([Xtab_tv, dino_tv]), np.hstack([Xtab_te, dino_te]))
    add('lr_dino128_tab', make_clf(dino_tv, dino_te, 128, LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)),
        np.hstack([Xtab_tv, dino_tv]), np.hstack([Xtab_te, dino_te]))

    # DINOv2 + tab (explicit tabular), MLP
    add('mlp_dino128_tab', make_clf(dino_tv, dino_te, 128, MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, max_iter=800, random_state=SEED)),
        np.hstack([Xtab_tv, dino_tv]), np.hstack([Xtab_te, dino_te]))

    # ResNet50 + tab
    add('lr_r50_128_tab', make_clf(r50_tv, r50_te, 128, LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)),
        np.hstack([Xtab_tv, r50_tv]), np.hstack([Xtab_te, r50_te]))

    # DINO + R50 + tab
    add('lr_dinor50_128_tab', make_clf(np.hstack([dino_tv, r50_tv]), np.hstack([dino_te, r50_te]), 256,
                                       LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0, random_state=SEED)),
        np.hstack([Xtab_tv, dino_tv, r50_tv]), np.hstack([Xtab_te, dino_te, r50_te]))

    print("=== CV macro-F1 (5x3, train+val 360) ===")
    rows = []
    for name, (clf, Xtv, Xte) in candidates.items():
        m, s = cv_mf(clf, Xtv, y_tv)
        clf.fit(Xtv, y_tv)
        p = clf.predict(Xte)
        rows.append((name, m, s, mf(y_te, p), mf(y_te[priv], p[priv]), accuracy_score(y_te, p)))
        print(f"{name:20s} cv={m:.4f} +- {s:.4f}  test_mf={mf(y_te,p):.4f}  priv_mf={mf(y_te[priv],p[priv]):.4f}  acc={accuracy_score(y_te,p):.4f}")

    df = pd.DataFrame(rows, columns=['model', 'cv_mf', 'std', 'test_mf', 'priv_mf', 'acc'])
    df.to_csv(ROOT / "modeling" / "embeddings" / "embedding_results.csv", index=False)
    print("\n=== sorted by test macro-F1 ===")
    print(df.sort_values('test_mf', ascending=False).to_string(index=False))


if __name__ == '__main__':
    main()
