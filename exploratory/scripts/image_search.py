# Archived experiment from the original project (see exploratory/README.md).
# It reads the original project layout, not this repository's data/ folder.
"""Nested-CV search for pixel-derived hard-label models on the fixed splits."""
import argparse
import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SPLIT = HERE / 'splits/3_class_hybrid'
OUT = HERE / 'outputs/image_search'
LABELS = np.array(['Poor/Limited', 'Moderate', 'Good/Excellent'])
CLASSES = np.arange(len(LABELS))
CODE = dict(zip(LABELS, CLASSES))
VOTES = ['prob_1', 'prob_2', 'prob_3']
TAB = ['frac_tree', 'frac_vegetation', 'frac_open_sky', 'frac_street', 'frac_sidewalk',
       'frac_building', 'frac_vehicle', 'frac_urban_furniture', 'frac_shade_structure',
       'frac_water', 'sky_blue', 'ground_shadow']


def split(name):
    df = pd.read_csv(SPLIT / f'{name}.csv', dtype={'image_id': str})
    if df.image_id.isna().any() or not df.image_id.is_unique:
        raise ValueError(f'Invalid IDs in {name}')
    return df


def score(y, p):
    return f1_score(y, p, labels=CLASSES, average='macro', zero_division=0)


def labels(frame):
    return frame.label.map(CODE).to_numpy(dtype=int)


def image_blocks(ids, spatial_only=False):
    sources = {
        HERE / 'embeddings/embeddings.npz': {'r50': 'r50', 'dino': 'dino'},
        HERE / 'embeddings/clip_clip-vit-base-patch32.npz': {'clip': 'feats'},
        OUT / 'spatial_resnet50.npz': {'full': 'global', 'layout': 'layout', 'texture': 'texture',
                                      'appearance': 'appearance'},
    }
    blocks = {}
    for path, mapping in sources.items():
        if spatial_only and path.name != 'spatial_resnet50.npz':
            continue
        with np.load(path, allow_pickle=False) as data:
            index = pd.Index(data['image_id'])
            if not index.is_unique:
                raise ValueError(f'Duplicate IDs in {path}')
            positions = index.get_indexer(ids)
            if (positions < 0).any():
                raise ValueError(f'Missing IDs in {path}')
            for name, key in mapping.items():
                values = data[key][positions].astype(np.float64)
                if not np.isfinite(values).all():
                    raise ValueError(f'Nonfinite values in {path}: {key}')
                blocks[name] = normalize(values)
    return blocks


def features(blocks, names):
    return np.hstack([blocks[name] for name in names]) / np.sqrt(len(names))


def kernel(x, ref, kind):
    sim = (x @ ref.T).clip(-1, 1)
    return sim if kind == 'cosine' else np.exp(-3 * (1 - sim))


def fit_head(k, y, votes, alpha, soft_mix, balance):
    prior = np.bincount(y, minlength=3) / len(y)
    target = (1 - soft_mix) * np.eye(3)[y] + soft_mix * votes
    weight = prior[y] ** (-balance)
    weight /= weight.mean()
    prior_target = np.average(target, weights=weight, axis=0)
    system = k.copy()
    system.flat[::len(y) + 1] += alpha / weight
    coef = cho_solve(cho_factor(system), target - prior_target)
    return coef, prior_target


def predict_head(k, coef, intercept, image_weight=1.0, rf_prob=None):
    scores = k @ coef + intercept
    if image_weight < 1.0:
        # Convert ridge scores to nonnegative, row-normalized values before blending.
        scores = np.maximum(scores, 1e-12)
        scores /= scores.sum(axis=1, keepdims=True)
        scores = image_weight * scores + (1 - image_weight) * rf_prob
    return scores.argmax(axis=1)


def forest():
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                max_features=0.7, class_weight='balanced',
                                                random_state=42, n_jobs=1))


def folds(y, seed):
    return list(StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(y, y))


def choose(kernels, candidates, y, votes, tr, seed, tab):
    inner = folds(y[tr], seed)
    probabilities = {}
    if any(candidate[-1] < 1 for candidate in candidates):
        for idx, (fit, val) in enumerate(inner):
            a, b = tr[fit], tr[val]
            probabilities[idx] = forest().fit(tab.iloc[a], y[a]).predict_proba(tab.iloc[b])
    results = []
    for candidate in candidates:
        names, kind, alpha, soft_mix, balance, image_weight = candidate
        k = kernels[names, kind]
        pred = np.empty(len(tr), dtype=int)
        for idx, (fit, val) in enumerate(inner):
            a, b = tr[fit], tr[val]
            coef, prior = fit_head(k[np.ix_(a, a)], y[a], votes[a], alpha, soft_mix, balance)
            pred[val] = predict_head(k[np.ix_(b, a)], coef, prior, image_weight,
                                     probabilities.get(idx))
        results.append((score(y[tr], pred), accuracy_score(y[tr], pred)))
    best = max(range(len(results)), key=results.__getitem__)
    return candidates[best]


def search():
    train, val, test = (split(name) for name in ('train', 'validation', 'test'))
    dev = pd.concat([train, val], ignore_index=True)
    ids = pd.concat([dev.image_id, test.image_id], ignore_index=True)
    if not ids.is_unique or (len(train), len(val), len(test)) != (292, 68, 91):
        raise ValueError('Expected disjoint 292/68/91 splits')
    y, votes = labels(dev), dev[VOTES].to_numpy()
    tab = dev[TAB]
    if not np.isfinite(votes).all() or not np.allclose(votes.sum(axis=1), 1):
        raise ValueError('Invalid development vote distributions')
    blocks = image_blocks(ids)
    groups = {
        'resnet_center': [('r50',)],
        'resnet_spatial': [('full',), ('layout', 'texture'), ('r50', 'full', 'layout', 'texture')],
        'image_multiencoder': [('clip',), ('dino',), ('clip', 'dino', 'layout', 'texture')],
        'resnet_color': [('layout', 'texture', 'appearance'), ('full', 'appearance')],
        'hybrid_resnet_rf': [('layout', 'texture'), ('layout', 'texture', 'appearance')],
    }
    params = list(product(('cosine', 'rbf'), (0.03, 0.3, 3.0), (0.0, 0.35, 0.65), (0.0, 0.5, 1.0)))
    grids = {name: [(names, *p, w) for names in views for p in params
                    for w in ((0.25, 0.5, 0.75) if name == 'hybrid_resnet_rf' else (1.0,))]
             for name, views in groups.items()}
    kernels = {}
    matrices = {}
    for names in dict.fromkeys(names for views in groups.values() for names in views):
        x = matrices[names] = features(blocks, names)
        for kind in ('cosine', 'rbf'):
            kernels[names, kind] = kernel(x, x[:len(dev)], kind)

    results = []
    for repeat, seed in enumerate((304, 42, 2026), start=1):
        outer = {name: np.empty(len(dev), dtype=int) for name in (*groups, 'balanced_rf')}
        for fold, (a, b) in enumerate(folds(y, seed)):
            rf_prob = forest().fit(tab.iloc[a], y[a]).predict_proba(tab.iloc[b])
            outer['balanced_rf'][b] = rf_prob.argmax(axis=1)
            for name, grid in grids.items():
                views, kind, alpha, soft_mix, balance, w = choose(kernels, grid, y, votes, a, seed + fold, tab)
                k = kernels[views, kind]
                coef, intercept = fit_head(k[np.ix_(a, a)], y[a], votes[a], alpha, soft_mix, balance)
                outer[name][b] = predict_head(k[np.ix_(b, a)], coef, intercept, w, rf_prob)
        for name, pred in outer.items():
            results.append(dict(model=name, repeat=repeat, macro_f1=score(y, pred),
                                accuracy=accuracy_score(y, pred)))
        print(f'Finished nested CV repeat {repeat}', flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    cv = pd.DataFrame(results)
    cv.to_csv(OUT / 'development_cv.csv', index=False)
    summary = cv.groupby('model').macro_f1.agg(['mean', 'std']).sort_values('mean', ascending=False)
    print(summary.to_string())
    preferred = next(name for name in summary.index if name not in ('balanced_rf', 'hybrid_resnet_rf'))
    selection = {'preferred_image_track': preferred, 'tracks': {}}
    predictions = test[['image_id']].copy()
    rows = np.arange(len(dev))
    test_rows = np.arange(len(dev), len(ids))
    rf_model = forest().fit(tab, y)
    rf_prob = rf_model.predict_proba(test[TAB])
    for name, grid in grids.items():
        views, kind, alpha, soft_mix, balance, w = choose(kernels, grid, y, votes, rows, 304, tab)
        k = kernels[views, kind]
        coef, intercept = fit_head(k[np.ix_(rows, rows)], y, votes, alpha, soft_mix, balance)
        decision = predict_head(k[test_rows], coef, intercept, w, rf_prob)
        predictions[name] = LABELS[decision]
        selection['tracks'][name] = dict(views=views, kernel=kind, alpha=alpha,
                                         soft_mix=soft_mix, class_weight_power=balance, image_weight=w)
        joblib.dump(dict(views=views, kernel=kind, ref=matrices[views][:len(dev)],
                         coef=coef, intercept=intercept, image_weight=w,
                         forest=rf_model if w < 1 else None), OUT / f'{name}.joblib', compress=3)
    predictions['balanced_rf'] = LABELS[rf_prob.argmax(axis=1)]
    predictions.to_csv(OUT / 'test_predictions.csv', index=False)
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    print(json.dumps(selection, indent=2))


def evaluate(prediction_file='test_predictions.csv', metrics_file='benchmark_metrics.csv'):
    pred = pd.read_csv(OUT / prediction_file, dtype=str)
    path = HERE / 'private/3_class_hybrid/solution.csv'
    key = pd.read_csv(path, dtype=str)
    if not pred.image_id.is_unique or set(pred.image_id) != set(key.image_id):
        raise ValueError('Predictions do not match the full benchmark ID set')
    joined = key.merge(pred, on='image_id', validate='one_to_one')
    if len(joined) != 91:
        raise ValueError('Expected the full 91-image benchmark')
    rows = []
    for name in pred.columns.drop('image_id'):
        for subset, frame in [('full', joined), ('private', joined.loc[joined.Usage.eq('Private')])]:
            y, p = labels(frame), frame[name].map(CODE).to_numpy(dtype=int)
            cm = confusion_matrix(y, p, labels=CLASSES)
            rows.append(dict(model=name, subset=subset, n=len(frame), macro_f1=score(y, p),
                             accuracy=accuracy_score(y, p), good_correct=cm[2, 2],
                             good_total=cm[2].sum()))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / metrics_file, index=False)
    print(metrics.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score', action='store_true', help='Score already-frozen predictions (host only)')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        evaluate() if args.score else search()
