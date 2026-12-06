"""Train the distilled ResNet50 head (hard label from the photo alone).

A kernel ridge head on frozen ResNet50 features. During training it learns
from three signals: the one-hot hard label, the five-vote shares, and the
balanced random forest's out-of-bag predictions (the "teacher"). The forest and
the 12 measurements are not needed at prediction time.

Hyperparameters are chosen by 4-fold cross-validated macro-F1 on the 360
development photos. --cv additionally runs the 3 × repeated nested CV used to
compare candidates (slower).

    python -m heat_refuge.train_distilled [--out models] [--cv]
"""
import argparse
import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

from .config import LABELS, MODELS, VISUAL_FEATURES
from .data import cached_blocks, development_set, label_codes, load_split, vote_shares
from .heads import balanced_forest, fit_head, folds, head_scores, kernel, stack_views
from .metrics import hard_metrics, macro_f1

VIEWS = (('layout', 'texture'), ('full', 'appearance'), ('layout', 'texture', 'appearance'))
# views, kernel, ridge alpha, vote share vs teacher mix, class balance, auxiliary-target weight
GRID = list(product(VIEWS, ('cosine', 'rbf'), (0.1, 0.5, 3.0), (0.0, 0.25, 0.5),
                    (0.5, 1.0), (0.15, 0.35, 0.65)))


def train(out, run_cv):
    dev, test = development_set(), load_split('test')
    y, votes = label_codes(dev), vote_shares(dev)
    blocks = cached_blocks(list(dev.image_id) + list(test.image_id))
    x = {views: stack_views(blocks, views) for views in VIEWS}
    kernels = {(views, kind): kernel(x[views], x[views][:len(y)], kind)
               for views, kind in product(VIEWS, ('cosine', 'rbf'))}

    def teacher(rows):
        """Out-of-bag forest probabilities, so the teacher never scores its own training rows."""
        model = balanced_forest().set_params(randomforestclassifier__oob_score=True)
        model.fit(dev.iloc[rows][VISUAL_FEATURES], y[rows])
        return model[-1].oob_decision_function_

    def prepare(train_rows, pred_rows, prob):
        return train_rows, prob, {key: (k[np.ix_(train_rows, train_rows)], k[np.ix_(pred_rows, train_rows)])
                                  for key, k in kernels.items()}

    def predict(config, fold, save=False):
        views, kind, alpha, vote_mix, balance, aux_mix = config
        train_rows, prob, matrices = fold
        aux = (1 - vote_mix) * prob + vote_mix * votes[train_rows]
        a, b = matrices[views, kind]
        coef, intercept = fit_head(a, y[train_rows], aux, alpha, aux_mix, balance)
        if save:
            joblib.dump(dict(views=views, kernel=kind, ref=x[views][train_rows], coef=coef,
                             intercept=intercept, image_weight=1.0, forest=None),
                        out / 'resnet_distilled.joblib', compress=3)
        return head_scores(b, coef, intercept).argmax(axis=1)

    def select(rows, seed):
        prepared = [(b, prepare(rows[a], rows[b], teacher(rows[a]))) for a, b in folds(y[rows], seed)]
        results = []
        for config in GRID:
            pred = np.empty(len(rows), dtype=int)
            for b, fold in prepared:
                pred[b] = predict(config, fold)
            results.append((macro_f1(y[rows], pred), accuracy_score(y[rows], pred)))
        return GRID[max(range(len(results)), key=results.__getitem__)]

    if run_cv:
        for repeat, seed in enumerate((304, 42, 2026), start=1):
            pred = np.empty(len(y), dtype=int)
            for fold, (a, b) in enumerate(folds(y, seed)):
                pred[b] = predict(select(a, seed + fold), prepare(a, b, teacher(a)))
            print(f'nested CV repeat {repeat}: macro-F1 {macro_f1(y, pred):.4f}', flush=True)

    rows = np.arange(len(y))
    config = select(rows, 304)
    out.mkdir(parents=True, exist_ok=True)
    pred = predict(config, prepare(rows, np.arange(len(y), len(y) + len(test)), teacher(rows)), save=True)
    keys = ('views', 'kernel', 'alpha', 'vote_mix', 'balance', 'aux_mix')
    print('selected:', json.dumps(dict(zip(keys, config))))
    scores = hard_metrics(label_codes(test), pred)
    print('resnet_distilled test:', {k: round(v, 4) for k, v in scores.items()})
    return LABELS, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=MODELS)
    parser.add_argument('--cv', action='store_true', help='also run 3 × repeated nested CV')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(args.out, args.cv)


if __name__ == '__main__':
    main()
