"""Train the two soft-label models (estimated share of ratings per class).

* soft_visual  – ridge regression on the 12 visual measurements
* soft_spatial – ridge regression on the ResNet50 layout + texture features

Both learn 75% observed vote shares + 25% one-hot hard label. They are separate
models, not the hard classifiers' confidence.

    python -m heat_refuge.train_soft_heads [--out models]
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import LABELS, MODELS, SOFT_TARGET_MIX, VISUAL_FEATURES
from .data import cached_blocks, development_set, label_codes, load_split, vote_shares
from .heads import normalise_distribution, stack_views
from .metrics import distribution_metrics

SPATIAL_VIEWS = ('layout', 'texture')


def mixed_target(frame):
    return SOFT_TARGET_MIX * vote_shares(frame) + (1 - SOFT_TARGET_MIX) * np.eye(3)[label_codes(frame)]


def fit_visual(dev, test):
    pipeline = make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                             StandardScaler(), Ridge(alpha=30.0))
    pipeline.fit(dev[VISUAL_FEATURES], mixed_target(dev))
    metrics = distribution_metrics(vote_shares(test),
                                   normalise_distribution(pipeline.predict(test[VISUAL_FEATURES])))
    return {'pipeline': pipeline, 'features': VISUAL_FEATURES, 'classes': list(LABELS),
            'target_mix': SOFT_TARGET_MIX, 'alpha': 30.0, 'metrics': metrics}


def fit_spatial(dev, test):
    x_dev = stack_views(cached_blocks(dev.image_id), SPATIAL_VIEWS)
    x_test = stack_views(cached_blocks(test.image_id), SPATIAL_VIEWS)
    scaler = StandardScaler().fit(x_dev)
    ridge = Ridge(alpha=1.0).fit(scaler.transform(x_dev), mixed_target(dev))
    metrics = distribution_metrics(vote_shares(test),
                                   normalise_distribution(ridge.predict(scaler.transform(x_test))))
    return {'views': SPATIAL_VIEWS, 'scaler': scaler, 'ridge': ridge, 'classes': list(LABELS),
            'target_mix': SOFT_TARGET_MIX, 'alpha': 1.0, 'metrics': metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=MODELS)
    args = parser.parse_args()
    dev, test = development_set(), load_split('test')
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fit in (('soft_visual', fit_visual), ('soft_spatial', fit_spatial)):
        artifact = fit(dev, test)
        joblib.dump(artifact, args.out / f'{name}.joblib', compress=3)
        print(f'{name} test:', {k: (round(v, 4) if v is not None else None)
                                for k, v in artifact['metrics'].items()})


if __name__ == '__main__':
    main()
