"""Score the saved models on the 91-photo test split and write models/metrics.json.

    python -m heat_refuge.evaluate [--timing-photo path/to/photo.jpg]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from .config import MODELS, VISUAL_FEATURES
from .data import cached_blocks, development_set, label_codes, load_split, vote_shares
from .metrics import distribution_metrics, hard_metrics
from .predict import HeatRefugePredictor


def per_class(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    return {'confusion_matrix': cm.tolist(), 'good_excellent_found': int(cm[2, 2]),
            'good_excellent_total': int(cm[2].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--timing-photo', type=Path, help='also time one live photo prediction')
    args = parser.parse_args()

    model = HeatRefugePredictor()
    dev, test = development_set(), load_split('test')
    y, votes = label_codes(test), vote_shares(test)

    proba, soft_visual = model.measurement_arrays(test)
    raw, soft_spatial = model.photo_arrays(cached_blocks(test.image_id))
    forest_pred = model.forest.classes_[proba.argmax(axis=1)]
    distilled_pred = raw.argmax(axis=1)
    constant = np.tile(vote_shares(dev).mean(axis=0), (len(test), 1))

    report = {
        'test_photos': int(len(test)),
        'hard_label': {
            'majority_baseline': hard_metrics(y, np.zeros_like(y)),
            'balanced_rf': {**hard_metrics(y, forest_pred), **per_class(y, forest_pred)},
            'resnet_distilled': {**hard_metrics(y, distilled_pred), **per_class(y, distilled_pred)},
        },
        'soft_label': {
            'constant_baseline': distribution_metrics(votes, constant),
            'soft_visual': distribution_metrics(votes, soft_visual),
            'soft_spatial': distribution_metrics(votes, soft_spatial),
        },
    }

    timing = {}
    row = test[VISUAL_FEATURES].iloc[[0]]
    model.from_measurements(row)
    start = time.perf_counter()
    for _ in range(20):
        model.from_measurements(row)
    timing['measurements_ms'] = round((time.perf_counter() - start) * 1000 / 20, 1)
    if args.timing_photo:
        model.from_photo(args.timing_photo)  # warm-up: loads ResNet50
        start = time.perf_counter()
        for _ in range(5):
            model.from_photo(args.timing_photo)
        timing['photo_ms_cpu'] = round((time.perf_counter() - start) * 1000 / 5, 1)
    report['prediction_time'] = timing

    (MODELS / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for task, rows in (('hard', report['hard_label']), ('soft', report['soft_label'])):
        for name, m in rows.items():
            keys = ('accuracy', 'macro_f1') if task == 'hard' else ('js_divergence', 'cross_entropy')
            print(f'{name:18s}', '  '.join(f'{k} {m[k]:.4f}' for k in keys))
    print('prediction time:', timing)


if __name__ == '__main__':
    main()
