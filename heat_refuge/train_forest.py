"""Train the balanced random forest (hard label from the 12 visual measurements).

Approach credit: Mohammad Hassan's Phase 2b competition submission.

    python -m heat_refuge.train_forest [--out models]
"""
import argparse
from pathlib import Path

import joblib

from .config import MODELS, VISUAL_FEATURES
from .data import development_set, label_codes, load_split
from .heads import balanced_forest
from .metrics import hard_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=MODELS)
    args = parser.parse_args()

    dev, test = development_set(), load_split('test')
    model = balanced_forest(n_jobs=-1).fit(dev[VISUAL_FEATURES], label_codes(dev))
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out / 'balanced_rf.joblib')

    scores = hard_metrics(label_codes(test), model.predict(test[VISUAL_FEATURES]))
    print('balanced_rf test:', {k: round(v, 4) for k, v in scores.items()})


if __name__ == '__main__':
    main()
