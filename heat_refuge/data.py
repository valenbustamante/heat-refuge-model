"""Load the fixed splits, ratings and cached image features."""
import numpy as np
import pandas as pd

from .config import CODE, DATA, FEATURE_CACHE, LABELS, SPLITS, VOTE_SHARES


def load_split(name):
    """Return one split (train, validation or test) with features, label and vote shares."""
    frame = pd.read_csv(SPLITS / f'{name}.csv', dtype={'image_id': str})
    if frame.image_id.isna().any() or not frame.image_id.is_unique:
        raise ValueError(f'Invalid image IDs in {name}.csv')
    return frame


def development_set():
    """Train + validation: the 360 photos every final model was fitted on."""
    return pd.concat([load_split('train'), load_split('validation')], ignore_index=True)


def label_codes(frame):
    return frame.label.map(CODE).to_numpy(dtype=int)


def vote_shares(frame):
    return frame[VOTE_SHARES].to_numpy(dtype=float)


def load_ratings():
    """The five original ratings per photo (anonymised: rater 1–5 per photo)."""
    return pd.read_csv(DATA / 'ratings.csv', dtype={'image_id': str})


def hybrid_label(counts):
    """The dataset's ground-truth rule for one photo's merged vote counts.

    The class with the unique highest count wins. On a tie, the mean score on
    the 1–3 scale is rounded to the nearest class, with halves rounded up.
    """
    counts = list(counts)
    top = max(counts)
    if counts.count(top) == 1:
        return LABELS[counts.index(top)]
    mean = sum((i + 1) * c for i, c in enumerate(counts)) / sum(counts)
    return LABELS[int(np.floor(mean + 0.5)) - 1]


def cached_blocks(image_ids):
    """Raw ResNet50 feature blocks for dataset photos, as produced by extract_features.py.

    Returned keys match the encoder: 'full' (global pool), 'layout', 'texture', 'appearance'.
    """
    with np.load(FEATURE_CACHE, allow_pickle=False) as data:
        index = pd.Index(data['image_id'])
        positions = index.get_indexer(list(image_ids))
        if (positions < 0).any():
            raise ValueError('Some photos are missing from the feature cache')
        names = {'full': 'global', 'layout': 'layout', 'texture': 'texture', 'appearance': 'appearance'}
        return {name: data[key][positions].astype(np.float64) for name, key in names.items()}
