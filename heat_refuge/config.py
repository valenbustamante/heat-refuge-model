"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SPLITS = DATA / 'splits'
MODELS = ROOT / 'models'
IMAGES = ROOT / 'images'
FEATURE_CACHE = DATA / 'features' / 'resnet50_spatial.npz'

# Three ordered classes used by every model; codes 0, 1, 2 follow this order.
LABELS = ('Poor/Limited', 'Moderate', 'Good/Excellent')
CODE = {label: code for code, label in enumerate(LABELS)}

# The five answers annotators could give, and how they merge into the three classes.
RAW_LABELS = ('Poor', 'Limited', 'Moderate', 'Good', 'Excellent')
MERGE = {'Poor': 'Poor/Limited', 'Limited': 'Poor/Limited', 'Moderate': 'Moderate',
         'Good': 'Good/Excellent', 'Excellent': 'Good/Excellent'}

# The 12 visual fractions precomputed for each dataset photo (share of the image, 0–1).
VISUAL_FEATURES = ['frac_tree', 'frac_vegetation', 'frac_open_sky', 'frac_street',
                   'frac_sidewalk', 'frac_building', 'frac_vehicle', 'frac_urban_furniture',
                   'frac_shade_structure', 'frac_water', 'sky_blue', 'ground_shadow']

# Observed share of the five votes per class, in LABELS order.
VOTE_SHARES = ['prob_1', 'prob_2', 'prob_3']

# Soft-label targets mix 75% vote shares with 25% one-hot hard label.
SOFT_TARGET_MIX = 0.75
