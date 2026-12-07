"""Check that measure.py reproduces the dataset's saved measurements and forest labels.

Re-measures a sample of dataset photos (including ones with no measurable sky or
ground) and compares with data/splits/. Needs the photos (python -m heat_refuge.download_images,
or --images pointing at a folder holding the original files).

    python -m heat_refuge.check_measure [--images images] [--n 24]
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import IMAGES, VISUAL_FEATURES
from .data import load_split
from .measure import measurements, pixel_stats
from .predict import HeatRefugePredictor

# Boundary pixels flip between devices and library versions, and downloaded photos are
# not byte-identical to the files tag.py measured (collect.py re-saved them at 1280 px),
# so single values can differ by a few hundredths. That noise averages out; a porting bug
# does not. On the default 24 downloaded photos the worst per-feature mean signed
# difference is 0.0015 with the correct port and 0.0060 with 'wall' dropped from the
# building group. On all 442 downloadable photos the forest label is unchanged for 99.1%.
MAX_BIAS = 0.003
MIN_SAME_LABEL = 0.95


def logic_check():
    """Blue sky over a grey road whose bottom 2 of 5 rows are in shadow (from tag.py's self-check)."""
    mask = np.zeros((10, 10), int)
    mask[5:] = 1
    rgb = np.zeros((10, 10, 3), np.float32)
    rgb[:5] = [.3, .5, .9]
    rgb[5:] = .6
    rgb[8:] = .2
    sky_blue, ground_shadow = pixel_stats(rgb, mask, [0], [1])
    assert sky_blue > .5 and abs(ground_shadow - .4) < 1e-6, (sky_blue, ground_shadow)
    assert math.isnan(pixel_stats(rgb, np.ones((10, 10), int), [0], [1])[0])  # no sky visible
    row = measurements({'tree': .2, 'palm': .05, 'road': .3, 'car': .05}, sky_blue, ground_shadow)
    assert list(row) == VISUAL_FEATURES and row['frac_tree'] == .25 and row['frac_water'] == 0, row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--images', type=Path, default=IMAGES, help='folder with the original photos')
    parser.add_argument('--n', type=int, default=24)
    args = parser.parse_args()
    logic_check()

    frame = pd.concat([load_split(s) for s in ('train', 'validation', 'test')], ignore_index=True)
    frame['file'] = [args.images / Path(p).name for p in frame.image_path]
    on_disk = frame.file.map(Path.is_file)
    print(f'{on_disk.sum()} of {len(frame)} photos found in {args.images}')
    frame = frame[on_disk]
    missing = frame[VISUAL_FEATURES].isna().any(axis=1)
    sample = pd.concat([frame[~missing].sample(args.n - args.n // 4, random_state=0),
                        frame[missing].sample(args.n // 4, random_state=0)])
    model = HeatRefugePredictor()
    measured = pd.DataFrame(model.segmenter.measure(list(sample.file)), index=sample.index)

    saved = sample[VISUAL_FEATURES]
    diff = (measured - saved).abs()
    print('largest difference per measurement:\n' + diff.max().round(4).to_string())
    print(f'photos where sky/ground measurability differs: {(measured.isna() != saved.isna()).any(axis=1).sum()}')
    bias = (measured - saved).mean().abs()
    same = (model.forest.predict(measured) == model.forest.predict(saved)).mean()
    print(f'worst bias {bias.max():.4f} ({bias.idxmax()}); forest label unchanged on {same:.0%} of {len(sample)} photos')
    assert bias.max() <= MAX_BIAS, f'{bias.idxmax()} is off by {bias.max():.4f} on average'
    assert same >= MIN_SAME_LABEL, f'forest label unchanged on only {same:.0%}'
    print('ok')


if __name__ == '__main__':
    main()
