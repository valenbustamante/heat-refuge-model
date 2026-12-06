"""Re-encode every dataset photo with the frozen ResNet50 and rebuild the feature cache.

Needs the photos in images/ (python -m heat_refuge.download_images). The cache
shipped in data/features/ was produced by this script, so running it is only
needed to verify or regenerate it.

    python -m heat_refuge.extract_features [--out data/features/resnet50_spatial.npz]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .config import FEATURE_CACHE, ROOT
from .data import load_split
from .encoder import SpatialResNet

BATCH = 12


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=FEATURE_CACHE)
    args = parser.parse_args()
    torch.set_num_threads(2)
    frame = pd.concat([load_split(s) for s in ('train', 'validation', 'test')], ignore_index=True)
    missing = [p for p in frame.image_path if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} photos are missing; run python -m heat_refuge.download_images')
    encoder = SpatialResNet()
    parts = {key: [] for key in ('full', 'layout', 'texture', 'appearance')}
    for start in range(0, len(frame), BATCH):
        images = []
        for path in frame.image_path.iloc[start:start + BATCH]:
            with Image.open(ROOT / path) as image:
                images.append(image.copy())
        for key, block in encoder.encode(images).items():
            parts[key].append(block)
        print(f'encoded {min(start + BATCH, len(frame))}/{len(frame)}', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    blocks = {key: np.concatenate(values) for key, values in parts.items()}
    np.savez_compressed(args.out, image_id=frame.image_id.to_numpy(dtype=str),
                        **{('global' if k == 'full' else k): v for k, v in blocks.items()})
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
