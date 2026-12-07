"""Predict with the saved models.

Two input pathways, each with a hard-label and a soft-label model:

* photo         – any photo → frozen ResNet50 → Distilled ResNet50 (one class)
                                              + Soft spatial Ridge (vote shares)
* measurements  – the 12 visual fractions → Balanced random forest
                                              + Soft visual Ridge
  They are saved for dataset photos; for any other photo, --measure first computes
  them with UperNet-ConvNeXt segmentation (heat_refuge/measure.py).

    python -m heat_refuge.predict path/to/photo.jpg
    python -m heat_refuge.predict --measure path/to/photo.jpg
    python -m heat_refuge.predict --image-id 1NUxCjoNOPQRaucklRHtSCfejnvTHQTaB
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from PIL import Image, ImageOps

from .config import LABELS, MODELS, VISUAL_FEATURES
from .heads import head_scores, kernel, normalise_distribution, stack_views


class HeatRefugePredictor:
    """Loads the four saved models once; the ResNet50 encoder is loaded on first photo."""

    def __init__(self, models_dir=MODELS, device='cpu'):
        # joblib files are pickles: only load artifacts from a source you trust.
        self.forest = joblib.load(Path(models_dir) / 'balanced_rf.joblib')
        self.soft_visual = joblib.load(Path(models_dir) / 'soft_visual.joblib')
        self.distilled = joblib.load(Path(models_dir) / 'resnet_distilled.joblib')
        self.soft_spatial = joblib.load(Path(models_dir) / 'soft_spatial.joblib')
        self.device = device
        self._encoder = None
        self._segmenter = None

    @property
    def encoder(self):
        if self._encoder is None:
            from .encoder import SpatialResNet  # imports torch only when photos are used
            self._encoder = SpatialResNet(self.device)
        return self._encoder

    @property
    def segmenter(self):
        if self._segmenter is None:
            from .measure import Segmenter  # imports torch and transformers only when used
            self._segmenter = Segmenter(self.device)
        return self._segmenter

    def photo_arrays(self, blocks):
        """Raw outputs for ResNet50 feature blocks: (hard ridge scores, soft distribution)."""
        head = self.distilled
        k = kernel(stack_views(blocks, head['views']), head['ref'], head['kernel'])
        raw = head_scores(k, head['coef'], head['intercept'])
        soft_head = self.soft_spatial
        soft = soft_head['ridge'].predict(
            soft_head['scaler'].transform(stack_views(blocks, soft_head['views'])))
        return raw, normalise_distribution(soft)

    def measurement_arrays(self, frame):
        """Raw outputs for the 12 measurements: (forest class probabilities, soft distribution)."""
        proba = self.forest.predict_proba(frame[VISUAL_FEATURES])
        soft = self.soft_visual['pipeline'].predict(frame[self.soft_visual['features']])
        return proba, normalise_distribution(soft)

    def from_blocks(self, blocks):
        raw, soft = self.photo_arrays(blocks)
        return [_result(LABELS[int(r.argmax())], s, raw_scores=r) for r, s in zip(raw, soft)]

    def from_photo(self, image):
        """Predict from one PIL image or image path."""
        if not isinstance(image, Image.Image):
            with Image.open(image) as opened:
                image = ImageOps.exif_transpose(opened).convert('RGB')
        return self.from_blocks(self.encoder.encode([image]))[0]

    def measure_photo(self, image):
        """Predict from one PIL image or image path via its 12 measurements (segmentation → forest)."""
        from .measure import to_json
        values = self.segmenter.measure([image])[0]
        return {'measurements': to_json(values), **self.from_measurements(values)[0]}

    def from_measurements(self, values):
        """Predict from a dict (or DataFrame) with the 12 visual fractions; missing values are imputed."""
        frame = pd.DataFrame(values if isinstance(values, pd.DataFrame) else [values])
        unknown = set(frame.columns) - set(VISUAL_FEATURES)
        if unknown:
            raise ValueError(f'Unknown measurement names: {sorted(unknown)}')
        frame = frame.reindex(columns=VISUAL_FEATURES).astype(float)
        proba, soft = self.measurement_arrays(frame)
        return [_result(LABELS[int(p.argmax())], s, class_scores=p) for p, s in zip(proba, soft)]


def _result(label, soft, **scores):
    """Readable output: the hard label, the soft distribution and the hard model's scores."""
    soft = [float(v) for v in soft]
    out = {
        'label': label,
        'soft_distribution': dict(zip(LABELS, (round(v, 4) for v in soft))),
        # Share of a five-person panel the soft model expects to choose the predicted class.
        'expected_agreement': round(soft[LABELS.index(label)], 4),
    }
    for name, values in scores.items():
        out[name] = dict(zip(LABELS, (round(float(v), 4) for v in values)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('photo', nargs='?', type=Path, help='a JPG, PNG or WebP street-level photo')
    parser.add_argument('--image-id', help='use the saved 12 measurements of a dataset photo')
    parser.add_argument('--measure', action='store_true',
                        help='measure the photo (segmentation) and use the random forest pathway')
    args = parser.parse_args()
    if bool(args.photo) == bool(args.image_id):
        parser.error('give either a photo path or --image-id')
    if args.measure and not args.photo:
        parser.error('--measure needs a photo path')
    model = HeatRefugePredictor()
    if args.measure:
        result = {'pathway': 'photo_measurements', **model.measure_photo(args.photo)}
    elif args.photo:
        result = {'pathway': 'photo', **model.from_photo(args.photo)}
    else:
        from .data import load_split
        frames = pd.concat([load_split(s) for s in ('train', 'validation', 'test')])
        row = frames.loc[frames.image_id.eq(args.image_id), VISUAL_FEATURES]
        if row.empty:
            parser.error(f'unknown image id {args.image_id}')
        result = {'pathway': 'measurements', **model.from_measurements(row)[0]}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
