"""Measure the 12 visual fractions of any photo, the input of the balanced random forest.

This is the segmentation half of the group project's tag.py, whose output equals the
measurements in data/splits/ on all 451 photos; this port matches them to within 0.01
(python -m heat_refuge.check_measure). UperNet-ConvNeXt
trained on ADE20K (MIT licence) labels every pixel. Each frac_* value is the share of
pixels in a group of ADE20K classes. The same mask gives two pixel measurements:
sky_blue (blue minus red of the sky pixels; >= 0.06 reads as sunny) and ground_shadow
(share of road/sidewalk pixels in cast shadow). Both are NaN when too little sky or
ground is visible; the saved models impute them.

    python -m heat_refuge.measure path/to/photo.jpg
"""
import argparse
import json
import math

import numpy as np
from PIL import Image, ImageOps

from .config import VISUAL_FEATURES

SEG_MODEL = 'openmmlab/upernet-convnext-small'
# 576 px instead of the default 512: the stride-32 feature map (18x18) must divide by the
# pyramid pool sizes (1, 2, 3, 6), otherwise adaptive pooling fails on Apple MPS.
SIZE = 576

# frac_<group> -> ADE20K classes whose pixel shares are summed (unchanged from tag.py).
GROUPS = {
    'tree': ['tree', 'palm'],
    'vegetation': ['grass', 'plant', 'flower', 'field'],
    'open_sky': ['sky'],
    'street': ['road'],
    'sidewalk': ['sidewalk', 'path'],
    'building': ['building', 'house', 'skyscraper', 'wall'],
    'vehicle': ['car', 'bus', 'truck', 'van', 'minibike', 'bicycle'],
    'urban_furniture': ['bench', 'chair', 'seat', 'table', 'streetlight', 'ashcan', 'booth'],
    'shade_structure': ['awning', 'canopy', 'tent'],
    'water': ['water', 'fountain', 'swimming pool', 'river', 'lake', 'sea'],
}
GROUND = ['road', 'sidewalk', 'path', 'earth', 'floor']


def pixel_stats(rgb, mask, sky_ids, ground_ids):
    """rgb: HxWx3 floats in [0, 1] aligned with the class mask. Returns (sky_blue, ground_shadow),
    each NaN when its region covers too little of the image to measure."""
    sky, ground = np.isin(mask, sky_ids), np.isin(mask, ground_ids)
    sky_blue = float((rgb[sky, 2] - rgb[sky, 0]).mean()) if sky.mean() >= .02 else math.nan
    # Shadowed ground is much darker than sunlit ground of the same material.
    lum = rgb[ground].max(axis=1)
    ground_shadow = float((lum < .5 * np.percentile(lum, 90)).mean()) if ground.mean() >= .03 else math.nan
    return sky_blue, ground_shadow


def measurements(class_frac, sky_blue, ground_shadow):
    """class_frac: {ADE20K class: pixel share}. Returns the 12 values, rounded as in the dataset."""
    row = {f'frac_{g}': round(sum(class_frac.get(c, 0.0) for c in classes), 4) for g, classes in GROUPS.items()}
    row['sky_blue'], row['ground_shadow'] = round(sky_blue, 3), round(ground_shadow, 3)
    return {name: row[name] for name in VISUAL_FEATURES}


class Segmenter:
    """Loads UperNet-ConvNeXt once (downloaded from Hugging Face on first use, ~0.3 GB)."""

    def __init__(self, device=None):
        import torch  # imported here so the other pathways work without torch/transformers
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        self.device = device or ('mps' if torch.backends.mps.is_available()
                                 else 'cuda' if torch.cuda.is_available() else 'cpu')
        self.processor = AutoImageProcessor.from_pretrained(SEG_MODEL, size={'height': SIZE, 'width': SIZE})
        self.model = AutoModelForSemanticSegmentation.from_pretrained(SEG_MODEL).to(self.device).eval()
        self.names = [self.model.config.id2label[i].strip() for i in range(self.model.config.num_labels)]
        self.sky_ids = [self.names.index('sky')]
        self.ground_ids = [self.names.index(c) for c in GROUND]

    def measure(self, images):
        """Measure a list of PIL images or paths; returns one dict of the 12 values per image."""
        import torch

        images = [_open(image) for image in images]
        with torch.no_grad():
            inputs = self.processor(images=images, return_tensors='pt').to(self.device)
            masks = self.model(**inputs).logits.argmax(1).cpu()
        rows = []
        for image, mask in zip(images, masks):
            counts = torch.bincount(mask.flatten(), minlength=len(self.names)) / mask.numel()
            rgb = np.asarray(image.resize((SIZE, SIZE)), dtype=np.float32) / 255
            rows.append(measurements(dict(zip(self.names, counts.tolist())),
                                     *pixel_stats(rgb, mask.numpy(), self.sky_ids, self.ground_ids)))
        return rows


def _open(image):
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert('RGB')
    with Image.open(image) as opened:
        return ImageOps.exif_transpose(opened).convert('RGB')


def to_json(values):
    """NaN is not valid JSON: report an unmeasurable value as null."""
    return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('photos', nargs='+', help='JPG, PNG or WebP street-level photos')
    args = parser.parse_args()
    segmenter = Segmenter()
    for path in args.photos:
        print(json.dumps({'photo': path, **to_json(segmenter.measure([path])[0])}), flush=True)


if __name__ == '__main__':
    main()
