"""Frozen ResNet50 feature extractor used by the image-based models.

The network is the ImageNet-pretrained torchvision ResNet50 and is never
fine-tuned. Each photo yields four feature blocks:

* full       – global average pool of the last stage (2048 values)
* layout     – last stage pooled into top / middle / bottom bands (3 × 2048)
* texture    – third stage pooled into the same three bands (3 × 1024)
* appearance – colour and brightness histograms of the original photo
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms.functional import normalize, pil_to_tensor

INPUT_SIZE = 320
PAD_COLOR = (124, 116, 104)


def appearance(image):
    """Illumination and colour statistics for the top, middle and bottom thirds of the photo."""
    rgb = np.asarray(image.resize((96, 96), Image.Resampling.BILINEAR), dtype=float) / 255
    result = []
    for tile in np.split(rgb, 3, axis=0):
        r, g, b = tile.transpose(2, 0, 1)
        brightness = 0.2126 * r + 0.7152 * g + 0.0722 * b
        for signal, limits in ((brightness, (0, 1)), (g - (r + b) / 2, (-1, 1)),
                               (b - r, (-1, 1)), (tile.max(2) - tile.min(2), (0, 1))):
            result.extend(np.histogram(signal, bins=12, range=limits)[0] / signal.size)
            result.extend(np.quantile(signal, (0.1, 0.5, 0.9)))
    return result


class SpatialResNet:
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval().to(self.device)

    @torch.inference_mode()
    def encode(self, images):
        """Encode a list of PIL images; returns a dict of numpy arrays, one row per image."""
        rows, appearances = [], []
        for image in images:
            image = ImageOps.exif_transpose(image).convert('RGB')
            appearances.append(appearance(image))
            # Pad instead of cropping so the foreground and the canopy both stay visible.
            image = ImageOps.pad(image, (INPUT_SIZE, INPUT_SIZE), method=Image.Resampling.BICUBIC,
                                 color=PAD_COLOR)
            rows.append(normalize(pil_to_tensor(image).float() / 255,
                                  (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        x = torch.stack(rows).to(self.device)
        m = self.model
        stage3 = m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))))
        stage4 = m.layer4(stage3)
        return {
            'full': stage4.mean((2, 3)).cpu().numpy(),
            'layout': F.adaptive_avg_pool2d(stage4, (3, 1)).flatten(1).cpu().numpy(),
            'texture': F.adaptive_avg_pool2d(stage3, (3, 1)).flatten(1).cpu().numpy(),
            'appearance': np.asarray(appearances),
        }
