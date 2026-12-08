# Heat Refuge Project — data, models and training code

**ARI 410/510 Machine Learning** · Suleman Saddet, David Vargas, Valentina Bustamante

This repository holds the dataset, the four trained models and the code that
produced them for **Heat Refuge Project**: a study of how suitable urban places
*look* as refuges from extreme heat, judged only from street-level photos.

- The web app and the user guide: [heat-refuge-web](https://github.com/valenbustamante/heat-refuge-web).
- Dataset documentation: [DATASET_CARD.md](DATASET_CARD.md)
- Model documentation: [MODEL_CARD.md](MODEL_CARD.md)
- Every model family we tried, with results: [exploratory/README.md](exploratory/README.md)

## What the models do

Each of the 451 photos was rated by five people: *“Based only on what is
visually observable, how suitable does this place appear as a refuge from
extreme heat?”* (Poor, Limited, Moderate, Good, Excellent). Ratings are merged
into three classes: **Poor/Limited**, **Moderate**, **Good/Excellent**.

Two learning targets come from the same ratings:

- **Hard label:** one class per photo, from the most common merged rating (ties
  go to the rounded mean score).
- **Soft label:** the share of the five ratings in each class.

There are two input pathways, each with a separately trained model for each
target:

| Pathway | Input | Hard-label model | Soft-label model |
| --- | --- | --- | --- |
| Measurements | 12 visual fractions per photo (saved, or measured by segmentation) | Balanced random forest | Soft visual Ridge |
| Photo | the image, through a frozen ResNet50 | Distilled ResNet50 head | Soft spatial Ridge |

**In the web app** ([heat-refuge-web](https://github.com/valenbustamante/heat-refuge-web)) the expected split always comes from Soft visual Ridge, the soft model with the lower JS divergence, so a photo gets the same split in both pathways; uploaded photos are measured by segmentation first. Only the single class depends on the pathway. Soft spatial Ridge is still trained and evaluated here, and `heat_refuge.predict` uses it for photos.

The balanced random forest reuses the approach of our classmate **Mohammad
Hassan** (his Phase 2b competition entry).

## Quick start

Python 3.11:

```bash
pip install -r requirements.txt
python -m heat_refuge.predict path/to/street_photo.jpg
```

The first photo prediction downloads the ImageNet ResNet50 weights (~100 MB)
once. Example output:

```json
{
  "pathway": "photo",
  "label": "Poor/Limited",
  "soft_distribution": {"Poor/Limited": 0.2997, "Moderate": 0.5498, "Good/Excellent": 0.1505},
  "expected_agreement": 0.2997,
  "raw_scores": {"Poor/Limited": 0.5339, "Moderate": 0.4385, "Good/Excellent": 0.0276}
}
```

For a dataset photo, the measurement pathway uses its saved 12 fractions:

```bash
python -m heat_refuge.predict --image-id 1NUxCjoNOPQRaucklRHtSCfejnvTHQTaB
```

For any other photo, `--measure` first computes the 12 fractions with
UperNet-ConvNeXt segmentation (~0.3 GB download on first use, a few seconds per
photo on a CPU), then runs the measurement pathway. The output also lists the
measurements:

```bash
python -m heat_refuge.predict --measure path/to/street_photo.jpg
python -m heat_refuge.measure photo1.jpg photo2.jpg   # just the 12 values
```

From Python:

```python
from heat_refuge.predict import HeatRefugePredictor

model = HeatRefugePredictor()
model.from_photo('street.jpg')
model.measure_photo('street.jpg')   # segmentation → 12 fractions → forest
model.from_measurements({'frac_tree': 0.31, 'frac_open_sky': 0.05, 'frac_street': 0.03})
```

### Reading the output

| Field | Meaning |
| --- | --- |
| `label` | The hard-label model's class. |
| `soft_distribution` | The soft-label model's estimate of how five raters would split across the three classes (sums to 1). |
| `expected_agreement` | The soft share for the predicted class: how much of a five-person panel is expected to agree with `label`. Use it as the confidence score. |
| `raw_scores` / `class_scores` | The hard model's own per-class scores. The highest one is the label. Ridge scores are not probabilities; forest scores are the average of the trees' votes. |

## Reproduce everything

All commands run from the repository root. Each one rewrites files in `models/`.

| Step | Command | Time on a laptop CPU |
| --- | --- | --- |
| Score the saved models on the test split, write `models/metrics.json` | `python -m heat_refuge.evaluate` | seconds |
| Retrain the balanced random forest | `python -m heat_refuge.train_forest` | seconds |
| Retrain both soft-label models | `python -m heat_refuge.train_soft_heads` | seconds |
| Retrain the distilled ResNet50 head (add `--cv` for the nested CV) | `python -m heat_refuge.train_distilled` | ~10 s (minutes with `--cv`) |
| Download the 451 photos into `images/` | `python -m heat_refuge.download_images` | a few minutes |
| Re-encode the photos with ResNet50 | `python -m heat_refuge.extract_features` | a few minutes |
| Check the segmentation reproduces the saved measurements | `python -m heat_refuge.check_measure` | ~1 min |
| Export the website data | `python -m heat_refuge.export_web --out ../heat-refuge-web/static` | ~20 s |

Retraining from this repository reproduces the saved models exactly: identical
forest probabilities, soft distributions and distilled-head scores. Training
uses the shipped feature cache, so the photos are only needed to rebuild that
cache or to export the website. Re-encoding the team's original photo files
reproduces the cache bit for bit. The image hosts now serve re-encoded copies,
so features from freshly downloaded photos differ slightly: in spot checks
labels were unchanged and soft shares moved by at most 2 percentage points. A
few source links may have gone offline; `download_images` lists any it could
not fetch.

## Results on the 91-photo test split

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Majority baseline (always Poor/Limited) | 0.681 | 0.270 |
| Balanced random forest | **0.747** | **0.573** |
| Distilled ResNet50 | **0.747** | 0.515 |

| Soft-label model | JS divergence ↓ | Cross-entropy ↓ |
| --- | ---: | ---: |
| Constant training distribution (baseline) | 0.149 | 0.901 |
| Soft visual Ridge | **0.114** | **0.833** |
| Soft spatial Ridge | 0.127 | 1.013 |

Prediction time on a laptop CPU: about 35 ms from measurements and about
100 ms for a photo (after the one-off model load). Details are in
[MODEL_CARD.md](MODEL_CARD.md).

## Repository layout

```
heat_refuge/                 Python package
  config.py                  paths, class names, the 12 feature names
  data.py                    loading splits, ratings and cached features; ground-truth rule
  encoder.py                 frozen ResNet50 feature extractor
  measure.py                 photo → the 12 visual fractions (UperNet-ConvNeXt segmentation)
  check_measure.py           re-measures dataset photos and compares with the saved values
  heads.py                   random forest, kernel ridge head and shared helpers
  metrics.py                 macro-F1, accuracy, Jensen–Shannon divergence and friends
  predict.py                 HeatRefugePredictor + command line
  evaluate.py                test-set scores and timing → models/metrics.json
  train_forest.py            balanced random forest
  train_soft_heads.py        soft visual and soft spatial Ridge models
  train_distilled.py         distilled ResNet50 head
  extract_features.py        rebuild data/features/resnet50_spatial.npz from the photos
  download_images.py         fetch the photos from their original sources
  export_web.py              data for the website
data/
  splits/{train,validation,test}.csv   12 fractions, hard label, vote shares (prob_1..3)
  ratings.csv                the 2,255 individual ratings (anonymised: rater 1–5 per photo)
  images.csv                 city, scene, source, licence, attribution and URL per photo
  agreement.csv              inter-annotator agreement (five and three classes)
  features/resnet50_spatial.npz   cached ResNet50 features for all 451 photos
models/
  balanced_rf.joblib  soft_visual.joblib  resnet_distilled.joblib  soft_spatial.joblib
  metrics.json
exploratory/                 every model family tried before the final choice
  README.md                  guide: what was tried, how, and the results
  results/                   result files and re-run logs
  scripts/  notebooks/       the archived experiment code
```

Photos are not stored here: each one keeps its own licence (see
`data/images.csv`), and `download_images.py` fetches them from their sources.

## Licences

- **Code and trained models:** MIT (see [LICENSE](LICENSE)).
- **Annotations** (`data/ratings.csv`, the labels in `data/splits/`):
  CC BY 4.0.
- **Photos:** each keeps its original licence and attribution from Wikimedia
  Commons, KartaView or Panoramax, listed per photo in `data/images.csv`.
- **ResNet50 weights:** downloaded from torchvision (BSD-3-Clause), trained on
  ImageNet.
- **UperNet-ConvNeXt weights:** `openmmlab/upernet-convnext-small` from Hugging
  Face (MIT), trained on ADE20K.

## Credits

- Balanced random forest approach: **Mohammad Hassan** (ARI 410/510 classmate,
  Phase 2b competition entry).
- Pretrained ResNet50: torchvision. Libraries: scikit-learn, PyTorch, pandas,
  NumPy, SciPy.
- Parts of the code and documentation were written with the help of AI coding
  assistants and reviewed by the team.
