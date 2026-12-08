# Model Card — Heat Refuge Project

Four small models predict how suitable an urban place **looks** as a refuge
from extreme heat, from a street-level photo. They come in two pathways, and
each pathway has one model per learning target.

| Pathway | Hard-label model (one class) | Soft-label model (share of raters per class) | File |
| --- | --- | --- | --- |
| Measurements | Balanced random forest | Soft visual Ridge | `models/balanced_rf.joblib`, `models/soft_visual.joblib` |
| Photo | Distilled ResNet50 head | Soft spatial Ridge | `models/resnet_distilled.joblib`, `models/soft_spatial.joblib` |

- **Developed by:** Suleman Saddet, David Vargas, Valentina Bustamante
  (ARI 410/510 Machine Learning).
- **Random forest approach:** Mohammad Hassan (classmate), from his Phase 2b
  competition entry.
- **Training data:** the 360 train + validation photos of the
  [Heat Refuge dataset](DATASET_CARD.md). Evaluation uses the 91-photo test split.
- **Classes:** `Poor/Limited`, `Moderate`, `Good/Excellent` (ordered).
- **Licence:** MIT for code and model files.

## Intended use

- **In scope:** estimating how a street, plaza or park *appears* to people as a
  refuge from heat, and how much people would disagree about it. Teaching and
  exploring perception-based urban analysis.
- **Out of scope:** anything that depends on actual heat. The models do not
  measure temperature, heat exposure, thermal comfort or safety, and must not be
  used for heat-safety or emergency decisions, or to rank real places for
  public-health purposes.
- **Input:** a daytime, outdoor, street-level photo (photo pathway), or the 12
  visual fractions of a photo (measurement pathway).

## How each model works

### Measurements pathway

**Input:** 12 values between 0 and 1 per photo: the share of the image covered
by tree canopy, other vegetation, open sky, street, sidewalk, buildings,
vehicles, street furniture, shade structures and water, plus a blue-sky score
and a ground-shadow score. They are saved for the dataset photos. For a new
photo, `heat_refuge/measure.py` computes them with UperNet-ConvNeXt semantic
segmentation (ADE20K classes, `openmmlab/upernet-convnext-small` at 576 px),
the same extractor that produced the dataset values. Re-measuring all 442
downloadable dataset photos with it gives the same forest label as the saved
values for 100% of them when measured from the original collected files, and
99.1% when measured from photos fetched by `download_images` (those are not
byte-identical: the collection step re-saved each photo at 1280 px). Values from
the original files differ by at most 0.004 for 99% of measurements
(`python -m heat_refuge.check_measure`).

- **Balanced random forest (hard label).** Median imputation for missing values,
  then `RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
  max_features=0.7, class_weight='balanced', random_state=42)`. The output is the
  class with the highest averaged tree vote. Approach by Mohammad Hassan.
- **Soft visual Ridge (soft label).** Median imputation with missing-value
  indicators, standardisation, then `Ridge(alpha=30)`. It is trained on
  75% observed vote shares + 25% one-hot hard label. Its output is clipped and
  rescaled to sum to 1.

### Photo pathway

**Input:** any photo. It is EXIF-rotated, padded (not cropped) to 320 × 320 and
passed through torchvision's ImageNet ResNet50 (`IMAGENET1K_V2`), which is
frozen and never fine-tuned. The features are pooled by top, middle and bottom
bands of the image (`layout`: last stage, `texture`: third stage), plus colour
and brightness histograms (`appearance`).

- **Distilled ResNet50 head (hard label).** A class-weighted cosine-kernel ridge
  regression on the layout, texture and appearance features (9,396 values per
  photo). It learns from 35% one-hot hard label, 32.5% observed vote shares and
  32.5% out-of-bag predictions of the balanced random forest (the teacher). The
  teacher is only used in training, so prediction needs nothing but the photo.
  Hyperparameters (views, kernel, α = 0.5, mixes, class balance) were chosen by
  4-fold cross-validated macro-F1 on the development photos. The output is the
  class with the highest ridge score.
- **Soft spatial Ridge (soft label).** Standardisation, then `Ridge(alpha=1)` on
  the layout and texture features, trained like the soft visual model.

The soft models are trained separately. Their distribution is **not** the hard
models' confidence, and the two outputs can point to different classes.

**In the web app** ([heat-refuge-web](https://github.com/valenbustamante/heat-refuge-web)) the expected split always comes from Soft visual Ridge, the soft model with the lower JS divergence, so a photo gets the same split in both pathways; uploaded photos are measured by segmentation first. Only the single class depends on the pathway. Soft spatial Ridge is still trained and evaluated here, and `heat_refuge.predict` uses it for photos.

### Output and confidence

Every prediction returns the hard `label`, the `soft_distribution`, and an
`expected_agreement`: the soft model's share for the predicted class. That share
is how much of a five-person panel the model expects to agree with the label,
and it serves as the confidence score. For example, 0.80 means about four of
five raters, and 0.30 means the scene is likely to divide people. The hard
models' raw class scores are returned too.

## Evaluation (91-photo test split)

The competition metric is **macro-F1**, which weights the three classes equally.
The test split has 62 Poor/Limited, 23 Moderate and 6 Good/Excellent photos.

| Model | Accuracy | Macro-F1 | Ordinal MAE | Good/Excellent found |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 0.681 | 0.270 | 0.385 | 0 / 6 |
| **Balanced random forest** | **0.747** | **0.573** | **0.253** | 2 / 6 |
| Distilled ResNet50 | **0.747** | 0.515 | 0.264 | 1 / 6 |

Confusion matrices (rows = people's label, columns = prediction; order
Poor/Limited, Moderate, Good/Excellent):

| | Balanced random forest | Distilled ResNet50 |
| --- | --- | --- |
| Poor/Limited | 58 · 4 · 0 | 58 · 4 · 0 |
| Moderate | 14 · 8 · 1 | 12 · 9 · 2 |
| Good/Excellent | 0 · 4 · 2 | 1 · 4 · 1 |

| Soft-label model | JS divergence ↓ | Cross-entropy ↓ | Disagreement error ↓ | Disagreement ranking (Spearman) ↑ |
| --- | ---: | ---: | ---: | ---: |
| Constant training distribution | 0.149 | 0.901 | 0.371 | — |
| **Soft visual Ridge** | **0.114** | **0.833** | 0.308 | 0.399 |
| Soft spatial Ridge | 0.127 | 1.013 | **0.270** | **0.495** |

JS divergence is the Jensen–Shannon divergence in base 2 between predicted and
observed vote shares (0 = identical, 1 = no overlap). “Disagreement” is the
normalised entropy of the five ratings.

All values are reproduced by `python -m heat_refuge.evaluate`, which writes
`models/metrics.json`.

## Choosing the approach (Phase 3, Step 1)

### Competition leaderboard

Final private leaderboard of the Phase 2b Kaggle competition (macro-F1 on the
46-photo private half):

| Rank | Participant | Score | Approach |
| --- | --- | ---: | --- |
| 1 | Mohammad Hassan | 0.67071 | Median impute + balanced random forest on the 12 features |
| 2 | Joyce Mitchual (Group 4) | 0.65565 | Logistic regression on the 12 features |
| 3 | Jayden Farrell | 0.59687 | Extra trees / ResNet18 / vote model |
| 4 | MD Sirajum Muneer (Group 5) | 0.54527 | CLIP + ResNet18 embeddings, soft-label ensembles |
| — | Host baseline: image logistic regression | 0.47345 | Logistic regression on pixels |
| 5 | Jaqueline Marroquin (Group 8) | 0.44606 | ResNet18 + logistic regression |
| — | Host baseline: image MLP | 0.38019 | MLP on pixels |
| 6 | Jerad Dunne (Group 1) | 0.37450 | DINOv2 + 12 features + MLP |
| — | Host baseline: majority class | 0.26839 | Always Poor/Limited |
| — | Host baseline: random | 0.21666 | Uniform random |

### Candidate comparison

| Candidate | Test macro-F1 | Test accuracy | Time per prediction (CPU) | Size | Runs on |
| --- | ---: | ---: | --- | ---: | --- |
| **Balanced random forest** (chosen) | **0.573** | **0.747** | ~35 ms | 2.3 MB | the 12 measurements |
| **Distilled ResNet50** (chosen for photos) | 0.515 | **0.747** | ~100 ms + one-off model load | 16 MB + ResNet50 (98 MB) | any photo |
| Logistic regression, raw RGB + PCA | 0.529 | 0.615 | ~10 ms | < 1 MB | any photo |
| MLP on RGB histograms | 0.369 | 0.670 | ~5 ms | < 1 MB | any photo |
| LLM pilot (ChatGPT, 3 classes) | — | 0.538 (13 photos) | seconds | paid API | any photo |
| Majority baseline | 0.270 | 0.681 | < 0.1 ms | — | — |

**Why these two.** The balanced random forest has the best macro-F1 on both the
full test split and the private leaderboard. It is tiny, free and fast on a CPU,
but it needs the 12 measurements, which for a new photo means running a
segmentation model first. To offer a lighter path for people's own photos, the
system adds the distilled ResNet50 head. It
learns from the forest during training but needs only the pixels at prediction
time. It was the strongest of the image-feature models we compared by
cross-validation on the development photos, it matches the forest's accuracy
(0.747, against 0.615 for the pixel logistic regression at a similar macro-F1),
and it runs on a free CPU instance. The paid LLM was ruled out on cost and
speed.

## Mistakes and limitations

- **Errors concentrate where people disagree.** Photos the forest gets wrong
  have a mean rating entropy of 0.717, against 0.425 for those it gets right
  (distilled model: 0.735 vs 0.419). Of the 17 test photos both models miss, 13
  are Moderate and 3 are Good/Excellent, with a mean entropy of 0.737. These are
  scenes on which the five raters themselves split.
- **The favourable classes are under-predicted.** The most common error is
  Moderate → Poor/Limited (14 of 23 forest errors, 12 of 23 distilled errors).
  Only 29 of 451 photos are Good/Excellent, so that class has the fewest
  examples to learn from.
- **Perception, not heat.** The target is a rule over five subjective ratings,
  not a physical measurement.
- **Scope of the photos.** The data are daytime street-level photos of streets,
  plazas and parks from 33 cities (Wikimedia Commons, KartaView, Panoramax).
  Indoor, aerial, night-time or heavily edited photos are outside what the
  models learned.
- **The measurement pathway needs the 12 fractions.** For a new photo they come
  from a segmentation model, which needs `transformers` and a ~0.3 GB download,
  and its errors (thin shadows missed, backlit white skies read as overcast)
  carry into the forest's input.

## Credits

- Balanced random forest: **Mohammad Hassan**, Phase 2b competition entry.
- Frozen ResNet50 (ImageNet weights): torchvision.
- Measurement extractor: UperNet-ConvNeXt (ADE20K) via Hugging Face
  `transformers`, ported from the team's image-tagging pipeline.
- Libraries: scikit-learn, PyTorch / torchvision, NumPy, SciPy, pandas.
