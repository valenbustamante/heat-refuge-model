# Exploratory models: everything we tried

This folder records every model family the team tried on the Heat Refuge task
before choosing the deployed models, and the results each one produced. The
deployed models and their clean training code are in the main package
(`heat_refuge/`); this folder is the lab notebook behind that choice.

- `results/`: the result files exactly as the experiments wrote them (CSV/JSON),
  plus logs of the experiments re-run for this record (`results/reruns/`).
- `scripts/`: the experiment scripts, archived as they were run. They read the
  original project layout (Label Studio export, spreadsheet, private answer key,
  cached embeddings), so they are a record rather than ready-to-run code. The
  absolute project path at the top of each script is replaced with `Path(".")`.
- `notebooks/`: `modeling.ipynb` (Phase 2a baselines and feature ablations) and
  `modelingHard.ipynb` (Phase 3 tree-model comparison), with their outputs.

## How to read the numbers

- **Task.** Unless stated otherwise: three classes (Poor/Limited, Moderate,
  Good/Excellent), hybrid ground truth (unique top vote; ties go to the rounded
  mean score), fixed split of 292 train / 68 validation / 91 test photos.
- **Test macro-F1** is the competition metric: F1 per class, averaged with equal
  weight. **Private** is the 46-photo half of the test split that decided the
  Kaggle leaderboard.
- **CV macro-F1** is cross-validated on the 360 train + validation photos
  (stratified 4- or 5-fold, repeated; the exact scheme is noted per family).
- **Soft-label models** are scored with the Jensen–Shannon divergence (JS, base 2)
  between predicted and observed vote shares: 0 is identical, lower is better.
- A test macro-F1 of 0.270 is what always answering Poor/Limited scores.

## Summary

| # | Family | Best model in family | Test macro-F1 | Test accuracy | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| 1 | Dummy baselines | Majority class | 0.270 | 0.681 | reference |
| 2 | Classic image features (HOG, colour, raw pixels) | Logistic regression, raw RGB + PCA | 0.529 | 0.615 | Phase 2a host baseline |
| 3 | Tree models on the 12 visual fractions | **Balanced random forest** | **0.573** | **0.747** | **deployed** (measurements) |
| 4 | Frozen pretrained embeddings + linear/MLP heads | Logistic regression, ResNet50 + fractions | 0.505 | 0.659 | not adopted |
| 5 | Embedding ensembles, gradient boosting and stacking | Logistic stack of forest + embeddings | 0.529 | 0.670 | not adopted |
| 6 | k-NN / nearest centroid on embeddings | k-NN on ResNet50, k = 1 | 0.495 | 0.648 | not adopted |
| 7 | CLIP zero-shot and linear probe | CLIP ViT-B/32 linear probe | 0.476 | 0.659 | not adopted |
| 8 | Fine-tuned CNN / ViT backbones | CLIP ViT-B/32 (seed 42) | 0.507 | 0.648 | not adopted (unstable across seeds) |
| 9 | Kernel ridge heads on frozen ResNet50 (image search) | Spatial ResNet50 | 0.533 | 0.725 | compared |
| 10 | Distilled ResNet50 (forest as teacher) | **Distilled ResNet50** | 0.515 | **0.747** | **deployed** (photos) |
| 11 | Soft-label regressors | **Soft visual Ridge** (JS 0.114) | — | — | **deployed** (the web app's only split model; Soft spatial Ridge kept for comparison) |
| 12 | LLM pilot (ChatGPT) | 3-class hard choice, 13 test photos | 0.233 | 0.538 | not adopted |

---

## 1. Dummy baselines

Notebook: `notebooks/modeling.ipynb` · results: `results/phase2a_baselines/<mode>/hard_baseline_metrics.csv`

| Model | Test accuracy | Test macro-F1 | Ordinal MAE |
| --- | ---: | ---: | ---: |
| Uniform random | 0.308 | 0.222 | 0.890 |
| Always Poor/Limited (majority) | 0.681 | 0.270 | 0.385 |

## 2. Classic image features with logistic regression and MLP (Phase 2a)

Notebook: `notebooks/modeling.ipynb` · results: `results/phase2a_baselines/`

Feature sets: HOG on 64 × 64 images, 16-bin RGB histograms, 32 × 32 raw RGB
compressed with PCA (fitted on training data only), the 12 visual fractions,
and combinations. Logistic regression (regularisation chosen on validation) and
a one-hidden-layer MLP (32 units). The feature set for each model was chosen
on **validation** macro-F1, then the model was refitted on train + validation.

Validation macro-F1 by feature set (`feature_ablation_validation.csv`):

| Feature set | Logistic regression | MLP |
| --- | ---: | ---: |
| HOG | 0.367 | 0.373 |
| RGB histogram | 0.453 | **0.522** |
| HOG + RGB histogram | 0.466 | 0.404 |
| Raw RGB + PCA | **0.478** | 0.416 |
| HOG + RGB + raw PCA | 0.418 | 0.442 |
| Visual fractions | 0.393 | 0.481 |
| HOG + RGB + fractions | 0.415 | 0.445 |
| Raw RGB PCA + fractions | 0.468 | 0.470 |
| All combined | 0.430 | 0.425 |

Selected models on the test split:

| Model | Selected features | Test accuracy | Test macro-F1 | Ordinal MAE |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | Raw RGB + PCA | 0.615 | 0.529 | 0.451 |
| MLP | RGB histogram | 0.670 | 0.369 | 0.341 |

These two became the host baselines on the Kaggle leaderboard (0.473 and 0.380
private macro-F1).

### Other target definitions and the five-class task

The same notebook was run with other ground-truth rules. Their splits differ,
so the scores are not directly comparable with the table above.

| Mode | Target | Test photos | Majority macro-F1 | Logistic macro-F1 | MLP macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `3_class` | unique top vote only (ties dropped) | 76 | 0.300 | 0.415 | 0.341 |
| `3_class_score_label` | rounded mean score for every photo | 91 | 0.242 | 0.389 | 0.427 |
| `3_class_hybrid` | **unique top vote, mean score on ties (chosen)** | 91 | 0.270 | 0.529 | 0.369 |
| `5_class_hybrid` | five original categories, hybrid rule | 91 | 0.132 | 0.252 | 0.289 |

The five-class task was dropped as the main task: only 4 photos are
Excellent, and five-class agreement between raters is lower (exact pairwise
agreement 34.9% vs 55.8%).

## 3. Tree models on the 12 visual fractions (Phase 3)

Notebook: `notebooks/modelingHard.ipynb` · results: `results/hard_label_zoo/hard_results.csv`

Inputs: the 12 precomputed fractions (tree, vegetation, sky, street, sidewalk,
building, vehicle, street furniture, shade structure, water, blue sky, ground
shadow), median imputation for the 42–43 missing `sky_blue` / `ground_shadow`
values.

| Model | CV macro-F1 (5-fold × 3) | Test macro-F1 | Private macro-F1 | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression (balanced) | 0.444 ± 0.053 | — | — | — |
| Extra trees | 0.425 ± 0.047 | — | — | — |
| **Balanced random forest** (Mohammad Hassan's approach) | 0.402 ± 0.033 | **0.573** | **0.641** | **0.747** |
| 50 bagged random forests | — | 0.573 | 0.641 | 0.747 |
| 50 bagged extra-trees | — | 0.558 | 0.579 | 0.692 |

Bagging 50 forests gave exactly the same predictions as a single forest, so the
single forest was kept. Mohammad Hassan's original entry scored 0.671 on the
private leaderboard.

## 4. Frozen pretrained embeddings with linear and MLP heads

Scripts: `scripts/extract_embeddings.py`, `scripts/embedding_model.py` ·
results: `results/pretrained_embeddings/embedding_results.csv`

Frozen DINOv2 and ResNet50 embeddings (reduced to 128 dimensions), optionally
concatenated with the 12 fractions. CV is 5-fold × 3 on the 360 development
photos.

| Model | CV macro-F1 | Test macro-F1 | Private macro-F1 | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| Random forest, fractions only (reference) | 0.402 | 0.580 | 0.641 | 0.758 |
| Logistic, DINOv2 | 0.458 | 0.402 | 0.402 | 0.659 |
| Logistic, DINOv2 + fractions | 0.458 | 0.402 | 0.402 | 0.659 |
| MLP, DINOv2 + fractions | 0.452 | 0.450 | 0.465 | 0.725 |
| Logistic, ResNet50 + fractions | 0.445 | 0.505 | 0.560 | 0.659 |
| Logistic, DINOv2 + ResNet50 + fractions | 0.460 | 0.499 | 0.458 | 0.703 |

The embedding models scored higher in cross-validation but lower on the test
and private splits than the forest.

## 5. Ensembles and stacking

Scripts: `scripts/embedding_ensemble.py`, `scripts/stacking.py` ·
logs: `results/reruns/embedding_ensemble.log`, `results/reruns/stacking.log`

Equal-weight probability averages (`embedding_ensemble.py`):

| Ensemble | Test macro-F1 | Private macro-F1 | Out-of-fold macro-F1 |
| --- | ---: | ---: | ---: |
| Forest (fractions) | 0.580 | 0.641 | 0.382 |
| Logistic, DINOv2 | 0.402 | 0.402 | 0.445 |
| Logistic, ResNet50 | 0.505 | 0.560 | 0.434 |
| Forest + DINOv2 | 0.422 | 0.414 | 0.448 |
| Forest + ResNet50 | 0.516 | 0.573 | 0.462 |
| DINOv2 + ResNet50 | 0.429 | 0.524 | 0.466 |
| Forest + DINOv2 + ResNet50 | 0.465 | 0.547 | 0.418 |

Gradient-boosted trees and stacking (`stacking.py`; embeddings reduced to 128
dimensions):

| Model | Inputs | Test macro-F1 | Private macro-F1 | Test accuracy |
| --- | --- | ---: | ---: | ---: |
| LightGBM | fractions | 0.446 | 0.389 | 0.681 |
| LightGBM | fractions + DINOv2 | 0.503 | 0.554 | 0.725 |
| LightGBM | fractions + CLIP | 0.397 | 0.328 | 0.703 |
| LightGBM | fractions + ResNet50 | 0.486 | 0.587 | 0.714 |
| LightGBM | fractions + all embeddings | 0.387 | 0.383 | 0.703 |
| XGBoost | fractions + all embeddings | 0.351 | 0.383 | 0.681 |
| Logistic stacking (meta-model on 5-fold out-of-fold probabilities of the forest + DINOv2, CLIP, ResNet50 logistic models) | all | **0.529** | 0.491 | 0.670 |

The logistic stack had a CV macro-F1 of 0.474 ± 0.047. The CV here re-uses the
out-of-fold probabilities rather than nesting the base models, so it is not
comparable with the nested CV of section 9.

## 6. k-NN and nearest centroid on embeddings

Script: `scripts/knn_stacking.py` · log: `results/reruns/knn_stacking.log`

Cosine k-NN on full-size embeddings, nearest class centroid, and a second
round of stacking with five base models (forest on fractions + logistic
regression on DINOv2, CLIP ViT-B/32, CLIP ViT-L/14 and ResNet50).

Best k per embedding:

| Model | Test macro-F1 | Private macro-F1 | Test accuracy |
| --- | ---: | ---: | ---: |
| k-NN, ResNet50, k = 1 | **0.495** | 0.530 | 0.648 |
| k-NN, CLIP ViT-B/32, k = 3 | 0.486 | 0.534 | 0.714 |
| k-NN, CLIP ViT-L/14, k = 1 | 0.418 | 0.459 | 0.582 |
| k-NN, DINOv2, k = 1 | 0.396 | 0.454 | 0.560 |
| Nearest centroid, CLIP ViT-B/32 | 0.450 | 0.534 | 0.593 |
| Nearest centroid, DINOv2 | 0.325 | 0.350 | 0.495 |

All k values (1, 3, 5, 10, 20) are in the log; most score between 0.30 and 0.40.

| Stacking meta-model (five base models) | CV macro-F1 | Test macro-F1 | Private macro-F1 |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.443 | **0.529** | **0.563** |
| Random forest | **0.496** | 0.448 | 0.457 |
| LightGBM | 0.460 | 0.409 | 0.390 |

## 7. CLIP zero-shot and linear probe

Script: `scripts/clip_model.py` · log: `results/reruns/clip_model.log`

CLIP ViT-B/32 and ViT-L/14. **Zero-shot:** each class is described by text
prompts and a photo gets the class with the most similar prompts. **Linear
probe:** logistic regression on the frozen CLIP image embedding.

Prompts (from the script): Poor/Limited — “a hot exposed street with no
shade”, “paved surface in direct sunlight”, …; Moderate — “a partly shaded urban
street”, …; Good/Excellent — “a cool shady tree-covered park”, ….

| Model | CV macro-F1 | Test macro-F1 | Private macro-F1 | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| CLIP ViT-B/32, zero-shot | — | 0.377 | 0.478 | 0.462 |
| CLIP ViT-L/14, zero-shot | — | 0.379 | 0.415 | 0.462 |
| CLIP ViT-B/32, linear probe | 0.476 ± 0.092 | **0.476** | 0.460 | **0.659** |
| CLIP ViT-L/14, linear probe | 0.441 ± 0.082 | 0.411 | **0.507** | 0.582 |

Zero-shot accuracy (0.46) is below always answering Poor/Limited (0.68);
training a linear probe on the labels raises test macro-F1 to 0.476.

## 8. Fine-tuned backbones

Scripts: `scripts/finetune_image.py` (ResNet18 / other torchvision CNNs),
`scripts/finetune_clip.py` (CLIP ViT-B/32, last 3 blocks unfrozen, 15 epochs),
`scripts/finetune_dinov2.py` (DINOv2, last 4 blocks unfrozen, 25 epochs) ·
logs: `results/reruns/finetune_*.log`

Each run fine-tunes on the 292 training photos, picks the epoch with the best
validation macro-F1, and reports the test split.

Re-run results (`results/reruns/finetune_*.log`). “Flip” means the test
prediction averages the photo and its mirror image.

| Backbone | Seed | Best validation macro-F1 | Test macro-F1 | Test macro-F1 without flip | Private macro-F1 | Test accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | 42 | 0.651 | 0.503 | **0.590** | **0.613** | 0.692 |
| ResNet18 | 304 | 0.556 | 0.350 | 0.361 | 0.382 | 0.681 |
| ResNet50 | 42 | 0.442 | 0.350 | 0.356 | 0.356 | 0.681 |
| ResNet50 | 304 | 0.709 | 0.500 | 0.477 | 0.606 | 0.692 |
| CLIP ViT-B/32 | 42 | 0.591 | **0.507** | — | 0.589 | 0.648 |
| CLIP ViT-B/32 | 304 | 0.686 | 0.465 | — | 0.576 | 0.670 |
| DINOv2 | 42 | 0.164 | 0.177 | — | 0.168 | 0.231 |
| DINOv2 | 304 | 0.037 | 0.041 | — | 0.041 | 0.066 |

The original project run of ResNet18 (seed 42, no flip) recorded 0.597, in line
with the 0.590 above. Results swing widely with the random seed (ResNet18:
0.350–0.590; ResNet50: 0.350–0.500), and DINOv2 fine-tuning collapsed in both
runs, ending up predicting the rarest class (Good/Excellent) for most photos.
With only 292 training photos, fine-tuning was not adopted.

## 9. Kernel ridge heads on frozen ResNet50 (image search)

Script: `scripts/image_search.py` · results: `results/image_models/`
(`development_cv.csv`, `benchmark_metrics.csv`, `selection.json`)

Frozen ImageNet ResNet50 on the whole photo, padded to 320 × 320. Feature
blocks: global pool, top/middle/bottom bands of the last two stages ("layout",
"texture") and colour/brightness histograms ("appearance"). A class-weighted
kernel ridge head (cosine or RBF kernel) is tuned by nested CV: 4-fold inner
search inside 4-fold outer folds, repeated 3 times on the 360 development
photos.

| Model | Input at prediction | Nested CV macro-F1 | Test macro-F1 | Test accuracy | Good/Excellent found |
| --- | --- | ---: | ---: | ---: | ---: |
| Balanced random forest (reference) | 12 fractions | 0.417 | **0.573** | **0.747** | 2 / 6 |
| Spatial ResNet50 (layout + texture) | photo | 0.485 | 0.533 | 0.725 | 2 / 6 |
| ResNet50 + colour and illumination | photo | 0.503 | 0.455 | **0.747** | 0 / 6 |
| CLIP + DINOv2 + spatial ResNet50 | photo | 0.492 | 0.431 | 0.670 | 1 / 6 |
| Centre-crop ResNet50 | photo | 0.471 | 0.436 | 0.736 | 0 / 6 |
| Spatial ResNet50 blended with the forest | photo + fractions | 0.470 | 0.447 | 0.725 | 0 / 6 |

## 10. Distilled ResNet50 (deployed for photos)

Final code: `heat_refuge/train_distilled.py` · results: `results/image_models/distilled_*.csv`

The image-search head, trained on a mix of 35% hard label, 32.5% vote shares
and 32.5% out-of-bag forest predictions (the forest is the teacher, used only
during training). The search covered 324 configurations (feature blocks,
kernel, α, target mix, class weighting).

| Model | Nested CV macro-F1 | Test macro-F1 | Private macro-F1 | Test accuracy | Good/Excellent found |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distilled ResNet50 | **0.511** ± 0.034 | 0.515 | 0.444 | **0.747** | 1 / 6 |

Selected: layout + texture + appearance, cosine kernel, α = 0.5, class weight
exponent 1.0. It had the best cross-validated macro-F1 of every photo-only
model and matches the forest's accuracy, which is why it serves uploaded
photos.

## 11. Soft-label models (vote-share prediction)

Notebook: `notebooks/modeling.ipynb` (first round) · final code:
`heat_refuge/train_soft_heads.py` · results: `results/phase2a_baselines/*/soft_baseline_metrics.csv`,
`results/soft_label/soft_head_metrics.csv`

| Model | Features | Test JS ↓ | Cross-entropy ↓ | Disagreement error ↓ | Disagreement ranking ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Constant training distribution | none | 0.149 | 0.901 | 0.371 | — |
| Ridge (Phase 2a) | raw RGB PCA + fractions | 0.116 | 0.861 | 0.302 | 0.481 |
| Soft MLP (Phase 2a) | fractions | 0.171 | 1.729 | 0.341 | 0.134 |
| **Soft visual Ridge** (deployed, both pathways) | 12 fractions | **0.114** | **0.833** | 0.308 | 0.399 |
| **Soft spatial Ridge** (not used by the web app) | ResNet50 layout + texture | 0.127 | 1.013 | **0.270** | **0.495** |

Validation JS by feature set for the Phase 2a Ridge
(`feature_ablation_soft_validation.csv`): HOG 0.184, RGB histogram 0.118, raw
RGB PCA 0.110, fractions 0.101, raw RGB PCA + fractions **0.096**; constant
baseline 0.139. On the five-class task the Ridge reached JS 0.181 against 0.226
for the constant baseline.

## 12. LLM pilot

Script: `scripts/score_llm_test.py` · results: `results/llm_pilot/metrics.csv`

ChatGPT was asked for a three-class choice and a five-class probability vector
for 50 photos. Thirteen of them are in the test split.

| Photos | Task | Accuracy | Macro-F1 | JS ↓ |
| --- | --- | ---: | ---: | ---: |
| 13 test photos | 3-class hard choice | 0.538 | 0.233 | — |
| 13 test photos | 3-class vote shares | — | — | 0.146 |
| all 50 photos (mixed splits) | 3-class hard choice | 0.460 | 0.455 | — |
| all 50 photos (mixed splits) | 3-class vote shares | — | — | 0.192 |

It needs a paid API and takes seconds per photo, so it was not pursued.

## Why the deployed models were chosen

- **Balanced random forest:** highest test (0.573) and private (0.641)
  macro-F1 of every model tried. It is small (2.3 MB), free and fast on a CPU,
  but it needs the 12 fractions.
- **Distilled ResNet50:** the best cross-validated photo-only model (0.511). It
  matches the forest's test accuracy, needs only the photo, and learned from the
  forest during training.
- **Soft visual Ridge:** the lowest JS divergence (0.114). The web app uses it
  for the split in both pathways, so a photo gets one split whichever pathway is
  chosen. Soft spatial Ridge has the best disagreement ranking (0.495) and is
  kept for comparison and for `heat_refuge.predict`, but the web app does not use it.
