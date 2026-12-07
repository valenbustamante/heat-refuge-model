# Dataset Card — Perceived Heat-Refuge Suitability in Urban Streetscapes

**451 street-level photos of streets, plazas and parks in 33 cities, each rated
by five people on how suitable the place appears as a refuge from extreme
heat.** The dataset supports two tasks: predicting one class per photo (hard
label) and predicting how the five ratings are spread (soft label).

- **Curated by:** Suleman Saddet, David Vargas, Valentina Bustamante
  (ARI 410/510 Machine Learning).
- **Languages:** not applicable (images and categorical ratings).
- **Licence:** annotations CC BY 4.0; each photo keeps its own licence (see
  below).

## Data collection

- **Sources:** Wikimedia Commons (272 photos), KartaView (104) and Panoramax
  (75), all openly licensed street-level imagery.
- **Coverage:** 33 cities: Athens, Austin, Bangkok, Barcelona, Berlin, Bordeaux,
  Bucharest, Buenos Aires, Cairo, Delhi, Detroit, Houston, Istanbul, Los
  Angeles, Lyon, Madrid, Marseille, Mexico City, Montpellier, Mumbai, New York,
  Paris, Perth, Phoenix, Rio de Janeiro, Rome, São Paulo, Seville, Singapore,
  Sydney, Tel Aviv, Tokyo and Valencia.
- **Scene types:** street (239), plaza (121), park (91). Season tags: leaf-on
  (351), tropical (58), shoulder season (22), leaf-off (3), unknown (17).
- **Selection:** a curated sample chosen by the team from the three sources.
  It is not a representative survey of any city.
- **Visual measurements:** for each photo, 12 values between 0 and 1 were
  computed: the share of the image covered by tree canopy,
  other vegetation, open sky, street, sidewalk, buildings, vehicles, street
  furniture, shade structures and water, plus a blue-sky score and a
  ground-shadow score. `sky_blue` and `ground_shadow` are missing for some
  photos. They come from UperNet-ConvNeXt semantic segmentation (ADE20K
  classes); `heat_refuge/measure.py` reproduces them.

## Annotation

- **Tool:** Label Studio.
- **Question shown to annotators:** *“Based only on what is visually
  observable, how suitable does this place appear as a refuge from extreme
  heat?”*
- **Answer options (ordered):** Poor, Limited, Moderate, Good, Excellent.
- **Process:** each photo was rated independently by five different annotators.
  Cancelled ratings were ignored, and if an annotator rated a photo twice only
  the last rating was kept. Of 1,000 annotation tasks, the **451 photos with
  exactly five valid ratings** form the dataset (**2,255 ratings**).
- **Rating counts:** Poor 554, Limited 880, Moderate 481, Good 269,
  Excellent 71.
- **Privacy:** annotator identities are removed; `ratings.csv` numbers the
  raters 1–5 within each photo only.

## Agreement

| Measure (451 photos, five ratings each) | Five categories | Three classes |
| --- | ---: | ---: |
| Pairs of raters giving the same answer | 34.9% | 55.8% |
| Fleiss’ kappa (nominal) | 0.103 | 0.162 |
| Krippendorff’s alpha (ordinal) | 0.304 | 0.251 |

How the five merged ratings split per photo:

| Split | Photos |
| --- | ---: |
| 5–0–0 (all five in one class) | 112 |
| 4–1–0 | 124 |
| 3–2–0 | 80 |
| 3–1–1 | 62 |
| 2–2–1 (tied top vote) | 73 |

Disagreement is a central feature of this task, which is why the dataset
provides a soft label alongside the hard label.

## Ground truth

1. Merge the five answers into three classes: **Poor + Limited → Poor/Limited**,
   **Moderate → Moderate**, **Good + Excellent → Good/Excellent**.
2. **Hard label:** the class with the unique highest count. If the top count is
   tied (73 photos), take the mean score on a 1–3 scale and round it to the
   nearest class, with halves rounded up.
3. **Soft label:** the share of the five ratings in each class (`prob_1`,
   `prob_2`, `prob_3` in the order above), for every photo including ties.

`heat_refuge.data.hybrid_label` implements rule 2 and reproduces all 451 stored
labels.

## Splits and label distribution

Stratified by hard label (seed 304):

| Split | Photos | Poor/Limited | Moderate | Good/Excellent |
| --- | ---: | ---: | ---: | ---: |
| Train | 292 | 199 | 74 | 19 |
| Validation | 68 | 47 | 17 | 4 |
| Test | 91 | 62 | 23 | 6 |
| **Total** | **451** | **308 (68.3%)** | **114 (25.3%)** | **29 (6.4%)** |

The test split was the Kaggle competition's answer key (45 public / 46 private
photos). Now that the competition is over, its labels are included.

## Competition leaderboard (Phase 2b)

Final private leaderboard, macro-F1 on the 46-photo private half:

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

## Files

| File | Contents |
| --- | --- |
| `data/splits/{train,validation,test}.csv` | `image_id`, `image_path`, the 12 measurements, `label` (hard label), `prob_1..3` (soft label) |
| `data/ratings.csv` | `image_id`, `rater` (1–5), `rating` (five-level answer), `class` (merged) |
| `data/images.csv` | city, scene, season, source, latitude/longitude, rating entropy, split, licence, attribution, source page and download URL |
| `data/agreement.csv` | agreement measures on the five- and three-class scales |
| `data/features/resnet50_spatial.npz` | frozen ResNet50 features for every photo (see the model card) |

Photos are downloaded from their sources with
`python -m heat_refuge.download_images`.

## Licences and responsible use

- **Photos** keep their individual licences (CC BY-SA 4.0, CC BY-SA 3.0, CC BY
  2.0/3.0/4.0, CC0, Etalab 2.0, public domain and others), with attribution and
  source page for each photo in `data/images.csv`. Reuse a photo under its own
  licence.
- **Annotations** (ratings, labels, measurements) are released under CC BY 4.0.
- **Sensitive content:** street-level photos may show people, faces or vehicle
  number plates, as published by their original sources. The dataset adds no
  personal information, and annotator identities are removed.
- **Use:** the labels describe how places *look* to five people. They are not
  temperature, heat-exposure or thermal-comfort measurements, and must not be
  used for heat-safety decisions.

## Limitations

- Five ratings per photo capture disagreement but not the views of any wider
  population.
- The Good/Excellent class is rare (29 photos), so it has the fewest examples
  to learn from.
- City, source platform, season and selection are confounded; the dataset does
  not support causal or climate claims.
- The 12 measurements come from an automatic segmentation model, not from
  people; segmentation errors (e.g. thin shadows, backlit white skies) carry
  into them.
