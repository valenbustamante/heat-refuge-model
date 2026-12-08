"""Export the data the Heat Refuge Project website shows (site.json + resized photos).

Needs the photos in images/ (python -m heat_refuge.download_images) and
models/metrics.json (python -m heat_refuge.evaluate).

    python -m heat_refuge.export_web --out ../heat-refuge-web/static
"""
import argparse
import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .config import DATA, IMAGES, LABELS, MERGE, MODELS, RAW_LABELS, VISUAL_FEATURES
from .data import cached_blocks, hybrid_label, load_ratings, load_split
from .predict import HeatRefugePredictor

# Training photos shown in the exhibit: six named scenes plus an even spread of
# disagreement within each class.
NAMED = {
    'wikimedia_39578863.jpg': 'Historic archway',
    'wikimedia_116049098.jpg': 'Heritage Square porch',
    'wikimedia_82341852.jpg': 'Lakeside park',
    'kartaview_954350.jpg': 'Street with parked cars',
    'wikimedia_62911959.jpg': 'Plaza with people',
    'wikimedia_193249237.jpg': 'Brick building',
}
QUOTA = {'Poor/Limited': 12, 'Moderate': 10, 'Good/Excellent': 8}
START = 'Heritage Square porch'


def rounded(values, digits=4):
    return [round(float(v), digits) for v in values]


def export_photo(path, out):
    stem = path.stem
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
        ratio = image.width / image.height
        for suffix, edge, quality in (('', 1600, 82), ('_t', 560, 78)):
            copy = image.copy()
            copy.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            copy.save(out / f'{stem}{suffix}.jpg', 'JPEG', quality=quality, optimize=True, progressive=True)
    return {'image': f'photos/{stem}.jpg', 'thumb': f'photos/{stem}_t.jpg', 'ratio': round(ratio, 4)}


def select_pool(train):
    chosen = list(train.index[train.filename.isin(NAMED)])
    for label, quota in QUOTA.items():
        candidates = train.loc[train.label.eq(label) & ~train.index.isin(chosen)]
        candidates = candidates.sort_values(['disagreement_entropy', 'image_id'])
        picks = np.unique(np.linspace(0, len(candidates) - 1, quota).round().astype(int))
        chosen.extend(candidates.index[picks])
    return train.loc[chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, required=True, help='the website static/ folder')
    parser.add_argument('--images', type=Path, default=IMAGES, help='folder with the dataset photos')
    args = parser.parse_args()

    metrics_path = MODELS / 'metrics.json'
    if not metrics_path.is_file():
        raise SystemExit('models/metrics.json is missing; run python -m heat_refuge.evaluate first')
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    images = pd.read_csv(DATA / 'images.csv', dtype={'image_id': str}).set_index('image_id')
    images['filename'] = images.image_path.str.split('/').str[-1]
    ratings = load_ratings()
    votes = {k: list(g.rating) for k, g in ratings.groupby('image_id', sort=False)}
    splits = {name: load_split(name) for name in ('train', 'validation', 'test')}
    model = HeatRefugePredictor()

    photos_dir = args.out / 'photos'
    if photos_dir.exists():
        shutil.rmtree(photos_dir)
    photos_dir.mkdir(parents=True)
    (args.out / 'data').mkdir(parents=True, exist_ok=True)

    def record(row, split):
        counts = [sum(MERGE[v] == c for v in votes[row.image_id]) for c in LABELS]
        if hybrid_label(counts) != row.label:
            raise ValueError(f'label rule mismatch for {row.image_id}')
        meta = images.loc[row.image_id]
        top = max(counts)
        return {
            'id': row.image_id, 'title': NAMED.get(meta.filename, f'{meta.scene.capitalize()} in {meta.city}'),
            'city': meta.city, 'scene': meta.scene, 'source': meta.source_platform, 'split': split,
            'votes': votes[row.image_id], 'counts': counts, 'label': row.label, 'tied': counts.count(top) > 1,
            'credit': {'attribution': str(meta.attribution), 'license': str(meta.license), 'url': str(meta.page_url)},
            **export_photo(args.images / meta.filename, photos_dir),
        }

    # Training photos used on The Study and Experiment pages.
    train = splits['train'].join(images[['filename', 'disagreement_entropy']], on='image_id')
    pool = select_pool(train.set_index('image_id', drop=False).rename_axis(None))
    proba, soft_v = model.measurement_arrays(pool)
    raw, soft_s = model.photo_arrays(cached_blocks(pool.image_id))
    photos, seen = [], {}
    for n, row in enumerate(pool.itertuples()):
        rec = record(row, 'train')
        seen[rec['title']] = seen.get(rec['title'], 0) + 1
        if seen[rec['title']] > 1:
            rec['title'] += f" ({seen[rec['title']]})"
        rec['pred'] = {
            'visual': {'label': LABELS[int(proba[n].argmax())], 'scores': rounded(proba[n]), 'soft': rounded(soft_v[n]),
                       'features': {k: (None if pd.isna(v) else round(float(v), 4))
                                    for k, v in pool.iloc[n][VISUAL_FEATURES].items()}},
            'image': {'label': LABELS[int(raw[n].argmax())], 'raw_scores': rounded(raw[n]), 'soft': rounded(soft_s[n])},
        }
        photos.append(rec)

    # Four held-out test photos illustrating agreement, a tie, the rare class and a miss.
    test = splits['test'].join(images[['disagreement_entropy']], on='image_id').reset_index(drop=True)
    t_proba, t_soft_v = model.measurement_arrays(test)
    t_raw, t_soft_s = model.photo_arrays(cached_blocks(test.image_id))
    test['forest'] = [LABELS[int(i)] for i in t_proba.argmax(1)]
    test['distilled'] = [LABELS[int(i)] for i in t_raw.argmax(1)]
    used, heldout = set(), []

    def pick(frame, ascending):
        for i in frame.sort_values(['disagreement_entropy', 'image_id'], ascending=ascending).index:
            if i not in used:
                used.add(i)
                return i
        return None

    t = test
    choices = [('agree', pick(t[t.forest.eq(t.label) & t.disagreement_entropy.le(0.05)], True)),
               ('split', pick(t[t.disagreement_entropy.ge(0.95)], False)),
               ('rare', pick(t[t.label.eq('Good/Excellent') & t.forest.ne('Good/Excellent')
                               & t.distilled.ne('Good/Excellent')], False)),
               ('wrong', pick(t[t.label.eq('Moderate') & t.forest.ne('Moderate')], False))]
    for kind, i in choices:
        if i is None:
            continue
        rec = record(test.loc[i], 'test')
        rec['kind'] = kind
        rec['pred'] = {'visual': {'label': test.forest[i], 'soft': rounded(t_soft_v[i])},
                       'image': {'label': test.distilled[i], 'soft': rounded(t_soft_s[i])}}
        heldout.append(rec)

    # Dataset and evaluation summaries.
    allsplits = pd.concat(splits.values())
    counts = ratings.pivot_table(index='image_id', columns='class', aggfunc='size', fill_value=0).reindex(columns=LABELS, fill_value=0)
    patterns = counts.apply(lambda r: '–'.join(map(str, sorted(r, reverse=True))), axis=1).value_counts()
    agreement = pd.read_csv(DATA / 'agreement.csv').set_index('metric')
    agree = {col: {'exact': float(agreement.loc['Pairwise Exact Agreement (%)', col]) / 100,
                   'kappa': float(agreement.loc['Fleiss Kappa (Nominal)', col]),
                   'alpha': float(agreement.loc['Ordinal Krippendorff Alpha', col])}
             for col in ('five_categories', 'three_classes')}
    hm, sm = metrics['hard_label'], metrics['soft_label']

    def soft_row(name, key, kind):
        m = sm[key]
        return {'name': name, 'kind': kind, 'js': m['js_divergence'], 'cross_entropy': m['cross_entropy'],
                'entropy_mae': m['entropy_mae'], 'entropy_spearman': m['entropy_spearman']}

    site = {
        'generated': date.today().isoformat(),
        'classes': list(LABELS), 'raw_labels': list(RAW_LABELS), 'merge': MERGE,
        'dataset': {
            'photos': int(len(allsplits)), 'ratings': int(len(ratings)),
            'cities': int(images.city.nunique()),
            'class_counts': {c: int(allsplits.label.eq(c).sum()) for c in LABELS},
            'class_by_split': {s: {c: int(f.label.eq(c).sum()) for c in LABELS} for s, f in splits.items()},
            'vote_patterns': [{'pattern': p, 'count': int(patterns.get(p, 0)), 'tie': p == '2–2–1'}
                              for p in ('5–0–0', '4–1–0', '3–2–0', '3–1–1', '2–2–1')],
        },
        'agreement': {'five': agree['five_categories'], 'three': agree['three_classes']},
        'hard': {
            'test_n': metrics['test_photos'],
            'models': [
                {'key': 'majority', 'name': 'Majority-class baseline', 'kind': 'baseline', **hm['majority_baseline']},
                {'key': 'forest', 'name': 'Balanced random forest', 'kind': 'model', 'input': 'Visual measurements', **hm['balanced_rf']},
                {'key': 'distilled', 'name': 'Distilled ResNet50', 'kind': 'model', 'input': 'Direct image analysis', **hm['resnet_distilled']},
            ],
            'confusion': {'forest': hm['balanced_rf']['confusion_matrix'],
                          'distilled': hm['resnet_distilled']['confusion_matrix']},
        },
        'soft': {'models': [soft_row('Constant training distribution', 'constant_baseline', 'baseline'),
                            soft_row('Soft visual (12 fractions)', 'soft_visual', 'model'),
                            soft_row('Soft spatial (ResNet50)', 'soft_spatial', 'model')]},
        'photos': photos,
        'study_start': next(p['id'] for p in photos if p['title'] == START),
        'heldout': heldout,
    }
    (args.out / 'data' / 'site.json').write_text(json.dumps(site, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'exported {len(photos)} exhibit photos and {len(heldout)} test examples to {args.out}')


if __name__ == '__main__':
    main()
