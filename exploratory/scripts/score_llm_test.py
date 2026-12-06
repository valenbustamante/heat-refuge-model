# Archived experiment from the original project (see exploratory/README.md).
# It reads the original project layout, not this repository's data/ folder.
"""Compare LLM_test.csv with human hard labels and vote distributions."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'modeling' / 'outputs' / 'llm_test'
OUT.mkdir(parents=True, exist_ok=True)

THREE = ['Poor/Limited', 'Moderate', 'Good/Excellent']
FIVE = ['Poor', 'Limited', 'Moderate', 'Good', 'Excellent']
LLM_PROBS = [f'ChatGPT_{label.lower()}' for label in FIVE]

llm = pd.read_csv(ROOT / 'data' / 'LLM_test.csv').rename(columns={
    'image id': 'image_id', 'hard label_poor_moderate_good': 'llm_hard_label'
})
three = pd.read_csv(
    ROOT / 'data' / 'analysis_outputs' / 'three_categories' / 'image_targets.csv'
)
five = pd.read_csv(ROOT / 'data' / 'analysis_outputs' / 'image_targets.csv')

three_columns = ['prob_poor_limited', 'prob_moderate', 'prob_good_excellent']
five_columns = [f'prob_{label.lower()}' for label in FIVE]
three = three[['image_id', 'hard_label', 'scoreLabel'] + three_columns].rename(
    columns=dict(zip(three_columns, [f'human3_{i}' for i in range(3)]))
)
five = five[['image_id'] + five_columns].rename(
    columns=dict(zip(five_columns, [f'human5_{i}' for i in range(5)]))
)

if llm.image_id.duplicated().any():
    raise ValueError('LLM_test.csv has duplicate image IDs')
data = llm.merge(three, on='image_id', validate='one_to_one').merge(
    five, on='image_id', validate='one_to_one'
)
if len(data) != len(llm):
    raise ValueError('Some LLM images lack five-vote human annotations')

predicted_five = data[LLM_PROBS].to_numpy(dtype=float)
if (not np.isfinite(predicted_five).all() or (predicted_five < 0).any()
        or not np.allclose(predicted_five.sum(axis=1), 1, atol=1e-6)):
    raise ValueError('LLM probabilities must be nonnegative, finite, and sum to one')

data['human_label'] = data.hard_label.fillna(data.scoreLabel)
data['llm_label'] = data.llm_hard_label.str.strip().str.lower().map(
    {'poor': THREE[0], 'moderate': THREE[1], 'good': THREE[2]}
)
if data.llm_label.isna().any():
    raise ValueError('Unexpected three-class LLM hard label')

predicted_three = np.column_stack([
    predicted_five[:, 0] + predicted_five[:, 1],
    predicted_five[:, 2],
    predicted_five[:, 3] + predicted_five[:, 4],
])
for i in range(3):
    data[f'llm3_{i}'] = predicted_three[:, i]

splits = {}
for mode in ('3_class_hybrid', '5_class_hybrid'):
    folder = ROOT / 'modeling' / 'splits' / mode
    splits[mode] = {
        name: set(pd.read_csv(folder / f'{name}.csv').image_id)
        for name in ('train', 'validation', 'test')
    }

coverage = pd.DataFrame([
    {'mode': mode, **{name: int(data.image_id.isin(ids).sum())
                    for name, ids in subsets.items()}}
    for mode, subsets in splits.items()
])
coverage.to_csv(OUT / 'split_coverage.csv', index=False)
three_solution = pd.read_csv(ROOT / 'modeling' / 'private' / '3_class_hybrid' / 'solution.csv')
held_out = data.loc[data.image_id.isin(splits['3_class_hybrid']['test'])]
verified = held_out[['image_id', 'human_label']].merge(
    three_solution[['image_id', 'label']], on='image_id', validate='one_to_one'
)
if not verified.human_label.eq(verified.label).all():
    raise ValueError('Analysis targets and the current three-class test solution disagree')


def hard_metrics(frame):
    truth = frame.human_label
    guesses = frame.llm_label
    ordinal = {label: i for i, label in enumerate(THREE, start=1)}
    return {
        'accuracy': accuracy_score(truth, guesses),
        'macro_f1': f1_score(truth, guesses, labels=THREE, average='macro', zero_division=0),
        'ordinal_mae': mean_absolute_error(truth.map(ordinal), guesses.map(ordinal)),
    }


def soft_metrics(frame, predicted_columns, human_columns):
    predicted = frame[predicted_columns].to_numpy(dtype=float)
    human = frame[human_columns].to_numpy(dtype=float)
    n_classes = len(predicted_columns)

    def entropy(values):
        return -(values * np.log(np.clip(values, 1e-12, 1))).sum(axis=1) / np.log(n_classes)

    human_entropy, predicted_entropy = entropy(human), entropy(predicted)
    correlation = (spearmanr(human_entropy, predicted_entropy).statistic
                   if np.std(human_entropy) > 1e-12 and np.std(predicted_entropy) > 1e-12
                   else np.nan)
    return {
        'js_divergence': np.mean(jensenshannon(human, predicted, base=2, axis=1) ** 2),
        'cross_entropy': -(human * np.log(np.clip(predicted, 1e-12, 1))).sum(axis=1).mean(),
        'disagreement_mae': mean_absolute_error(human_entropy, predicted_entropy),
        'disagreement_spearman': correlation,
    }


results = []
cohorts = [
    ('all_50_mixed_splits', data, ('hard_3', 'soft_3', 'soft_5')),
    ('held_out_3_class', data.loc[data.image_id.isin(splits['3_class_hybrid']['test'])],
     ('hard_3', 'soft_3')),
    ('held_out_5_class', data.loc[data.image_id.isin(splits['5_class_hybrid']['test'])],
     ('soft_5',)),
]
for cohort_name, frame, tasks in cohorts:
    for task in tasks:
        metrics = (hard_metrics(frame) if task == 'hard_3' else
                   soft_metrics(frame, [f'llm3_{i}' for i in range(3)],
                                [f'human3_{i}' for i in range(3)]) if task == 'soft_3' else
                   soft_metrics(frame, LLM_PROBS, [f'human5_{i}' for i in range(5)]))
        results.append({'cohort': cohort_name, 'task': task, 'images': len(frame), **metrics})

metrics = pd.DataFrame(results)
metrics.to_csv(OUT / 'metrics.csv', index=False)
print('LLM image coverage by existing modeling split:')
print(coverage.to_string(index=False))
print('\nHard labels: three-class hybrid target. Soft labels: human vote distributions.')
print(metrics.to_string(index=False, float_format=lambda value: f'{value:.4f}'))
