"""Evaluation metrics for the hard-label and soft-label tasks."""
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error


def hard_metrics(y, pred):
    """Macro-F1 (competition metric), accuracy and ordinal MAE for class codes 0–2."""
    return {
        'macro_f1': float(f1_score(y, pred, labels=[0, 1, 2], average='macro', zero_division=0)),
        'accuracy': float(accuracy_score(y, pred)),
        'ordinal_mae': float(mean_absolute_error(y, pred)),
    }


def macro_f1(y, pred):
    return hard_metrics(y, pred)['macro_f1']


def normalised_entropy(dist):
    dist = np.asarray(dist, dtype=float)
    terms = np.where(dist > 0, dist * np.log(np.clip(dist, 1e-12, 1)), 0)
    return -terms.sum(1) / np.log(dist.shape[1])


def distribution_metrics(true, pred):
    """Compare predicted vote shares with observed ones.

    js_divergence     Jensen–Shannon divergence, base 2 (0 = identical, 1 = disjoint); lower is better
    cross_entropy     lower is better
    entropy_mae       error in predicted disagreement (normalised entropy); lower is better
    entropy_spearman  does the model rank contested photos above clear-cut ones? higher is better
    mse               lower is better
    """
    true_h, pred_h = normalised_entropy(true), normalised_entropy(pred)
    rho = (spearmanr(true_h, pred_h).statistic
           if np.std(pred_h) > 1e-12 and np.std(true_h) > 1e-12 else np.nan)
    return {
        'js_divergence': float(np.mean(jensenshannon(true, pred, base=2, axis=1) ** 2)),
        'cross_entropy': float(-(true * np.log(np.clip(pred, 1e-12, 1))).sum(1).mean()),
        'entropy_mae': float(mean_absolute_error(true_h, pred_h)),
        'entropy_spearman': None if np.isnan(rho) else float(rho),
        'mse': float(np.mean((true - pred) ** 2)),
    }
