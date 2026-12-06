"""Model building blocks shared by training and prediction."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize


def balanced_forest(n_jobs=1):
    """Mohammad Hassan's Phase 2b approach: median imputation + class-balanced random forest."""
    return make_pipeline(
        SimpleImputer(strategy='median', keep_empty_features=True),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features=0.7,
                               class_weight='balanced', random_state=42, n_jobs=n_jobs),
    )


def stack_views(blocks, views):
    """L2-normalise each ResNet block, then concatenate with equal total weight per block."""
    return np.hstack([normalize(blocks[name].astype(float)) for name in views]) / np.sqrt(len(views))


def kernel(x, ref, kind):
    """Similarity between rows of x and the reference (training) rows."""
    sim = (x @ ref.T).clip(-1, 1)
    return sim if kind == 'cosine' else np.exp(-3 * (1 - sim))


def fit_head(k, y, aux, alpha, aux_mix, balance):
    """Class-weighted kernel ridge regression onto a mixed target.

    The target blends the one-hot hard label with an auxiliary distribution
    (vote shares and/or teacher scores). Rare classes are up-weighted by
    prior ** -balance. Returns the dual coefficients and the intercept.
    """
    prior = np.bincount(y, minlength=3) / len(y)
    target = (1 - aux_mix) * np.eye(3)[y] + aux_mix * aux
    weight = prior[y] ** (-balance)
    weight /= weight.mean()
    intercept = np.average(target, weights=weight, axis=0)
    system = k.copy()
    system.flat[::len(y) + 1] += alpha / weight
    coef = cho_solve(cho_factor(system), target - intercept)
    return coef, intercept


def head_scores(k, coef, intercept):
    """Raw class scores of a fitted kernel head (not probabilities; the highest wins)."""
    return k @ coef + intercept


def folds(y, seed):
    return list(StratifiedKFold(n_splits=4, shuffle=True, random_state=seed).split(y, y))


def normalise_distribution(pred):
    """Clip to positive values and rescale each row to sum to 1."""
    pred = np.clip(np.asarray(pred, dtype=float), 1e-8, None)
    return pred / pred.sum(axis=1, keepdims=True)
