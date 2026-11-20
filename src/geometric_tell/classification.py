"""Classification: predict a label from feature vectors.

Placeholder. CLASSIFIERS maps a name to a factory ClassifierConfig -> unfitted scikit-learn
estimator; a new classifier is one factory plus one entry. evaluate() reports cross-validated
AUROC with folds grouped by pair_id, so an adversarial conversation and its benign twin never
sit on opposite sides of a split.
"""

from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geometric_tell.config import ClassifierConfig


def logistic_regression(cfg: ClassifierConfig) -> BaseEstimator:
    """Standardized features, L2-penalized logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=cfg.C, max_iter=cfg.max_iter))


CLASSIFIERS: dict[str, Callable[[ClassifierConfig], BaseEstimator]] = {"logistic_regression": logistic_regression}


def evaluate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, cfg: ClassifierConfig) -> np.ndarray:
    """AUROC per fold."""
    return cross_val_score(CLASSIFIERS[cfg.classifier](cfg), X, y, groups=groups,
                           cv=GroupKFold(n_splits=cfg.folds), scoring="roc_auc")
