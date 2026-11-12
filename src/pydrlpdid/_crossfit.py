"""Small, dependency-light cross-fitting helpers for DR-LP-DiD.

The statistical sampling member is a physical panel unit or a declared
coarser inference cluster.  Local event rows are never split independently:
all rows belonging to one member receive the same fold in every horizon.
"""

from __future__ import annotations

import copy
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from ._errors import NuisanceConvergenceError


def learner_parameters(template: Any) -> Optional[dict]:
    """Return a detached shallow hyperparameter snapshot when available."""
    getter = getattr(template, "get_params", None)
    if not callable(getter):
        return None
    try:
        return copy.deepcopy(dict(getter(deep=False)))
    except Exception:  # pragma: no cover - foreign learner metadata boundary
        return None


def assign_member_folds(
    member_labels: Iterable[Any],
    n_folds: int,
    seed: Optional[int],
) -> tuple[pd.Series, tuple[tuple[Any, int], ...]]:
    """Return one deterministic, balanced fold per distinct member label."""
    labels = pd.Index(pd.unique(pd.Series(list(member_labels), dtype=object)))
    if labels.isna().any():
        raise ValueError("Cross-fitting member labels cannot be missing.")
    if isinstance(n_folds, bool) or int(n_folds) != n_folds or int(n_folds) < 2:
        raise ValueError("cross_fit_folds must be an integer of at least 2.")
    k = int(n_folds)
    if len(labels) < k:
        raise ValueError(
            "cross_fit_folds cannot exceed the number of independent "
            f"fold members ({len(labels)})."
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    folds = np.empty(len(labels), dtype=int)
    folds[order] = np.arange(len(labels), dtype=int) % k
    mapping = pd.Series(folds, index=labels, dtype=int)
    frozen = tuple((label, int(fold)) for label, fold in mapping.items())
    return mapping, frozen


def fresh_learner(template: Any, *, role: str, fold: int) -> Any:
    """Deep-copy a never-fitted learner template for one nuisance fold.

    Failing closed is intentional: reusing an object whose internal state
    cannot be isolated would make leakage across folds possible.
    """
    try:
        learner = copy.deepcopy(template)
    except Exception as exc:  # pragma: no cover - learner-specific boundary
        raise NuisanceConvergenceError(
            f"Could not deep-copy the {role} learner for fold {fold}; "
            "cross-fitting requires an independently reset learner in every "
            f"fold ({type(exc).__name__})."
        ) from exc
    if not callable(getattr(learner, "fit", None)):
        raise TypeError(f"The {role} learner must implement fit().")
    return learner


def classifier_probability(learner: Any, X: np.ndarray, *, fold: int) -> np.ndarray:
    """Extract Pr(D=1|X) from a scikit-learn-compatible classifier."""
    if not callable(getattr(learner, "predict_proba", None)):
        raise TypeError(
            "The propensity learner must implement predict_proba(); a hard "
            "classification from predict() is not a propensity estimate."
        )
    probabilities = np.asarray(learner.predict_proba(X), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(X):
        raise NuisanceConvergenceError(
            f"The propensity learner returned an invalid probability matrix "
            f"in fold {fold}."
        )
    classes = np.asarray(getattr(learner, "classes_", []))
    positive = np.flatnonzero(classes == 1)
    if positive.size != 1 or probabilities.shape[1] != classes.size:
        raise NuisanceConvergenceError(
            f"The propensity learner must expose exactly one class labelled 1 "
            f"in fold {fold}."
        )
    prediction = probabilities[:, int(positive[0])]
    if not np.all(np.isfinite(prediction)) or np.any(
        (prediction < 0.0) | (prediction > 1.0)
    ):
        raise NuisanceConvergenceError(
            f"The propensity learner returned non-finite or non-probability "
            f"predictions in fold {fold}."
        )
    return prediction


def regression_prediction(learner: Any, X: np.ndarray, *, fold: int) -> np.ndarray:
    """Extract a one-dimensional prediction from a regression learner."""
    if not callable(getattr(learner, "predict", None)):
        raise TypeError("The outcome learner must implement predict().")
    prediction = np.asarray(learner.predict(X), dtype=float).reshape(-1)
    if prediction.shape[0] != len(X) or not np.all(np.isfinite(prediction)):
        raise NuisanceConvergenceError(
            f"The outcome learner returned invalid predictions in fold {fold}."
        )
    return prediction
