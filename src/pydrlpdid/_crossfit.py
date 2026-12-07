"""Small, dependency-light cross-fitting helpers for DR-LP-DiD.

The statistical sampling member is a physical panel unit or a declared
coarser inference cluster.  Local event rows are never split independently:
all rows belonging to one member receive the same fold in every horizon.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from numbers import Integral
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


def validate_member_folds(members: pd.Series, folds: pd.Series, n_folds: int):
    """Validate an externally declared cluster-preserving outer partition."""
    if members.isna().any():
        raise ValueError("Cross-fitting member labels cannot be missing.")
    if not folds.map(lambda value: isinstance(value, Integral) and not isinstance(value, bool)).all():
        raise ValueError("cross_fit_fold must contain integer fold labels without missing values.")
    if set(folds) != set(range(n_folds)):
        raise ValueError("cross_fit_fold must use every label from 0 to cross_fit_folds - 1.")
    groups = folds.groupby(members, sort=False, observed=True)
    if not groups.nunique().eq(1).all():
        raise ValueError("cross_fit_fold must be constant within each inference cluster.")
    mapping = groups.first().astype(int)
    return mapping, tuple((member, int(fold)) for member, fold in mapping.items())


def nuisance_candidates(candidates: Any, *, role: str) -> Optional[dict[str, Any]]:
    """Validate and detach named templates for a single nuisance function."""
    if candidates is None:
        return None
    if not isinstance(candidates, Mapping) or not candidates:
        raise ValueError(f"{role} candidates must be a nonempty mapping.")
    prediction_method = "predict_proba" if role == "propensity" else "predict"
    for name, template in candidates.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{role} candidate names must be nonempty strings.")
        if not callable(getattr(template, "fit", None)) or not callable(
            getattr(template, prediction_method, None)
        ):
            raise TypeError(
                f"{role} candidate {name!r} must implement fit() and {prediction_method}()."
            )
    return dict(candidates)


def assign_inner_member_folds(
    members: pd.Series,
    treated: pd.Series,
    n_folds: int,
    seed: Optional[int],
) -> tuple[pd.Series, tuple[tuple[Any, int], ...]]:
    """Split members, balancing the presence of events across inner folds."""
    if isinstance(n_folds, bool) or not isinstance(n_folds, Integral) or n_folds < 2:
        raise ValueError("inner_cv_folds must be an integer of at least 2.")
    if members.isna().any():
        raise NuisanceConvergenceError("Inner CV has missing cluster labels.")
    groups = treated.groupby(members, sort=False, observed=True).max()
    if len(groups) < n_folds:
        raise NuisanceConvergenceError(
            f"Inner CV requires {n_folds} training clusters, with {len(groups)} available."
        )
    rng = np.random.default_rng(seed)
    events = groups.to_numpy(dtype=bool)
    order = np.concatenate((
        rng.permutation(np.flatnonzero(events)),
        rng.permutation(np.flatnonzero(~events)),
    ))
    folds = np.empty(len(groups), dtype=int)
    folds[order] = np.arange(len(groups)) % n_folds
    mapping = pd.Series(folds, index=groups.index, dtype=int)
    return mapping, tuple((member, int(fold)) for member, fold in mapping.items())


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
