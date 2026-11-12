"""Optional reference nuisance learners for :class:`DRLPDID` cross-fitting.

This module requires the optional ``crossfit`` dependencies.  It is not
imported by :mod:`pydrlpdid` at package import time, so the core package keeps
working without scikit-learn.
"""

from __future__ import annotations

import numpy as np
import patsy

try:
    from sklearn.base import BaseEstimator, RegressorMixin
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:  # pragma: no cover - optional dependency boundary
    raise ImportError(
        "pydrlpdid.learners requires the optional crossfit dependencies. "
        "Install them with `python -m pip install -e '.[crossfit]'` or "
        "`python -m pip install scikit-learn`."
    ) from exc


def make_ridge_logit(*, seed: int, C: float = 1.0):
    """Return an unweighted L2-logit propensity learner.

    Class weighting is deliberately absent because it changes the probability
    target whose odds enter the doubly robust score.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            penalty="l2",
            C=float(C),
            solver="lbfgs",
            max_iter=5000,
            random_state=int(seed),
        ),
    )


class NaturalSplineRidge(BaseEstimator, RegressorMixin):
    """Ridge outcome learner with natural splines on continuous columns.

    Constant and binary columns, including the package's intercept and
    calendar indicators, remain linear.  Each other design column receives a
    separate natural cubic regression-spline basis.  The object follows the
    scikit-learn estimator protocol and all preprocessing is therefore fitted
    inside each outer cross-fit training complement.

    Parameters
    ----------
    spline_df : int, default 4
        Degrees of freedom for each natural cubic spline. Must be at least 3.
    alpha : float, default 10
        Nonnegative ridge penalty applied after basis expansion and scaling.
    """

    def __init__(self, spline_df: int = 4, alpha: float = 10.0):
        self.spline_df = spline_df
        self.alpha = alpha

    @staticmethod
    def _is_binary_or_constant(column: np.ndarray) -> bool:
        values = np.unique(np.asarray(column, dtype=float))
        if len(values) <= 1:
            return True
        return bool(np.all(np.isclose(values[:, None], [0.0, 1.0]).any(axis=1)))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("NaturalSplineRidge requires a two-dimensional X.")
        if int(self.spline_df) < 3:
            raise ValueError("spline_df must be at least 3.")
        if not np.isfinite(float(self.alpha)) or float(self.alpha) < 0.0:
            raise ValueError("alpha must be finite and nonnegative.")

        self.linear_columns_ = tuple(
            j for j in range(X.shape[1]) if self._is_binary_or_constant(X[:, j])
        )
        self.spline_columns_ = tuple(
            j for j in range(X.shape[1]) if j not in self.linear_columns_
        )
        self.spline_design_info_ = {}
        transformed = []
        if self.linear_columns_:
            transformed.append(X[:, self.linear_columns_])
        for j in self.spline_columns_:
            basis = patsy.dmatrix(
                f"cr(x, df={int(self.spline_df)}) - 1",
                {"x": X[:, j]},
                return_type="dataframe",
            )
            self.spline_design_info_[j] = basis.design_info
            transformed.append(np.asarray(basis, dtype=float))
        if not transformed:
            raise ValueError("The nuisance design contains no usable columns.")
        expanded = np.column_stack(transformed)
        self.model_ = make_pipeline(
            StandardScaler(),
            Ridge(alpha=float(self.alpha), fit_intercept=True),
        )
        self.model_.fit(expanded, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("The held-out nuisance design has changed width.")
        transformed = []
        if self.linear_columns_:
            transformed.append(X[:, self.linear_columns_])
        for j in self.spline_columns_:
            basis = patsy.build_design_matrices(
                [self.spline_design_info_[j]],
                {"x": X[:, j]},
                return_type="dataframe",
            )[0]
            transformed.append(np.asarray(basis, dtype=float))
        return self.model_.predict(np.column_stack(transformed))


__all__ = ["NaturalSplineRidge", "make_ridge_logit"]
