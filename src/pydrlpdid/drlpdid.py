"""Formal semiparametric DR-LP-DiD estimator.

Each reported horizon is estimated on the clean local event stack defined in
the paper. In addition to the five established estimator identities, the
package exposes regularized approximate-balancing and cluster-cross-fitted
orthogonal-score estimators with explicit theoretical scope conditions.

The public API exposes only the two causal designs established in the paper:
absorbing staggered adoption and sustained switch-ins. Inference clusters at
the panel-unit level. ``inference='multiplier'`` adds simultaneous sup-t bands
without replacing the analytic cluster-robust pointwise intervals.

References
----------
Sant'Anna, P. H. C., & Zhao, J. (2020).
    Doubly robust difference-in-differences estimators.
    *Journal of Econometrics*, 219(1), 101–122.

Graham, B. S., Pinto, C. C., & Egel, D. (2012).
    Inverse probability tilting for moment condition models with missing data.
    *Review of Economic Studies*, 79(3), 1053–1079.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import optimize
from scipy.special import expit, logsumexp, softmax

from ._errors import (
    NuisanceConvergenceError, JacobianError, InferenceError, SupportError,
)

from ._inference import (
    run_cluster_bootstrap,
    run_multiplier_bootstrap,
    se_from_influence,
    stacked_influence,
)
from ._panel_utils import (
    analytic_cluster_inference,
    build_local_sample,
    check_columns,
    infer_windows,
    prepare_panel,
    precompute_ccs,
)
from ._results import (
    DRLPDIDResults,
    build_event_inference_surfaces,
    build_small_sample_details,
)
from ._aggregation import horizon_aggregate, normalize_aggregations
from ._crossfit import (
    assign_inner_member_folds,
    assign_member_folds,
    classifier_probability,
    fresh_learner,
    learner_parameters,
    nuisance_candidates,
    regression_prediction,
    validate_member_folds,
)


# ---------------------------------------------------------------------------
# Data container for fitted propensity-score models
# ---------------------------------------------------------------------------

@dataclass
class LocalPSResult:
    """Container for a locally fitted propensity-score model.

    Attributes
    ----------
    params : np.ndarray
        Estimated parameter vector (gamma_hat).
    exog : np.ndarray
        Design matrix used in estimation.
    design_info : object
        Patsy ``DesignInfo`` object for out-of-sample prediction.
    formula : str
        Patsy formula string.
    method : str
        ``'logit'`` or ``'ipt'``.
    success : bool
        Whether the optimizer converged.
    optimizer_result : object, optional
        Raw result from ``scipy.optimize.minimize``.
    balance_error : float
        Maximum absolute sample IPT balancing-moment residual.
    """

    params: np.ndarray
    exog: np.ndarray
    design_info: object
    formula: str
    method: str
    success: bool
    optimizer_result: object = None
    balance_error: float = np.nan
    penalized_score_error: float = np.nan
    balance_penalty: float = 0.0
    penalty_diagonal: Optional[np.ndarray] = None
    raw_balance_moments: Optional[np.ndarray] = None
    unpenalized_balance_error: float = np.nan
    penalized_balance_error: float = np.nan
    column_names: Tuple[str, ...] = ()
    dropped_columns: Tuple[str, ...] = ()


@dataclass
class LocalORResult:
    """Container for a full-rank local outcome-regression fit."""

    params: np.ndarray
    exog: np.ndarray
    design_info: object
    formula: str
    column_names: Tuple[str, ...]
    dropped_columns: Tuple[str, ...]
    moment_exog: Optional[np.ndarray] = None
    moment_params: Optional[np.ndarray] = None
    weighted_design_condition: float = np.nan
    weighted_design_min_relative_scale: float = np.nan


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _control_columns(
    covariates: Optional[List[str]],
    include_ldy: bool,
    n_change_lags: int,
    n_level_lags: int = 0,
) -> List[str]:
    """Collect the list of right-hand-side control column names."""
    cols: List[str] = []
    if n_level_lags > 0:
        cols.extend([f"ly{k}" for k in range(1, int(n_level_lags) + 1)])
    if include_ldy and n_change_lags > 0:
        cols.extend([f"ldy{k}" for k in range(1, int(n_change_lags) + 1)])
    if covariates:
        cols.extend(list(covariates))
    return cols


def _build_formula(
    lhs: str,
    time: str,
    controls: List[str],
    add_time_fe: bool = True,
    time_varying_slopes: bool = False,
) -> str:
    """Construct a patsy formula for nuisance model estimation.

    When ``time_varying_slopes=True`` and time fixed effects are included,
    user-supplied controls enter interacted with calendar time. This yields a
    saturated local propensity-score specification of the form
    ``C(time) + C(time):X`` and imposes IPT balance within calendar-time cells
    of the horizon-specific LP-DiD stack.
    """
    controls = list(controls or [])
    rhs: List[str] = []

    if add_time_fe:
        rhs.append(f"C({time})")

    if controls:
        if add_time_fe and time_varying_slopes:
            rhs.extend([f"C({time}):{c}" for c in controls])
        else:
            rhs.extend(controls)

    if not rhs:
        return f"{lhs} ~ 1"
    return lhs + " ~ " + " + ".join(rhs)


def _restrict_to_treated_time_cells(
    local_sample: pd.DataFrame,
    time: str,
) -> pd.DataFrame:
    """Keep only time cells with both treated entrants and clean controls.

    A control-only time cell has no treated-entry contribution. It does not
    have a finite separate propensity intercept or a local treated share.
    This restriction is applied to propensity models with time dummies or
    comparisons normalized within calendar cells.
    """
    if local_sample.empty:
        return local_sample.copy()

    cell_stats = local_sample.groupby(time)["D_local"].agg(["sum", "count"])
    valid_times = cell_stats.index[
        (cell_stats["sum"] > 0) & (cell_stats["sum"] < cell_stats["count"])
    ]

    out = local_sample.loc[local_sample[time].isin(valid_times)].copy()
    if out.empty:
        raise ValueError(
            "No calendar-time cell contains both treated entrants and clean "
            "controls for propensity-score estimation."
        )
    return out.reset_index(drop=True)


def _drop_all_treated_time_cells(
    local_sample: pd.DataFrame,
    time: str,
) -> pd.DataFrame:
    """Drop calendar-time cells that contain no clean control.

    A treated-only cell has an unidentified time fixed effect in the
    outcome regression (so ``predict`` fails) and produces perfect
    separation in any time-fixed-effect propensity score. Treated units in
    such cells cannot be imputed or reweighted and are excluded. Control-only
    cells are kept: they inform the shared covariate coefficients and
    contribute (near-)zero propensity weight. This is the unconditional
    counterpart of the RA-LP-DiD restriction in the lpdid module and is
    required because build_local_sample now keeps control-less cells to match
    reghdfe on covariate specifications.
    """
    if local_sample.empty:
        return local_sample.copy()
    n_ctrl = local_sample.loc[local_sample["D_local"] == 0].groupby(time).size()
    keep = n_ctrl.loc[n_ctrl > 0].index
    out = local_sample.loc[local_sample[time].isin(keep)].copy()
    return out.reset_index(drop=True)


def _partition_support_samples(
    local_sample: pd.DataFrame,
    time: str,
    *,
    unsupported_event_policy: str,
    or_training_support: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Separate the causal target stack from auxiliary OR training rows.

    The target stack contains only reference dates with at least one eligible
    event and one clean control.  Treated-only dates are therefore outside the
    nonparametrically supported ATT.  Under the Dube-style outcome-regression
    convention, clean controls from dates without an event may additionally
    train the common-slope outcome model, but they never enter the propensity
    score or the ATT score.
    """
    if local_sample.empty:
        return local_sample.copy(), local_sample.copy(), {
            "n_requested_event_rows": 0,
            "n_supported_event_rows": 0,
            "n_unsupported_event_rows": 0,
            "n_control_only_dates": 0,
            "n_auxiliary_or_control_rows": 0,
            "n_target_rows": 0,
            "n_or_training_rows": 0,
        }

    cell = local_sample.groupby(time)["D_local"].agg(["sum", "count"])
    n_controls = cell["count"] - cell["sum"]
    mixed_times = cell.index[(cell["sum"] > 0) & (n_controls > 0)]
    treated_only_times = cell.index[(cell["sum"] > 0) & (n_controls == 0)]
    control_only_times = cell.index[(cell["sum"] == 0) & (n_controls > 0)]

    unsupported_mask = (
        local_sample[time].isin(treated_only_times)
        & local_sample["D_local"].eq(1)
    )
    n_unsupported = int(unsupported_mask.sum())
    if n_unsupported and unsupported_event_policy == "error":
        raise SupportError(
            "The requested horizon contains "
            f"{n_unsupported} treated event(s) on "
            f"{len(treated_only_times)} reference date(s) without a clean "
            "control. Use unsupported_event_policy='drop' to estimate the "
            "supported-event ATT explicitly."
        )

    target = local_sample.loc[local_sample[time].isin(mixed_times)].copy()
    target["_target_support"] = True

    if or_training_support == "all_clean_controls":
        or_training = local_sample.loc[
            local_sample[time].isin(mixed_times)
            | (
                local_sample[time].isin(control_only_times)
                & local_sample["D_local"].eq(0)
            )
        ].copy()
        or_training["_target_support"] = or_training[time].isin(mixed_times)
    else:
        or_training = target.copy()

    diagnostics = {
        "n_requested_event_rows": int(local_sample["D_local"].eq(1).sum()),
        "n_supported_event_rows": int(target["D_local"].eq(1).sum()),
        "n_unsupported_event_rows": n_unsupported,
        "n_unsupported_event_dates": int(len(treated_only_times)),
        "n_control_only_dates": int(len(control_only_times)),
        "n_auxiliary_or_control_rows": int(
            (
                or_training["D_local"].eq(0)
                & ~or_training["_target_support"]
            ).sum()
        ),
        "n_target_rows": int(len(target)),
        "n_or_training_rows": int(len(or_training)),
    }
    return target, or_training, diagnostics



def _odds_from_prob(
    p: np.ndarray,
    clip: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Convert probabilities to odds ratios, with optional clipping."""
    p = np.asarray(p, dtype=float)
    if clip is not None:
        p = np.clip(p, clip[0], clip[1])
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return p / (1.0 - p)


def _clip_linear_index(xg: np.ndarray, lower: float = -700.0, upper: float = 700.0) -> np.ndarray:
    """Compatibility helper for logistic evaluation only.

    v0.6.0 no longer clips IPT estimating equations at +/-50. Logistic
    probabilities may be evaluated at machine-safe bounds without changing
    the score in the empirically relevant range.
    """
    return np.clip(np.asarray(xg, dtype=float), lower, upper)


def _safe_exp(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if np.any(x > 700):
        raise IPTConvergenceError("IPT linear index exceeds the floating-point exponential range.")
    return np.exp(x)


def _overlap_diagnostics(
    d: np.ndarray, e_hat: np.ndarray, odds: np.ndarray
) -> dict:
    """Observable local-overlap diagnostics for propensity-based fits."""
    d = np.asarray(d, dtype=float)
    e_hat = np.asarray(e_hat, dtype=float)
    odds = np.asarray(odds, dtype=float)
    control_odds = odds[d == 0]
    weight_sum = float(np.sum(control_odds))
    weight_sq_sum = float(np.sum(control_odds ** 2))
    ess = (
        weight_sum ** 2 / weight_sq_sum
        if weight_sq_sum > 0 and np.isfinite(weight_sq_sum)
        else np.nan
    )
    return {
        "propensity_min": float(np.min(e_hat)),
        "propensity_max": float(np.max(e_hat)),
        "control_odds_max": float(np.max(control_odds)),
        "control_odds_p99": float(np.quantile(control_odds, 0.99)),
        "control_weight_ess": float(ess),
    }


def _tilting_diagnostics(
    fit: LocalPSResult, d: np.ndarray, odds: np.ndarray
) -> dict:
    """Report balance and regularization diagnostics for a tilting fit."""
    X = np.asarray(fit.exog, dtype=float)
    d = np.asarray(d, dtype=float)
    odds = np.asarray(odds, dtype=float)
    treated_mean = np.mean(X[d == 1], axis=0)
    control_mean = np.average(X[d == 0], axis=0, weights=odds[d == 0])
    mean_difference = treated_mean - control_mean
    scale = np.std(X, axis=0, ddof=0)
    standardized = np.divide(
        mean_difference,
        scale,
        out=np.zeros_like(mean_difference),
        where=scale > np.finfo(float).eps,
    )
    penalty_diagonal = np.asarray(
        fit.penalty_diagonal
        if fit.penalty_diagonal is not None
        else np.zeros(X.shape[1]),
        dtype=float,
    )
    penalized = penalty_diagonal > 0.0
    unpenalized = ~penalized

    def _max_abs(values, mask):
        return float(np.max(np.abs(values[mask]))) if np.any(mask) else 0.0

    return {
        "ipt_balance_error": float(fit.balance_error),
        "tilting_penalized_score_error": float(fit.penalized_score_error),
        "balance_penalty": float(fit.balance_penalty),
        "balance_max_abs_mean_difference": float(np.max(np.abs(mean_difference))),
        "balance_max_abs_standardized_difference": _max_abs(
            standardized, penalized
        ),
        "balance_l2_standardized_difference": float(
            np.linalg.norm(standardized[penalized]) if np.any(penalized) else 0.0
        ),
        "balance_unpenalized_max_abs_difference": _max_abs(
            mean_difference, unpenalized
        ),
        "balance_penalized_max_abs_difference": _max_abs(
            mean_difference, penalized
        ),
        "balance_penalized_columns": tuple(
            name for name, flag in zip(fit.column_names, penalized) if flag
        ),
        "balance_exact_columns": tuple(
            name for name, flag in zip(fit.column_names, unpenalized) if flag
        ),
    }


def _tilting_support_diagnostics(sample, time, ps_controls, treated, cluster_ids, odds):
    """Describe independent clusters, weight concentration and marginal support."""
    control = ~treated
    control_odds = odds[control]
    cluster_masses = (
        pd.Series(control_odds / control_odds.max(), index=cluster_ids[control])
        .groupby(level=0, sort=False).sum().to_numpy()
    )
    largest = int(np.argmax(cluster_masses))
    residual_relative_mass = float(
        np.delete(cluster_masses, largest).sum() / cluster_masses[largest]
    )
    shares = cluster_masses / cluster_masses.sum()
    treated_count = int(pd.Series(cluster_ids[treated]).nunique())
    numeric_controls = [
        name for name in ps_controls
        if name in sample and pd.api.types.is_numeric_dtype(sample[name])
    ]
    evaluated_cells = 0
    disjoint_cells = 0
    disjoint_columns = 0
    outside_cells = 0
    outside_columns = 0
    for _, cell in sample.groupby(time, sort=False):
        if not numeric_controls or cell["D_local"].nunique() < 2:
            continue
        evaluated_cells += 1
        left = cell.loc[cell["D_local"].eq(1), numeric_controls]
        right = cell.loc[cell["D_local"].eq(0), numeric_controls]
        low, high = right.min(), right.max()
        disjoint = (left.max() < low) | (left.min() > high)
        outside = (left.mean() < low) | (left.mean() > high)
        disjoint_cells += int(disjoint.any())
        outside_cells += int(outside.any())
        disjoint_columns += int(disjoint.sum())
        outside_columns += int(outside.sum())
    return {
        "tilting_treated_cluster_count": treated_count,
        "tilting_control_cluster_count": int(len(cluster_masses)),
        "tilting_control_cluster_ess": float(1.0 / (shares @ shares)),
        "tilting_max_control_cluster_share": float(shares[largest]),
        "tilting_other_control_cluster_mass_relative": residual_relative_mass,
        "tilting_marginal_reference_cells_evaluated": evaluated_cells,
        "tilting_marginal_numeric_covariates_evaluated": len(numeric_controls),
        "tilting_marginal_disjoint_reference_cells": disjoint_cells,
        "tilting_marginal_disjoint_reference_cell_columns": disjoint_columns,
        "tilting_marginal_outside_mean_reference_cells": outside_cells,
        "tilting_marginal_outside_mean_reference_cell_columns": outside_columns,
    }


def _sandwich_diagnostics(influence: dict) -> dict:
    """Return compact, serializable diagnostics for a stacked sandwich."""
    covariance = np.asarray(influence["covariance"], dtype=float)
    return {
        "sandwich_jacobian_rank": int(influence["jacobian_rank"]),
        "sandwich_jacobian_condition": float(influence["jacobian_condition"]),
        "sandwich_variance_uncorrected": float(covariance.reshape(-1)[0]),
        "sandwich_n_scores": int(influence["n_obs"]),
        "sandwich_n_clusters": int(influence["n_clusters"]),
        **{
            f"sandwich_{key}": float(influence[key])
            for key in ("jacobian_raw_condition", "jacobian_min_singular_value")
            if key in influence
        },
    }


def _build_exog_from_fit(fit, data: pd.DataFrame) -> np.ndarray:
    """Re-evaluate a patsy design matrix on new data using a fitted model."""
    if isinstance(fit, LocalORResult):
        if len(fit.exog) == len(data):
            return np.asarray(fit.exog, dtype=float)
        rebuilt = patsy.build_design_matrices(
            [fit.design_info], data, return_type="dataframe"
        )[0]
        return np.asarray(rebuilt.loc[:, list(fit.column_names)], dtype=float)
    if isinstance(fit, LocalPSResult):
        if len(fit.exog) != len(data):
            raise ValueError(
                "A retained-rank nuisance matrix can only be reused on the "
                "local stack on which it was constructed."
            )
        return np.asarray(fit.exog, dtype=float)
    return np.asarray(
        patsy.build_design_matrices(
            [fit.model.data.design_info], data, return_type="dataframe"
        )[0],
        dtype=float,
    )


def _full_rank_columns(
    matrix: np.ndarray,
    column_names,
    *,
    reference_matrix: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Tuple[str, ...], Tuple[str, ...], np.ndarray]:
    """Retain a deterministic, original-order basis for a column space.

    The rank decision is made after column scaling and, when supplied,
    ``reference_matrix`` determines the estimable columns.  The latter is
    used for outcome regressions, whose coefficients must be identified from
    clean controls.  Returning the selected indices lets all nuisance moments
    use exactly the same retained columns.
    """
    matrix = np.asarray(matrix, dtype=float)
    ref = matrix if reference_matrix is None else np.asarray(reference_matrix, dtype=float)
    if matrix.ndim != 2 or ref.ndim != 2 or matrix.shape[1] != ref.shape[1]:
        raise ValueError("Nuisance design matrices must be two-dimensional with matching columns.")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(ref)):
        raise ValueError("Nuisance design matrices contain non-finite values.")

    names = tuple(str(name) for name in column_names)
    if len(names) != matrix.shape[1]:
        raise ValueError("The number of nuisance column names does not match the design matrix.")

    scales = np.linalg.norm(ref, axis=0)
    usable = scales > np.finfo(float).eps
    scaled = np.zeros_like(ref, dtype=float)
    scaled[:, usable] = ref[:, usable] / scales[usable]
    tol = max(ref.shape) * np.finfo(float).eps * 100.0
    keep: list[int] = []
    current_rank = 0
    for j in range(ref.shape[1]):
        if not usable[j]:
            continue
        candidate = scaled[:, keep + [j]]
        new_rank = int(np.linalg.matrix_rank(candidate, tol=tol))
        if new_rank > current_rank:
            keep.append(j)
            current_rank = new_rank
    if not keep:
        raise ValueError("The local nuisance design has no estimable column.")
    dropped = tuple(names[j] for j in range(len(names)) if j not in keep)
    retained = tuple(names[j] for j in keep)
    indices = np.asarray(keep, dtype=int)
    return matrix[:, indices], retained, dropped, indices


def _outcome_design(
    local_sample: pd.DataFrame,
    time: str,
    controls: List[str],
    *,
    weights: Optional[np.ndarray] = None,
    add_time_fe: bool = True,
    time_varying_slopes: bool = False,
    require_prediction_support: bool = False,
) -> tuple[LocalORResult, np.ndarray]:
    """Fit a full-rank control outcome regression on one local stack.

    With ``time_varying_slopes=True`` the covariates are interacted with calendar
    time (saturated ``C(time):X``), so the outcome-trend slope may differ by period.
    """
    formula = _build_formula(
        "outcome_local", time, controls, add_time_fe=add_time_fe,
        time_varying_slopes=time_varying_slopes,
    )
    y_mat, X_df = patsy.dmatrices(formula, local_sample, return_type="dataframe")
    y = np.asarray(y_mat, dtype=float).reshape(-1)
    X_full = np.asarray(X_df, dtype=float)
    control = local_sample["D_local"].to_numpy(dtype=float) == 0
    if not np.any(control):
        raise ValueError("No clean controls available for outcome regression.")
    X, retained, dropped, _ = _full_rank_columns(
        X_full, X_df.columns, reference_matrix=X_full[control]
    )
    if require_prediction_support and dropped:
        _, full_columns, _, _ = _full_rank_columns(X_full, X_df.columns)
        if len(full_columns) > len(retained):
            raise SupportError(
                "The outcome-regression design for treated entries extends "
                "outside the linear span of clean controls."
            )
    X0 = X[control]
    y0 = y[control]
    moment_exog = moment_params = None
    weighted_design_condition = np.nan
    min_relative_scale = np.nan
    if weights is None:
        beta, _, rank, singular = np.linalg.lstsq(X0, y0, rcond=None)
        prediction = X @ beta
        if singular.size and singular[-1] > 0.0:
            weighted_design_condition = float(singular[0] / singular[-1])
        if X.shape[1] > 1:
            min_relative_scale = 1.0
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != y.shape:
            raise ValueError("Outcome-regression weights must match the local stack.")
        if np.any(~np.isfinite(w[control])) or np.any(w[control] < 0.0):
            raise ValueError("Outcome-regression weights must be finite and nonnegative.")
        (beta, prediction, moment_exog, moment_params,
         rank, weighted_design_condition, min_relative_scale) = _weighted_outcome_qr(X, y, control, w)
    if rank != X.shape[1] or not np.all(np.isfinite(beta)) or not np.all(np.isfinite(prediction)):
        raise NuisanceConvergenceError(
            "The retained local outcome-regression basis has no finite full-rank fit."
        )
    fit = LocalORResult(
        params=np.asarray(beta, dtype=float),
        exog=X,
        design_info=X_df.design_info,
        formula=formula,
        column_names=retained,
        dropped_columns=dropped,
        moment_exog=moment_exog,
        moment_params=moment_params,
        weighted_design_condition=weighted_design_condition,
        weighted_design_min_relative_scale=min_relative_scale,
    )
    return fit, prediction


def _weighted_outcome_qr(X, y, control, weights):
    """Fit the same WLS in an invertible, weighted-centered coordinate system."""
    X0, y0 = X[control], y[control]
    w0 = weights[control]
    anchor = int(np.argmax(w0))
    if w0[anchor] <= 0.0:
        raise NuisanceConvergenceError("Outcome regression has no positive control weights.")
    w0 = w0 / w0[anchor]
    w0 /= w0.sum()
    root_w = np.sqrt(w0)
    # The intercept is part of every retained Patsy outcome design. Center
    # in two steps so the dominant row can retain a sub-ulp deviation.
    deviations = X[:, 1:] - X0[anchor, 1:]
    shifts = w0 @ deviations[control]
    centered = deviations - shifts
    scales = np.linalg.norm(root_w[:, None] * centered[control], axis=0)
    if np.any(~np.isfinite(scales)) or np.any(scales == 0.0):
        raise NuisanceConvergenceError(
            "The weighted outcome design has no variation for a retained column."
        )
    Z = np.column_stack((X[:, 0], centered / scales))
    if not np.all(np.isfinite(Z)):
        raise NuisanceConvergenceError("The centered outcome design is non-finite.")
    Q, R = np.linalg.qr(root_w[:, None] * Z[control], mode="reduced")
    singular_values = np.linalg.svd(R, compute_uv=False)
    tolerance = np.finfo(float).eps * max(X0.shape) * singular_values[0]
    rank = int(np.count_nonzero(singular_values > tolerance))
    if rank != X.shape[1]:
        raise NuisanceConvergenceError(
            "The weighted outcome design has no full-rank fit after centering and scaling."
        )
    delta = y0 - y0[anchor]
    params = np.linalg.solve(R, Q.T @ (root_w * delta))
    params[0] += y0[anchor]
    prediction = Z @ params
    # Keep the original coefficients for design diagnostics. Inference and
    # fitted values use the centered coordinates to avoid cancellation.
    slopes = params[1:] / scales
    intercept = params[0] - slopes @ (X0[anchor, 1:] + shifts)
    raw_params = np.r_[intercept, slopes]
    min_relative_scale = (
        float(np.min(scales / np.std(X0[:, 1:], axis=0))) if scales.size else np.nan
    )
    condition = float(singular_values[0] / singular_values[-1])
    return raw_params, prediction, Z, params, rank, condition, min_relative_scale


# ---------------------------------------------------------------------------
# Propensity-score estimation
# ---------------------------------------------------------------------------

class IPTConvergenceError(NuisanceConvergenceError):
    """Raised when IPT fails its numerical balancing conditions."""


def _check_finite_logit_mle(X, d, dates=None):
    """Detect strict or weak separation by its linear feasibility condition."""
    if dates is None:
        groups = [np.arange(len(d))]
    else:
        groups = pd.Series(dates).groupby(dates).indices.values()
    for rows in groups:
        local = X[rows]
        scale = np.max(np.abs(local), axis=0)
        active = scale > 0.0
        standardized = local[:, active] / scale[active]
        signed_design = (2.0 * d[rows] - 1.0)[:, None] * standardized
        # On this compact box, strict positivity for at least one margin
        # with every other margin nonnegative is precisely separation.
        result = optimize.linprog(
            -signed_design.sum(axis=0),
            A_ub=-signed_design,
            b_ub=np.zeros(len(rows)),
            bounds=[(-1.0, 1.0)] * standardized.shape[1],
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not result.success:
            raise NuisanceConvergenceError(
                f"The propensity-score separation check failed: {result.message}"
            )
        if -result.fun > 1e-7:
            label = f" in calendar cell {dates[rows[0]]!r}" if dates is not None else ""
            raise NuisanceConvergenceError(
                f"The local logit has complete or quasi-complete separation{label}. "
                "The unpenalized propensity score has no finite maximum likelihood estimate."
            )


def _fit_ps_logit(
    local_sample: pd.DataFrame,
    time: str,
    controls: List[str],
    ps_clip: Tuple[float, float],
    add_time_fe: bool = False,
    time_varying_slopes: bool = False,
    verify_finite_mle: bool = False,
) -> tuple:
    """Fit a local propensity score via maximum-likelihood logistic regression.

    Returns
    -------
    fit : GLMResultsWrapper or None
        Fitted model object (``None`` when no covariates are present).
    e_hat : np.ndarray
        Clipped propensity-score predictions.
    """
    formula = _build_formula(
        "D_local",
        time,
        controls,
        add_time_fe=add_time_fe,
        time_varying_slopes=time_varying_slopes,
    )
    y_mat, X_df = patsy.dmatrices(formula, local_sample, return_type="dataframe")
    d = np.asarray(y_mat, dtype=float).reshape(-1)
    X_full = np.asarray(X_df, dtype=float)
    X, retained, dropped, _ = _full_rank_columns(X_full, X_df.columns)
    if verify_finite_mle and controls:
        dates = local_sample[time].to_numpy() if add_time_fe and time_varying_slopes else None
        _check_finite_logit_mle(X, d, dates)
    fit_glm = sm.GLM(d, X, family=sm.families.Binomial()).fit(disp=False)
    if (
        not bool(getattr(fit_glm, "converged", True))
        or not np.all(np.isfinite(np.asarray(fit_glm.params, dtype=float)))
    ):
        raise NuisanceConvergenceError(
            "The local logit propensity model did not converge."
        )
    raw_e = expit(X @ np.asarray(fit_glm.params, dtype=float))
    if not np.all(np.isfinite(raw_e)):
        raise NuisanceConvergenceError(
            "The local logit propensity model produced non-finite predictions."
        )
    e_hat = np.clip(raw_e, ps_clip[0], ps_clip[1]) if ps_clip is not None else raw_e
    fit = LocalPSResult(
        params=np.asarray(fit_glm.params, dtype=float),
        exog=X,
        design_info=None,
        formula=formula,
        method="logit",
        success=True,
        optimizer_result=fit_glm,
        column_names=retained,
        dropped_columns=dropped,
    )
    return fit, e_hat


def _solve_profiled_interacted_tilting(X, d, dates, penalty, penalty_diagonal):
    """Solve the same penalized score after profiling calendar intercepts."""
    penalized = penalty_diagonal > 0.0
    scale = np.sqrt(penalty_diagonal[penalized])
    features = X[:, penalized] / scale
    cells = []
    n = len(d)
    for rows in pd.Series(dates).groupby(dates).indices.values():
        entrants = d[rows] == 1
        n_treated = int(entrants.sum())
        if n_treated == 0 or n_treated == len(rows):
            raise SupportError("Regularized tilting requires both arms in each calendar cell.")
        treated_mean = features[rows[entrants]].mean(axis=0)
        controls = features[rows[~entrants]] - treated_mean
        cells.append((rows, n_treated, treated_mean, controls))

    def gradient(theta):
        score = penalty * theta
        for _, n_treated, _, controls in cells:
            score = score + (n_treated / n) * (softmax(controls @ theta) @ controls)
        return score

    def hessian(theta):
        derivative = np.eye(len(theta)) * penalty
        for _, n_treated, _, controls in cells:
            weight = softmax(controls @ theta)
            centered_controls = controls - weight @ controls
            derivative += (n_treated / n) * (
                centered_controls.T @ (weight[:, None] * centered_controls)
            )
        return derivative

    if scale.size:
        root = optimize.least_squares(
            gradient, np.zeros(scale.size), jac=hessian,
            xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=5000,
        )
        theta = root.x
    else:
        theta = np.zeros(0)
        root = optimize.OptimizeResult(success=True, message="Calendar-intercept root")

    intercepts = np.empty(n)
    for rows, n_treated, treated_mean, controls in cells:
        intercepts[rows] = (
            np.log(n_treated) - logsumexp(controls @ theta) - treated_mean @ theta
        )
    gamma = np.zeros(X.shape[1])
    gamma[penalized] = theta / scale
    gamma[~penalized] = np.linalg.lstsq(X[:, ~penalized], intercepts, rcond=None)[0]
    root.x = gamma
    return root


def _fit_ps_ipt(
    local_sample: pd.DataFrame,
    time: str,
    controls: List[str],
    ps_clip: Tuple[float, float],
    add_time_fe: bool = False,
    time_varying_slopes: bool = False,
    balance_penalty: float = 0.0,
) -> tuple:
    """Fit exact or regularized approximate inverse-probability tilting.

    With ``balance_penalty=0``, IPT minimises the empirical tilting loss and
    exactly solves the sample balance equations (Graham et al. 2012).  With a
    positive penalty, the coefficients on covariates are ridge-regularized,
    while the intercept and pure calendar indicators remain unpenalized.
    Consequently, calendar margins remain exactly balanced and covariate
    balance is approximate.  The ridge metric is scale invariant: coefficient
    penalties are multiplied by the corresponding sample variance of each
    retained covariate column.

    Returns
    -------
    fit : LocalPSResult
        Fitted IPT model container.
    e_hat : np.ndarray
        Clipped propensity-score predictions.
    """
    formula = _build_formula(
        "D_local",
        time,
        controls,
        add_time_fe=add_time_fe,
        time_varying_slopes=time_varying_slopes,
    )

    if formula == "D_local ~ 1":
        d = np.asarray(local_sample["D_local"], dtype=float)
        p = float(np.mean(d))
        if ps_clip is not None:
            p = np.clip(p, ps_clip[0], ps_clip[1])
        else:
            p = np.clip(p, 1e-10, 1.0 - 1e-10)
        fit = LocalPSResult(
            params=np.array([np.log(p / (1.0 - p))]),
            exog=np.ones((len(local_sample), 1), dtype=float),
            design_info=None,
            formula=formula,
            method="ipt",
            success=True,
            balance_error=0.0,
            penalized_score_error=0.0,
            balance_penalty=float(balance_penalty),
            penalty_diagonal=np.zeros(1, dtype=float),
            raw_balance_moments=np.zeros(1, dtype=float),
            unpenalized_balance_error=0.0,
            penalized_balance_error=0.0,
            column_names=("Intercept",),
            dropped_columns=(),
        )
        return fit, np.full(len(local_sample), p, dtype=float)

    y_mat, X_df = patsy.dmatrices(formula, local_sample, return_type="dataframe")
    d = np.asarray(y_mat).reshape(-1).astype(float)
    X_full = np.asarray(X_df, dtype=float)
    X, retained, dropped, _ = _full_rank_columns(X_full, X_df.columns)

    penalty = float(balance_penalty)
    if not np.isfinite(penalty) or penalty < 0.0:
        raise ValueError("balance_penalty must be a finite non-negative number.")
    # Preserve exact balance for the intercept and pure calendar indicators.
    # Interactions containing ':' remain penalized because they encode slopes,
    # not calendar margins.  Penalizing the original coefficient by Var(X_j)
    # is equivalent to ridge-penalizing the coefficient of a standardized
    # covariate, making the tuning parameter invariant to units of measurement.
    time_prefix = f"C({time})["
    penalty_diagonal = np.zeros(X.shape[1], dtype=float)
    for j, name in enumerate(retained):
        is_calendar_margin = name == "Intercept" or (
            name.startswith(time_prefix) and ":" not in name
        )
        if not is_calendar_margin:
            scale = float(np.std(X[:, j], ddof=0))
            penalty_diagonal[j] = scale * scale if scale > 0.0 else 1.0

    # Warm-start from logistic regression; fall back to intercept-only on failure
    pbar = np.clip(np.mean(d), ps_clip[0] if ps_clip else 1e-6, ps_clip[1] if ps_clip else 1-1e-6)
    x0 = np.zeros(X.shape[1], dtype=float)
    x0[0] = np.log(pbar / (1.0 - pbar))
    try:
        glm_fit = sm.GLM(d, X, family=sm.families.Binomial()).fit(disp=False)
        if np.all(np.isfinite(glm_fit.params)):
            x0 = np.asarray(glm_fit.params, dtype=float)
    except Exception:
        pass

    def obj(gamma: np.ndarray) -> float:
        eta = np.asarray(X @ gamma, dtype=float)
        try:
            ee = _safe_exp(eta)
        except IPTConvergenceError:
            return np.inf
        tilting_loss = -float(np.mean(d * eta - (1.0 - d) * ee))
        ridge = 0.5 * penalty * float(np.dot(penalty_diagonal * gamma, gamma))
        return tilting_loss + ridge

    def grad(gamma: np.ndarray) -> np.ndarray:
        eta = np.asarray(X @ gamma, dtype=float)
        try:
            ee = _safe_exp(eta)
        except IPTConvergenceError:
            return np.full(X.shape[1], np.nan)
        score = X * (d - (1.0 - d) * ee)[:, None]
        return -np.mean(score, axis=0) + penalty * penalty_diagonal * gamma

    opt = optimize.minimize(
        obj, x0=x0, jac=grad, method="BFGS",
        options={"gtol": 1e-10, "maxiter": 5000},
    )
    if not opt.success or not np.all(np.isfinite(opt.x)):
        opt = optimize.minimize(
            obj, x0=x0, jac=grad, method="L-BFGS-B",
            options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 5000},
        )
    can_profile = penalty > 0.0 and add_time_fe and time_varying_slopes
    if not np.all(np.isfinite(opt.x)) and not can_profile:
        raise IPTConvergenceError(
            f"Local IPT propensity estimation failed: {opt.message}"
        )

    gamma_hat = np.asarray(opt.x, dtype=float)
    penalized_score_error = float(np.max(np.abs(grad(gamma_hat))))
    if can_profile and (not np.isfinite(penalized_score_error) or penalized_score_error > 1e-9):
        opt = _solve_profiled_interacted_tilting(
            X, d, local_sample[time].to_numpy(), penalty, penalty_diagonal,
        )
        gamma_hat = np.asarray(opt.x, dtype=float)
        penalized_score_error = float(np.max(np.abs(grad(gamma_hat))))
    if not np.isfinite(penalized_score_error) or penalized_score_error > 1e-9:
        def score(gamma: np.ndarray) -> np.ndarray:
            return -grad(gamma)

        def jac(gamma: np.ndarray) -> np.ndarray:
            ee = _safe_exp(X @ gamma)
            likelihood_jacobian = -(
                X.T @ (((1.0 - d) * ee)[:, None] * X)
            ) / len(d)
            return likelihood_jacobian - penalty * np.diag(penalty_diagonal)

        root = optimize.least_squares(
            score,
            gamma_hat,
            jac=jac,
            xtol=1e-13,
            ftol=1e-13,
            gtol=1e-13,
            max_nfev=5000,
        )
        if np.all(np.isfinite(root.x)):
            gamma_hat = np.asarray(root.x, dtype=float)
            penalized_score_error = float(np.max(np.abs(grad(gamma_hat))))
            opt = root
    if not np.isfinite(penalized_score_error) or penalized_score_error > 1e-9:
        if penalty == 0.0:
            raise IPTConvergenceError(
                "Local IPT propensity estimation did not satisfy the balancing "
                "moments "
                f"(maximum absolute residual={penalized_score_error:.3e})."
            )
        raise IPTConvergenceError(
            "Local regularized IPT estimation did not satisfy its penalized "
            "score equations "
            f"(maximum absolute residual={penalized_score_error:.3e})."
        )
    raw_moments = np.mean(
        X * (d - (1.0 - d) * _safe_exp(X @ gamma_hat))[:, None], axis=0
    )
    balance_error = float(np.max(np.abs(raw_moments)))
    unpenalized = penalty_diagonal == 0.0
    penalized = ~unpenalized
    unpenalized_balance_error = float(
        np.max(np.abs(raw_moments[unpenalized])) if np.any(unpenalized) else 0.0
    )
    penalized_balance_error = float(
        np.max(np.abs(raw_moments[penalized])) if np.any(penalized) else 0.0
    )
    # For IPT the natural weight is exp(gamma'X); we expose expit for
    # overlap diagnostics only. When ps_clip is None (default), return
    # exp(xg) directly as the effective "propensity odds" so that the
    # point estimate and the influence function use the same quantity.
    raw_e = expit(X @ gamma_hat)
    e_hat = np.clip(raw_e, ps_clip[0], ps_clip[1]) if ps_clip is not None else raw_e
    fit = LocalPSResult(
        params=gamma_hat,
        exog=X,
        design_info=X_df.design_info,
        formula=formula,
        method="approximate_ipt" if penalty > 0.0 else "ipt",
        success=True,
        optimizer_result=opt,
        balance_error=balance_error,
        penalized_score_error=penalized_score_error,
        balance_penalty=penalty,
        penalty_diagonal=penalty_diagonal,
        raw_balance_moments=raw_moments,
        unpenalized_balance_error=unpenalized_balance_error,
        penalized_balance_error=penalized_balance_error,
        column_names=retained,
        dropped_columns=dropped,
    )
    return fit, e_hat


# ---------------------------------------------------------------------------
# Outcome regression
# ---------------------------------------------------------------------------

def _fit_or_ols_controls(
    local_sample: pd.DataFrame,
    time: str,
    controls: List[str],
    add_time_fe: bool = True,
    time_varying_slopes: bool = False,
    require_prediction_support: bool = False,
) -> tuple:
    """OLS outcome regression on clean-control observations.

    Returns ``(fitted_model, predicted_values_for_full_sample)``.
    """
    return _outcome_design(
        local_sample, time, controls, weights=None, add_time_fe=add_time_fe,
        time_varying_slopes=time_varying_slopes,
        require_prediction_support=require_prediction_support,
    )


def _fit_or_wls_controls(
    local_sample: pd.DataFrame,
    time: str,
    controls: List[str],
    weights: np.ndarray,
    add_time_fe: bool = True,
    time_varying_slopes: bool = False,
    require_prediction_support: bool = False,
) -> tuple:
    """Fit the clean-control outcome regression with the supplied tilting odds."""
    return _outcome_design(
        local_sample,
        time,
        controls,
        weights=np.asarray(weights, dtype=float),
        add_time_fe=add_time_fe,
        time_varying_slopes=time_varying_slopes,
        require_prediction_support=require_prediction_support,
    )


# ---------------------------------------------------------------------------
# Semiparametric estimators
# ---------------------------------------------------------------------------


def _compute_ra(
    local_sample: pd.DataFrame,
    unit: str,
    time: str,
    controls: List[str],
    compute_influence: bool,
    or_time_varying_slopes: bool = False,
    or_training_sample: Optional[pd.DataFrame] = None,
    panel_unit: Optional[str] = None,
) -> dict:
    """Regression-adjustment ATT-h estimator.

    .. math::
        \\hat{\\tau}_h^{RA} = \\frac{1}{N_1}
            \\sum_{i: D_i=1} \\bigl(Y_i - \\hat{m}_0(X_i)\\bigr)

    where :math:`\\hat{m}_0` is estimated on clean controls only.
    """
    # RA imputation requires a clean control in every time cell used: the
    # outcome regression carries a calendar-time fixed effect that is
    # unidentified for a treated-only cell, so prediction on such a cell fails.
    # Restrict to time cells with at least one clean control (treated units in
    # control-less cells cannot be imputed and are excluded from the RA
    # average). This mirrors the RA-LP-DiD restriction in the lpdid module and
    # is required because build_local_sample now keeps control-less cells.
    _hc = local_sample.loc[local_sample["D_local"] == 0].groupby(time).size()
    local_sample = local_sample.loc[
        local_sample[time].isin(_hc.loc[_hc > 0].index)
    ].copy()
    training_sample = (
        local_sample.copy()
        if or_training_sample is None else or_training_sample.copy()
    )
    if "_target_support" not in training_sample:
        training_sample["_target_support"] = True

    y = np.asarray(local_sample["outcome_local"], dtype=float)
    d = np.asarray(local_sample["D_local"], dtype=float)
    fit_or, _ = _fit_or_ols_controls(
        training_sample, time, controls,
        time_varying_slopes=or_time_varying_slopes,
    )
    z_all = _build_exog_from_fit(fit_or, local_sample)
    beta_hat = np.asarray(fit_or.params, dtype=float)
    m0_hat = z_all @ beta_hat
    resid = y - m0_hat
    mu1_hat = float(np.mean(resid[d == 1]))

    y_train = np.asarray(training_sample["outcome_local"], dtype=float)
    d_train = np.asarray(training_sample["D_local"], dtype=float)
    target_train = np.asarray(
        training_sample["_target_support"], dtype=bool
    ).astype(float)
    z_train = _build_exog_from_fit(fit_or, training_sample)
    cluster_ids = training_sample[unit].to_numpy()
    unit_ids = training_sample[panel_unit or unit].to_numpy()

    n_params = int(len(beta_hat) + 1)
    diagnostics = {
        "or_retained_columns": tuple(fit_or.column_names),
        "or_dropped_columns": tuple(fit_or.dropped_columns),
        "n_target_rows": int(len(local_sample)),
        "n_or_training_rows": int(len(training_sample)),
        "n_auxiliary_or_control_rows": int(
            (
                training_sample["D_local"].eq(0)
                & ~training_sample["_target_support"].astype(bool)
            ).sum()
        ),
    }
    if not compute_influence:
        return {
            "estimate": mu1_hat, "se": np.nan,
            "n_moment_parameters": n_params,
            "n_inference_rows": int(len(training_sample)),
            "n_inference_clusters": int(training_sample[unit].nunique()),
            **diagnostics,
        }

    theta_hat = np.concatenate([beta_hat, np.array([mu1_hat])])

    def moments_obs(theta):
        pb = z_train.shape[1]
        beta, mu1 = theta[:pb], theta[pb]
        resid_theta = y_train - z_train @ beta
        m_beta = (
            ((1.0 - d_train))[:, None]
            * z_train
            * resid_theta[:, None]
        )
        m_mu1 = (
            target_train * d_train * (resid_theta - mu1)
        )[:, None]
        return np.column_stack([m_beta, m_mu1])

    def target_grad(theta):
        g = np.zeros_like(theta)
        g[-1] = 1.0
        return g

    infl = stacked_influence(
        theta_hat, moments_obs, cluster_ids, target_grad=target_grad,
        unit_ids=unit_ids,
    )
    psi = infl["psi"].reshape(-1)
    return {
        "estimate": mu1_hat,
        "se": se_from_influence(psi),
        "psi_by_cluster": pd.Series(
            psi, index=pd.Index(infl["cluster_labels"]), dtype=float
        ),
        "psi_by_unit": pd.Series(
            infl["psi_by_unit"].reshape(-1),
            index=pd.Index(infl["unit_labels"]), dtype=float,
        ),
        "n_moment_parameters": n_params,
        "n_inference_rows": int(len(training_sample)),
        "n_inference_clusters": int(training_sample[unit].nunique()),
        **_sandwich_diagnostics(infl),
        **diagnostics,
    }


def _cohort_control_weights(local_sample, time, d, odds):
    """Return cohort-normalized weights on the scale of treated counts."""
    cohort, labels = pd.factorize(local_sample[time], sort=False)
    treated_counts = np.bincount(cohort, weights=d, minlength=len(labels))
    control_mass = np.bincount(cohort, weights=(1.0 - d) * odds, minlength=len(labels))
    if np.any(control_mass <= 0.0) or not np.isfinite(control_mass).all():
        raise SupportError("A calendar cell has zero or non-finite control weight mass.")
    weights = (1.0 - d) * odds / control_mass[cohort]
    return cohort, weights * treated_counts[cohort], weights


def _crossfit_cohort_score(sample, unit, time, d, residual, odds, share_inference):
    """Return the cohort contrast and orthogonal row scores at fitted nuisances."""
    cohort, _, weights = _cohort_control_weights(sample, time, d, odds)
    n_treated = np.bincount(cohort, weights=d)
    if np.any(n_treated <= 0):
        raise SupportError("Every retained cohort must contain entrants.")
    q = n_treated / n_treated.sum()
    mu1 = np.bincount(cohort, weights=d * residual) / n_treated
    mu0 = np.bincount(cohort, weights=weights * residual)
    effects = mu1 - mu0
    estimate = float(q @ effects)
    row_influence = q[cohort] * (
        d * (residual - mu1[cohort]) / n_treated[cohort]
        - weights * (residual - mu0[cohort])
    )
    if share_inference == "estimated":
        row_influence += d * (effects[cohort] - estimate) / n_treated.sum()
    if not np.isfinite(estimate) or not np.isfinite(row_influence).all():
        raise SupportError("The cohort-normalized contrast or influence scores are nonfinite.")

    controls = d == 0.0
    control_cluster_weights = pd.DataFrame({
        "cohort": cohort[controls],
        "cluster": sample.loc[controls, unit].to_numpy(),
        "weight": weights[controls],
    }).groupby(["cohort", "cluster"], sort=False, observed=True).weight.sum()
    max_share = control_cluster_weights.groupby(level="cohort").max()
    eff_clusters = 1.0 / control_cluster_weights.pow(2).groupby(level="cohort").sum()
    control_mass = np.bincount(cohort, weights=(1.0 - d) * odds)
    details = {
        label: {
            "n_entrants": int(n_treated[g]),
            "entrant_share": float(q[g]),
            "estimate": float(effects[g]),
            "control_odds_mass": float(control_mass[g]),
            "max_control_cluster_share": float(max_share.loc[g]),
            "effective_control_clusters": float(eff_clusters.loc[g]),
        }
        for g, label in enumerate(pd.unique(sample[time]))
    }
    # Fixed shares aggregate two estimated residual means per cohort. Estimated
    # shares admit one aggregate treated moment and one control ratio per cohort.
    n_moments = len(q) + 1 if share_inference == "estimated" else 2 * len(q)
    return estimate, row_influence, n_moments, details


def _cohort_score_inference(
    result, local_sample, unit, panel_unit, time, d, residual, odds, fit_ps,
    *, fit_or=None, weighted_or=False, balance_penalty=0.0,
):
    """Sandwich for treated-share aggregation of local Hájek contrasts.

    The target moment is D times the residual minus its cohort's weighted
    control residual mean and the aggregate effect. Its empirical derivative
    therefore includes variation in the treated cohort shares.
    """
    cohort, adjusted_odds, normalized_odds = _cohort_control_weights(local_sample, time, d, odds)
    n = len(d)
    n_cohorts = int(cohort.max()) + 1
    treated = d == 1
    if local_sample.loc[treated, unit].nunique() < 2:
        return {**result, "inference_unavailable_reason": "insufficient_treated_clusters"}
    control_cluster_mass = (
        pd.DataFrame({"cluster": local_sample[unit], "odds": adjusted_odds})
        .groupby("cluster", sort=False)["odds"].sum().to_numpy()
    )
    largest = int(np.argmax(control_cluster_mass))
    other = np.delete(control_cluster_mass, largest).sum() / control_cluster_mass[largest]
    if 1.0 + other == 1.0:
        return {**result, "inference_unavailable_reason": "insufficient_effective_control_clusters"}

    X = fit_ps.exog
    gamma = fit_ps.params
    logit = fit_ps.method == "logit"
    if fit_or is None:
        Z = np.empty((n, 0))
    elif weighted_or:
        Z = fit_or.moment_exog
    else:
        Z = _build_exog_from_fit(fit_or, local_sample)

    pb, pg = Z.shape[1], X.shape[1]
    gamma_slice = slice(pb, pb + pg)
    means_slice = slice(pb + pg, pb + pg + n_cohorts)
    control_odds = (1.0 - d) * odds
    p = expit(X @ gamma)
    or_weight = control_odds if weighted_or else 1.0 - d
    ps_hessian_weight = p * (1.0 - p) if logit else control_odds

    # All target-side moments are evaluated only at the fitted root. We can
    # rescale each cohort control equation by its fitted total odds mass,
    # an invertible change of moment scale with no effect on the sandwich.
    cell_means = np.bincount(cohort, weights=normalized_odds * residual)
    centered_control = residual - cell_means[cohort]
    target = result["estimate"]
    cohort_indicator = np.eye(n_cohorts)[cohort]
    m_beta = (or_weight * residual)[:, None] * Z
    if logit:
        m_gamma = (d - p)[:, None] * X
    else:
        m_gamma = (d - control_odds)[:, None] * X

    A = np.zeros((result["n_moment_parameters"], result["n_moment_parameters"]))
    A[:pb, :pb] = -(Z.T @ (or_weight[:, None] * Z)) / n
    if weighted_or:
        A[:pb, gamma_slice] = Z.T @ ((control_odds * residual)[:, None] * X) / n
    A[gamma_slice, gamma_slice] = -(X.T @ (ps_hessian_weight[:, None] * X)) / n
    if balance_penalty > 0.0:
        penalty_diagonal = np.asarray(fit_ps.penalty_diagonal, dtype=float)
        centered_square = (X - X.mean(axis=0)) ** 2
        penalty_rows = penalty_diagonal + (
            centered_square - centered_square.mean(axis=0)
        ) * (penalty_diagonal > 0.0)
        m_gamma = m_gamma - balance_penalty * penalty_rows * gamma
        A[gamma_slice, gamma_slice] -= balance_penalty * np.diag(penalty_diagonal)

    m_cell_means = (normalized_odds * centered_control)[:, None] * cohort_indicator
    m_tau = d * (centered_control - target)
    A[means_slice, :pb] = -(cohort_indicator.T @ (normalized_odds[:, None] * Z)) / n
    A[means_slice, gamma_slice] = cohort_indicator.T @ (m_cell_means.sum(axis=1)[:, None] * X) / n
    A[means_slice, means_slice] = -np.diag(np.bincount(cohort, weights=normalized_odds)) / n
    A[-1, :pb] = -(d @ Z) / n
    A[-1, means_slice] = -np.bincount(cohort, weights=d) / n
    A[-1, -1] = -d.mean()
    moments = np.column_stack((m_beta, m_gamma, m_cell_means, m_tau))
    contrast = np.zeros(len(A))
    contrast[-1] = 1.0
    # The analytic Jacobian and moments are computed above at the fitted
    # root. stacked_influence never differentiates this evaluated callback.
    theta_hat = np.r_[np.zeros(pb), gamma, cell_means, target]
    try:
        infl = stacked_influence(
            theta_hat, lambda theta: moments, local_sample[unit].to_numpy(),
            target_grad=lambda theta: contrast, analytic_jacobian=A,
            unit_ids=local_sample[panel_unit or unit].to_numpy(),
        )
    except (JacobianError, np.linalg.LinAlgError) as error:
        return {
            **result,
            "inference_unavailable_reason": "cohort_score_jacobian_unavailable",
            "sandwich_jacobian_failure": str(error),
            **{f"sandwich_{key}": value for key, value in getattr(error, "diagnostics", {}).items()},
        }
    psi = infl["psi"].reshape(-1)
    se = se_from_influence(psi)
    if not np.isfinite(se) or se == 0.0:
        return {**result, "inference_unavailable_reason": "degenerate_cohort_score_influence",
                **_sandwich_diagnostics(infl)}
    return {
        **result,
        "se": se,
        "psi_by_cluster": pd.Series(psi, index=pd.Index(infl["cluster_labels"]), dtype=float),
        "psi_by_unit": pd.Series(infl["psi_by_unit"].reshape(-1),
                                 index=pd.Index(infl["unit_labels"]), dtype=float),
        **_sandwich_diagnostics(infl),
    }


def _compute_ipw(
    local_sample: pd.DataFrame,
    unit: str,
    time: str,
    controls: List[str],
    ps_method: str,
    ps_clip: Tuple[float, float],
    ps_with_time_fe: bool,
    ps_time_varying_slopes: bool,
    compute_influence: bool,
    balance_penalty: float = 0.0,
    panel_unit: Optional[str] = None,
    dr_normalization: str = "global",
) -> dict:
    """IPW ATT-h estimator.

    .. math::
        \\hat{\\tau}_h^{IPW} = \\bar{Y}_1
            - \\frac{\\sum_{i:D_i=0} o_i Y_i}{\\sum_{i:D_i=0} o_i}

    where :math:`o_i = e(X_i) / (1 - e(X_i))` are propensity-score odds.
    The propensity score is estimated by logistic regression (``'generic'``)
    or IPT (``'improved'``).
    """
    if ps_with_time_fe or dr_normalization == "cohort":
        # A saturated time fixed effect is not finitely identified in a
        # calendar cell containing controls only. Such cells do not enter
        # the treated-entry ATT contrast and have population propensity zero.
        # Restrict propensity-based estimators to event-time cells containing
        # both treated entrants and clean controls.
        local_sample = _restrict_to_treated_time_cells(local_sample, time)
    else:
        local_sample = _drop_all_treated_time_cells(local_sample, time)

    y = np.asarray(local_sample["outcome_local"], dtype=float)
    d = np.asarray(local_sample["D_local"], dtype=float)
    cluster_ids = local_sample[unit].to_numpy()
    unit_ids = local_sample[panel_unit or unit].to_numpy()

    if ps_method in {"improved", "approximate"}:
        fit_ps, e_hat = _fit_ps_ipt(
            local_sample,
            time,
            controls,
            ps_clip,
            add_time_fe=ps_with_time_fe,
            time_varying_slopes=ps_time_varying_slopes,
            balance_penalty=(balance_penalty if ps_method == "approximate" else 0.0),
        )
        X = np.asarray(fit_ps.exog, dtype=float)
        gamma_hat = np.asarray(fit_ps.params, dtype=float)
        score_moment = "ipt"
    else:
        fit_ps, e_hat = _fit_ps_logit(
            local_sample,
            time,
            controls,
            ps_clip,
            add_time_fe=ps_with_time_fe,
            time_varying_slopes=ps_time_varying_slopes,
            verify_finite_mle=ps_time_varying_slopes or dr_normalization == "cohort",
        )
        X = np.asarray(fit_ps.exog, dtype=float)
        gamma_hat = np.asarray(fit_ps.params, dtype=float)
        score_moment = "logit"

    # With clipping disabled by the formal API, logit and IPT odds are
    # evaluated as exp(X gamma), avoiding hidden probability truncation.
    odds = _safe_exp(X @ gamma_hat)
    mu1_hat = float(np.mean(y[d == 1]))
    adjusted_odds = odds
    if dr_normalization == "cohort":
        _, adjusted_odds, _ = _cohort_control_weights(local_sample, time, d, odds)
    lam = adjusted_odds[d == 0]
    lam_sum = float(lam.sum())
    if lam_sum <= 1e-12:
        raise ValueError(
            "IPW control weight sum is effectively zero; "
            "local overlap is insufficient at this horizon."
        )
    mu0_hat = float(np.dot(lam, y[d == 0]) / lam_sum)
    tau_hat = mu1_hat - mu0_hat
    diagnostics = {
        "ps_retained_columns": tuple(fit_ps.column_names),
        "ps_dropped_columns": tuple(fit_ps.dropped_columns),
        **(
            _tilting_diagnostics(fit_ps, d, odds)
            if ps_method in {"improved", "approximate"}
            else {"ipt_balance_error": np.nan}
        ),
        **_overlap_diagnostics(d, e_hat, adjusted_odds),
    }
    n_target = local_sample[time].nunique() + 1 if dr_normalization == "cohort" else 2
    n_params = int(len(gamma_hat) + n_target)

    if not compute_influence:
        return {
            "estimate": tau_hat, "se": np.nan,
            "n_moment_parameters": n_params,
            "n_inference_rows": int(len(local_sample)),
            "n_inference_clusters": int(local_sample[unit].nunique()),
            **diagnostics,
        }

    if dr_normalization == "cohort":
        result = {
            "estimate": tau_hat, "se": np.nan,
            "n_moment_parameters": n_params,
            "n_inference_rows": len(local_sample),
            "n_inference_clusters": local_sample[unit].nunique(),
            **diagnostics,
        }
        return _cohort_score_inference(
            result, local_sample, unit, panel_unit, time, d, y, odds, fit_ps,
            balance_penalty=balance_penalty if ps_method == "approximate" else 0.0,
        )

    theta_hat = np.concatenate([gamma_hat, np.array([mu1_hat, mu0_hat])])

    def moments_obs(theta):
        pg = X.shape[1]
        gamma, mu1, mu0 = theta[:pg], theta[pg], theta[pg + 1]
        xg = _clip_linear_index(X @ gamma)
        pihat = (np.clip(expit(xg), ps_clip[0], ps_clip[1])
                 if ps_clip is not None else expit(xg))
        if score_moment == "ipt":
            # IPT estimating equation uses exp(gamma'X) as the tilting odds.
            # The ATT component uses the same effective odds as the point
            # estimate; with ps_clip=None this is exactly exp(gamma'X).
            ipt_odds_score = _safe_exp(xg)
            odds_theta = ipt_odds_score
            m_gamma = X * (d - (1.0 - d) * ipt_odds_score)[:, None]
            if ps_method == "approximate":
                m_gamma = m_gamma - (
                    balance_penalty
                    * np.asarray(fit_ps.penalty_diagonal, dtype=float)
                    * gamma
                )[None, :]
            m_mu1 = (d * (y - mu1))[:, None]
            m_mu0 = ((1.0 - d) * odds_theta * (y - mu0))[:, None]
        else:
            m_gamma = X * (d - pihat)[:, None]
            odds_theta = _safe_exp(xg)
            m_mu1 = (d * (y - mu1))[:, None]
            m_mu0 = ((1.0 - d) * odds_theta * (y - mu0))[:, None]
        return np.column_stack([m_gamma, m_mu1, m_mu0])

    def target_grad(theta):
        g = np.zeros_like(theta)
        g[-2] = 1.0
        g[-1] = -1.0
        return g

    infl = stacked_influence(
        theta_hat, moments_obs, cluster_ids, target_grad=target_grad,
        unit_ids=unit_ids,
    )
    psi = infl["psi"].reshape(-1)
    return {
        "estimate": tau_hat,
        "se": se_from_influence(psi),
        "psi_by_cluster": pd.Series(
            psi, index=pd.Index(infl["cluster_labels"]), dtype=float
        ),
        "psi_by_unit": pd.Series(
            infl["psi_by_unit"].reshape(-1),
            index=pd.Index(infl["unit_labels"]), dtype=float,
        ),
        "n_moment_parameters": n_params,
        "n_inference_rows": int(len(local_sample)),
        "n_inference_clusters": int(local_sample[unit].nunique()),
        **_sandwich_diagnostics(infl),
        **diagnostics,
    }


def _compute_dr_generic(
    local_sample: pd.DataFrame,
    unit: str,
    time: str,
    ps_controls: List[str],
    or_controls: List[str],
    ps_clip: Tuple[float, float],
    ps_with_time_fe: bool,
    ps_time_varying_slopes: bool,
    compute_influence: bool,
    or_time_varying_slopes: bool = False,
    panel_unit: Optional[str] = None,
    dr_normalization: str = "global",
) -> dict:
    """Doubly robust ATT-h estimator (generic logit + OLS specification).

    The DR correction applies IPW reweighting to the outcome-regression
    residuals, yielding consistency when *either* the propensity score *or*
    the outcome regression is correctly specified.

    .. math::
        \\hat{\\tau}_h^{DR} = \\frac{1}{N_1}\\sum_{i:D_i=1}(Y_i - \\hat{m}_0(X_i))
            - \\frac{\\sum_{i:D_i=0} o_i (Y_i - \\hat{m}_0(X_i))}{\\sum_{i:D_i=0} o_i}
    """
    if ps_with_time_fe or dr_normalization == "cohort":
        # A saturated time fixed effect is not finitely identified in a
        # calendar cell containing controls only. Such cells do not enter
        # the treated-entry ATT contrast and have population propensity zero.
        # Restrict propensity-based estimators to event-time cells containing
        # both treated entrants and clean controls.
        local_sample = _restrict_to_treated_time_cells(local_sample, time)
    else:
        local_sample = _drop_all_treated_time_cells(local_sample, time)

    y = np.asarray(local_sample["outcome_local"], dtype=float)
    d = np.asarray(local_sample["D_local"], dtype=float)
    cluster_ids = local_sample[unit].to_numpy()
    unit_ids = local_sample[panel_unit or unit].to_numpy()

    ps_controls = list(ps_controls or [])
    or_controls = list(or_controls or [])

    fit_ps, e_hat = _fit_ps_logit(
        local_sample,
        time,
        ps_controls,
        ps_clip,
        add_time_fe=ps_with_time_fe,
        time_varying_slopes=ps_time_varying_slopes,
        verify_finite_mle=ps_time_varying_slopes or dr_normalization == "cohort",
    )
    fit_or, m0_hat = _fit_or_ols_controls(
        local_sample, time, or_controls, time_varying_slopes=or_time_varying_slopes,
        require_prediction_support=dr_normalization == "cohort",
    )
    X = np.asarray(fit_ps.exog, dtype=float)
    gamma_hat = np.asarray(fit_ps.params, dtype=float)
    beta_hat = np.asarray(fit_or.params, dtype=float)
    resid = y - m0_hat
    odds = _safe_exp(X @ gamma_hat)
    mu1_hat = float(np.mean(resid[d == 1]))
    adjusted_odds = odds
    if dr_normalization == "cohort":
        _, adjusted_odds, _ = _cohort_control_weights(local_sample, time, d, odds)
    lam = adjusted_odds[d == 0]
    lam_sum = float(lam.sum())
    if lam_sum <= 1e-12:
        raise ValueError(
            "DR-IPW control weight sum is effectively zero; "
            "local overlap is insufficient at this horizon."
        )
    mu0_hat = float(np.dot(lam, resid[d == 0]) / lam_sum)
    tau_hat = mu1_hat - mu0_hat
    diagnostics = {
        "ps_retained_columns": tuple(fit_ps.column_names),
        "ps_dropped_columns": tuple(fit_ps.dropped_columns),
        "or_retained_columns": tuple(fit_or.column_names),
        "or_dropped_columns": tuple(fit_or.dropped_columns),
        **_overlap_diagnostics(d, e_hat, adjusted_odds),
    }
    n_target = local_sample[time].nunique() + 1 if dr_normalization == "cohort" else 2
    n_params = int(len(beta_hat) + len(gamma_hat) + n_target)

    if not compute_influence:
        return {
            "estimate": tau_hat, "se": np.nan,
            "n_moment_parameters": n_params,
            "n_inference_rows": int(len(local_sample)),
            "n_inference_clusters": int(local_sample[unit].nunique()),
            **diagnostics,
        }

    if dr_normalization == "cohort":
        result = {
            "estimate": tau_hat, "se": np.nan,
            "n_moment_parameters": n_params,
            "n_inference_rows": len(local_sample),
            "n_inference_clusters": local_sample[unit].nunique(),
            **diagnostics,
        }
        return _cohort_score_inference(
            result, local_sample, unit, panel_unit, time, d, resid, odds, fit_ps, fit_or=fit_or,
        )

    z_all = _build_exog_from_fit(fit_or, local_sample)
    theta_hat = np.concatenate([beta_hat, gamma_hat, np.array([mu1_hat, mu0_hat])])

    def moments_obs(theta):
        pb, pg = z_all.shape[1], X.shape[1]
        beta, gamma = theta[:pb], theta[pb:pb + pg]
        mu1, mu0 = theta[pb + pg], theta[pb + pg + 1]
        xg = X @ gamma
        pihat = expit(xg)
        odds_theta = _safe_exp(xg)
        resid_theta = y - z_all @ beta
        m_beta = ((1.0 - d))[:, None] * z_all * resid_theta[:, None]
        m_gamma = X * (d - pihat)[:, None]
        m_mu1 = (d * (resid_theta - mu1))[:, None]
        m_mu0 = ((1.0 - d) * odds_theta * (resid_theta - mu0))[:, None]
        return np.column_stack([m_beta, m_gamma, m_mu1, m_mu0])

    def target_grad(theta):
        g = np.zeros_like(theta)
        g[-2] = 1.0
        g[-1] = -1.0
        return g

    infl = stacked_influence(
        theta_hat, moments_obs, cluster_ids, target_grad=target_grad,
        unit_ids=unit_ids,
    )
    psi = infl["psi"].reshape(-1)
    return {
        "estimate": tau_hat,
        "se": se_from_influence(psi),
        "psi_by_cluster": pd.Series(
            psi, index=pd.Index(infl["cluster_labels"]), dtype=float
        ),
        "psi_by_unit": pd.Series(
            infl["psi_by_unit"].reshape(-1),
            index=pd.Index(infl["unit_labels"]), dtype=float,
        ),
        "n_moment_parameters": n_params,
        "n_inference_rows": int(len(local_sample)),
        "n_inference_clusters": int(local_sample[unit].nunique()),
        **_sandwich_diagnostics(infl),
        **diagnostics,
    }


def _compute_dr_improved(
    local_sample: pd.DataFrame,
    unit: str,
    time: str,
    ps_controls: List[str],
    or_controls: List[str],
    ps_clip: Tuple[float, float],
    ps_with_time_fe: bool,
    ps_time_varying_slopes: bool,
    compute_influence: bool,
    or_time_varying_slopes: bool = False,
    balance_penalty: float = 0.0,
    panel_unit: Optional[str] = None,
    outcome_regression: str = "wls",
    dr_normalization: str = "global",
) -> dict:
    """Exact or approximate-tilting augmented ATT-h estimator.

    The default clean-control regression weights observations by the same
    fitted tilting odds as the ATT score. OLS is also available. A positive
    ``balance_penalty`` replaces exact
    covariate balance with scale-invariant ridge-regularized approximate
    balance; intercept and calendar margins remain exact.  The resulting
    estimator is outcome-regression robust for fixed positive regularization,
    but the classical propensity-score robustness of DR-IPT additionally
    requires a vanishing-penalty sequence and regularity conditions.
    """
    if ps_with_time_fe or dr_normalization == "cohort":
        # A saturated time fixed effect is not finitely identified in a
        # calendar cell containing controls only. Such cells do not enter
        # the treated-entry ATT contrast and have population propensity zero.
        # Restrict propensity-based estimators to event-time cells containing
        # both treated entrants and clean controls.
        local_sample = _restrict_to_treated_time_cells(local_sample, time)
    else:
        local_sample = _drop_all_treated_time_cells(local_sample, time)

    y = np.asarray(local_sample["outcome_local"], dtype=float)
    d = np.asarray(local_sample["D_local"], dtype=float)
    cluster_ids = local_sample[unit].to_numpy()
    unit_ids = local_sample[panel_unit or unit].to_numpy()
    ps_controls = list(ps_controls or [])
    or_controls = list(or_controls or [])

    # First nuisance: local IPT propensity score.
    fit_ps, e_hat = _fit_ps_ipt(
        local_sample,
        time,
        ps_controls,
        ps_clip,
        add_time_fe=ps_with_time_fe,
        time_varying_slopes=ps_time_varying_slopes,
        balance_penalty=balance_penalty,
    )
    X = np.asarray(fit_ps.exog, dtype=float)
    gamma_hat = np.asarray(fit_ps.params, dtype=float)
    odds = _safe_exp(X @ gamma_hat)

    # Use the already fitted odds for both the WLS regression and the ATT score.
    weighted_or = outcome_regression == "wls"
    if not weighted_or:
        fit_or, m0_hat = _fit_or_ols_controls(
            local_sample,
            time,
            or_controls,
            add_time_fe=True,
            time_varying_slopes=or_time_varying_slopes,
            require_prediction_support=dr_normalization == "cohort",
        )
    else:
        fit_or, m0_hat = _fit_or_wls_controls(
            local_sample,
            time,
            or_controls,
            weights=odds,
            add_time_fe=True,
            time_varying_slopes=or_time_varying_slopes,
            require_prediction_support=dr_normalization == "cohort",
        )

    resid = y - m0_hat
    mu1_hat = float(np.mean(resid[d == 1]))
    adjusted_odds = odds
    if dr_normalization == "cohort":
        _, adjusted_odds, _ = _cohort_control_weights(local_sample, time, d, odds)
    lam = adjusted_odds[d == 0]
    lam_sum = float(lam.sum())
    if lam_sum <= 1e-12:
        raise ValueError(
            "Improved DR control residual weight sum is effectively zero; "
            "local overlap is insufficient at this horizon."
        )
    mu0_hat = float(np.dot(lam, resid[d == 0]) / lam_sum)
    tau_hat = mu1_hat - mu0_hat

    # The formal improved estimator satisfies IPT = DRIPT whenever the
    # outcome-regression basis is nested in the IPT basis. Verify that
    # identity instead of trusting the optimizer status alone.
    z_all = _build_exog_from_fit(fit_or, local_sample)
    rank_x = np.linalg.matrix_rank(X)
    nested_or_basis = (
        np.linalg.matrix_rank(np.column_stack([X, z_all])) == rank_x
    )
    tau_ipt = float(
        np.mean(y[d == 1])
        - np.dot(lam, y[d == 0]) / lam_sum
    )
    beta_hat = np.asarray(fit_or.params, dtype=float)
    nested_difference = abs(tau_hat - tau_ipt)
    if nested_or_basis:
        treated_z_mean = np.mean(z_all[d == 1], axis=0)
        weighted_control_z_mean = np.average(
            z_all[d == 0], axis=0, weights=lam
        )
        nested_basis_imbalance = (
            treated_z_mean - weighted_control_z_mean
        )
        nested_basis_balance_error = float(
            np.max(np.abs(nested_basis_imbalance))
        )
        # Under exact IPT balance, tau_IPT == tau_DRIPT. In floating-point
        # arithmetic the observed discrepancy is bounded by the fitted OR
        # coefficients times the residual imbalance in its retained basis.
        # Certify that measured numerical bound rather than imposing a
        # scale-free absolute cutoff on the treatment-effect estimate.
        identity_roundoff = (
            100.0
            * np.finfo(float).eps
            * max(
                1.0,
                abs(tau_hat),
                abs(tau_ipt),
                float(np.max(np.abs(y))),
            )
        )
        identity_tolerance = float(
            max(
                1e-10,
                10.0
                * np.dot(
                    np.abs(beta_hat),
                    np.abs(nested_basis_imbalance),
                )
                + identity_roundoff,
            )
        )
    else:
        nested_basis_balance_error = np.nan
        identity_tolerance = np.nan
    if (
        balance_penalty == 0.0
        and nested_or_basis
        and (
            not np.isfinite(identity_tolerance)
            or nested_difference > identity_tolerance
        )
    ):
        raise IPTConvergenceError(
            "The IPT--DRIPT nesting identity failed despite nested nuisance "
            "bases: the discrepancy exceeds the tolerance implied by the "
            "measured residual balance "
            f"(difference={nested_difference:.3e}, "
            f"tolerance={identity_tolerance:.3e})."
        )
    diagnostics = {
        **_tilting_diagnostics(fit_ps, d, odds),
        "ipt_dript_nested_basis": bool(nested_or_basis),
        "ipt_dript_nested_difference": float(nested_difference),
        "ipt_nested_or_balance_error": float(nested_basis_balance_error),
        "ipt_dript_identity_tolerance": float(identity_tolerance),
        "ipt_retained_columns": tuple(fit_ps.column_names),
        "ipt_dropped_columns": tuple(fit_ps.dropped_columns),
        "or_retained_columns": tuple(fit_or.column_names),
        "or_dropped_columns": tuple(fit_or.dropped_columns),
        "or_regression": outcome_regression,
        "tilting_or_weighted_condition": fit_or.weighted_design_condition,
        "tilting_or_min_relative_scale": fit_or.weighted_design_min_relative_scale,
        "tilting_or_solver": "weighted_centered_qr" if weighted_or else "ordinary_least_squares",
        **_tilting_support_diagnostics(local_sample, time, ps_controls, d == 1, cluster_ids, adjusted_odds),
        **_overlap_diagnostics(d, e_hat, adjusted_odds),
    }
    n_target = local_sample[time].nunique() + 1 if dr_normalization == "cohort" else 2
    n_params = int(len(beta_hat) + len(gamma_hat) + n_target)

    result = {
        "estimate": tau_hat, "se": np.nan,
        "n_moment_parameters": n_params,
        "n_inference_rows": int(len(local_sample)),
        "n_inference_clusters": int(local_sample[unit].nunique()),
        **diagnostics,
    }
    if not compute_influence:
        return result
    if dr_normalization == "cohort":
        return _cohort_score_inference(
            result, local_sample, unit, panel_unit, time, d, resid, odds, fit_ps,
            fit_or=fit_or, weighted_or=weighted_or, balance_penalty=balance_penalty,
        )
    # The covariance needs variation among independent clusters on each
    # side. A secondary odds mass below machine precision cannot supply it.
    if diagnostics["tilting_treated_cluster_count"] < 2:
        result["inference_unavailable_reason"] = "insufficient_treated_clusters"
        return result
    if (
        diagnostics["tilting_control_cluster_count"] < 2
        or 1.0 + diagnostics["tilting_other_control_cluster_mass_relative"] == 1.0
    ):
        result["inference_unavailable_reason"] = "insufficient_effective_control_clusters"
        return result

    # Freeze the invertible OR coordinate change when differentiating. Its
    # sample variation multiplies a zero mean OR score at the fitted root.
    Z = fit_or.moment_exog if weighted_or else z_all
    beta = fit_or.moment_params if weighted_or else beta_hat
    theta_hat = np.r_[beta, gamma_hat, mu1_hat, mu0_hat]
    n = len(local_sample)
    pb, pg = Z.shape[1], X.shape[1]
    gamma_slice = slice(pb, pb + pg)
    control_odds = (1.0 - d) * odds
    analytic_jacobian = np.zeros((n_params, n_params))
    or_weight = control_odds if weighted_or else (1.0 - d)
    analytic_jacobian[:pb, :pb] = -(Z.T @ (or_weight[:, None] * Z)) / n
    if weighted_or:
        analytic_jacobian[:pb, gamma_slice] = Z.T @ ((control_odds * resid)[:, None] * X) / n
    analytic_jacobian[gamma_slice, gamma_slice] = -(X.T @ (control_odds[:, None] * X)) / n
    analytic_jacobian[-2, :pb] = -(d @ Z) / n
    analytic_jacobian[-2, -2] = -d.mean()
    analytic_jacobian[-1, :pb] = -(control_odds @ Z) / n
    analytic_jacobian[-1, gamma_slice] = (control_odds * (resid - mu0_hat)) @ X / n
    analytic_jacobian[-1, -1] = -control_odds.mean()
    if balance_penalty > 0.0:
        penalty_diagonal = np.asarray(fit_ps.penalty_diagonal, dtype=float)
        analytic_jacobian[gamma_slice, gamma_slice] -= balance_penalty * np.diag(penalty_diagonal)
        centered_square = (X - X.mean(axis=0)) ** 2
        # Preserve the fitted moment while carrying the influence of the
        # empirical variance on the penalized covariate columns.
        penalty_rows = penalty_diagonal + (
            centered_square - centered_square.mean(axis=0)
        ) * (penalty_diagonal > 0.0)

    def moments_obs(theta):
        beta, gamma = theta[:pb], theta[pb:pb + pg]
        mu1, mu0 = theta[pb + pg], theta[pb + pg + 1]
        resid_theta = y - Z @ beta
        odds_theta = _safe_exp(X @ gamma)
        or_weight = odds_theta if weighted_or else 1.0
        m_beta = (((1.0 - d) * or_weight)[:, None]) * Z * resid_theta[:, None]

        # IPT propensity-score moment.
        m_gamma = X * (d - (1.0 - d) * odds_theta)[:, None]
        if balance_penalty > 0.0:
            m_gamma = m_gamma - balance_penalty * penalty_rows * gamma
        m_mu1 = (d * (resid_theta - mu1))[:, None]
        m_mu0 = ((1.0 - d) * odds_theta * (resid_theta - mu0))[:, None]
        return np.column_stack([m_beta, m_gamma, m_mu1, m_mu0])

    def target_grad(theta):
        g = np.zeros_like(theta)
        g[-2] = 1.0
        g[-1] = -1.0
        return g

    try:
        infl = stacked_influence(
            theta_hat, moments_obs, cluster_ids, target_grad=target_grad,
            unit_ids=unit_ids, analytic_jacobian=analytic_jacobian,
        )
    except (JacobianError, np.linalg.LinAlgError) as error:
        result.update(
            inference_unavailable_reason="tilting_jacobian_unavailable",
            sandwich_jacobian_failure=str(error),
            **{f"sandwich_{key}": value for key, value in getattr(error, "diagnostics", {}).items()},
        )
        return result
    psi = infl["psi"].reshape(-1)
    se = se_from_influence(psi)
    if not np.isfinite(se) or se == 0.0:
        result.update(
            inference_unavailable_reason="degenerate_tilting_influence",
            **_sandwich_diagnostics(infl),
        )
        return result
    return {
        **result,
        "se": se,
        "psi_by_cluster": pd.Series(
            psi, index=pd.Index(infl["cluster_labels"]), dtype=float
        ),
        "psi_by_unit": pd.Series(
            infl["psi_by_unit"].reshape(-1),
            index=pd.Index(infl["unit_labels"]), dtype=float,
        ),
        **_sandwich_diagnostics(infl),
    }


def _crossfit_design(
    training_sample: pd.DataFrame,
    evaluation_sample: pd.DataFrame,
    *,
    response: str,
    time: str,
    controls: List[str],
    reference_mask: Optional[np.ndarray] = None,
    add_time_fe: bool = True,
    time_varying_slopes: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[str, ...], Tuple[str, ...]]:
    """Build one fold's nuisance design using training data only."""
    formula = _build_formula(
        response,
        time,
        controls,
        add_time_fe=add_time_fe,
        time_varying_slopes=time_varying_slopes,
    )
    y_train_frame, X_train_frame = patsy.dmatrices(
        formula, training_sample, return_type="dataframe"
    )
    X_train_full = np.asarray(X_train_frame, dtype=float)
    reference = (
        X_train_full
        if reference_mask is None
        else X_train_full[np.asarray(reference_mask, dtype=bool)]
    )
    X_train, retained, dropped, indices = _full_rank_columns(
        X_train_full,
        X_train_frame.columns,
        reference_matrix=reference,
    )
    try:
        X_evaluation_full = np.asarray(
            patsy.build_design_matrices(
                [X_train_frame.design_info],
                evaluation_sample,
                return_type="dataframe",
            )[0],
            dtype=float,
        )
    except Exception as exc:
        raise NuisanceConvergenceError(
            "A held-out fold contains a nuisance-design level absent from "
            "its training complement. Reduce the number of folds or use a "
            "learner/preprocessing specification with valid out-of-fold "
            "support."
        ) from exc
    return (
        np.asarray(y_train_frame, dtype=float).reshape(-1),
        X_train,
        X_evaluation_full[:, indices],
        retained,
        dropped,
    )


def _select_crossfit_candidate(
    training_sample: pd.DataFrame,
    *,
    unit: str,
    time: str,
    controls: List[str],
    candidates,
    n_folds: int,
    seed: Optional[int],
    role: str,
    add_time_fe: bool = True,
    time_varying_slopes: bool = False,
    pscore_trim: Optional[float] = None,
    fold_partition: Optional[tuple] = None,
    restrict_validation_dates: bool = False,
) -> tuple:
    """Tune one nuisance using only rows from the outer training complement."""
    if role not in {"propensity", "outcome"}:
        raise ValueError("Nested cross-fit role must be 'propensity' or 'outcome'.")
    candidates = nuisance_candidates(candidates, role=role)
    if candidates is None:
        raise ValueError(f"Inner {role} CV requires named candidates.")
    if fold_partition is None:
        fold_partition = assign_inner_member_folds(
            training_sample[unit], training_sample["D_local"], n_folds, seed
        )
    mapping, assignment = fold_partition
    folds = training_sample[unit].map(mapping)
    if folds.isna().any():
        raise NuisanceConvergenceError(f"Inner {role} CV has missing cluster labels.")
    response = "D_local" if role == "propensity" else "outcome_local"
    losses = dict.fromkeys(candidates, 0.0)
    failures = {}
    fold_details = []
    scored_rows = scored_events = usable = 0
    eps = np.finfo(float).eps
    for fold in range(n_folds):
        train = training_sample.loc[folds.ne(fold)]
        held = training_sample.loc[folds.eq(fold)]
        if role == "outcome":
            train = train.loc[train["D_local"].eq(0)]
            held = held.loc[held["D_local"].eq(0)]
        available = len(held)
        # An unrestricted year effect is only estimable in represented years.
        # Use the same evaluation rows for every candidate in the role.
        if add_time_fe or restrict_validation_dates:
            held = held.loc[held[time].isin(train[time])]
        support = {
            "fold": fold,
            "training_clusters": int(train[unit].nunique()),
            "training_rows": len(train),
            "training_events": int(train["D_local"].sum()),
            "available_validation_rows": available,
            "missing_training_year_rows": available - len(held),
            "scored_rows": 0,
            "scored_events": 0,
        }
        if train.empty or (role == "propensity" and train["D_local"].nunique() != 2):
            fold_details.append(dict(support, status="insufficient_training_arms"))
            continue
        if held.empty:
            fold_details.append(dict(support, status="no_validation_rows_on_training_dates"))
            continue
        y_train, features_train, features_held, _, _ = _crossfit_design(
            train, held, response=response, time=time, controls=controls,
            add_time_fe=add_time_fe,
            time_varying_slopes=time_varying_slopes,
        )
        actual = held[response].to_numpy(dtype=float)
        n_events = int(held["D_local"].sum())
        scored_rows += len(held)
        scored_events += n_events
        usable += 1
        fold_details.append(dict(support, status="scored", scored_rows=len(held),
                                 scored_events=n_events))
        for name, template in candidates.items():
            if name in failures:
                continue
            try:
                model = fresh_learner(template, role=role, fold=fold)
                model.fit(features_train, y_train)
                if role == "propensity":
                    predicted = classifier_probability(model, features_held, fold=fold)
                    if pscore_trim is None and np.any(predicted >= 1.0):
                        raise NuisanceConvergenceError("Propensity reaches one in inner CV.")
                    bound = pscore_trim if pscore_trim is not None else eps
                    predicted = np.clip(predicted, bound, 1.0 - bound)
                    loss = -np.log(np.where(actual == 1.0, predicted, 1.0 - predicted)).sum()
                else:
                    predicted = regression_prediction(model, features_held, fold=fold)
                    loss = np.square(actual - predicted).sum()
                if not np.isfinite(loss):
                    raise NuisanceConvergenceError("Inner validation loss is nonfinite.")
                losses[name] += float(loss)
            except Exception as exc:  # record failures of foreign learners
                losses[name] = np.inf
                failures[name] = f"{type(exc).__name__}: {exc}"
    if usable < 2 or (role == "propensity" and not 0 < scored_events < scored_rows):
        raise NuisanceConvergenceError(
            f"Inner {role} CV lacks usable rows or treatment arms "
            f"({usable}/{n_folds} usable folds, {scored_events} events and "
            f"{scored_rows - scored_events} controls scored)."
        )
    name = min(losses, key=losses.get)
    if not np.isfinite(losses[name]):
        raise NuisanceConvergenceError(f"All inner {role} CV candidates failed: {failures}.")
    audit = {
        "selected": name,
        "criterion": "log_loss" if role == "propensity" else "control_mse",
        "n_usable_folds": usable,
        "losses": {key: value / scored_rows for key, value in losses.items()},
        "candidate_failures": failures,
        "fold_assignment": assignment,
        "folds": tuple(fold_details),
        "scored_rows": scored_rows,
        "available_validation_rows": sum(d["available_validation_rows"] for d in fold_details),
        "scored_events": scored_events,
    }
    return candidates[name], audit


_CROSSFIT_PROPENSITY_BASES = {
    "pooled": (False, False),
    "cohort_fe": (True, False),
    "cohort_interacted": (True, True),
}


def _select_crossfit_propensity_basis(
    train: pd.DataFrame,
    held_out: pd.DataFrame,
    *,
    unit: str,
    time: str,
    controls: List[str],
    candidates,
    n_folds: int,
    seed: Optional[int],
    pscore_trim: Optional[float],
) -> tuple:
    """Compare propensity learners and bases on common inner validation rows."""
    fold_partition = assign_inner_member_folds(
        train[unit], train["D_local"], n_folds, seed
    )
    # Cohort indicators require the outer prediction dates to be represented
    # in training. This checks design labels without inspecting held-out D or Y.
    represented = held_out[time].isin(train[time]).all()
    fits = {}
    audits = {}
    failures = {}
    for name, (with_fe, with_interactions) in _CROSSFIT_PROPENSITY_BASES.items():
        if with_fe and not represented:
            failures[name] = "An outer evaluation cohort is absent from outer training."
            continue
        try:
            fits[name], audits[name] = _select_crossfit_candidate(
                train, unit=unit, time=time, controls=controls, candidates=candidates,
                n_folds=n_folds, seed=seed, role="propensity",
                add_time_fe=with_fe, time_varying_slopes=with_interactions,
                pscore_trim=pscore_trim, fold_partition=fold_partition,
                restrict_validation_dates=represented,
            )
        except NuisanceConvergenceError as exc:
            failures[name] = str(exc)
    if not fits:
        raise NuisanceConvergenceError(
            f"All adaptive inner propensity specifications failed: {failures}."
        )

    # The common folds and date restriction imply identical validation rows.
    # Check the realized fold summaries before ranking the alternatives.
    compared_folds = [audit["folds"] for audit in audits.values()]
    if any(folds != compared_folds[0] for folds in compared_folds[1:]):
        raise RuntimeError("Adaptive propensity bases used different inner validation rows.")
    losses = {name: audit["losses"][audit["selected"]] for name, audit in audits.items()}
    selected_basis = min(losses, key=losses.get)
    selected = audits[selected_basis]
    return (
        fits[selected_basis],
        _CROSSFIT_PROPENSITY_BASES[selected_basis],
        {
            **selected,
            "selected_basis": selected_basis,
            "losses_by_basis": losses,
            "basis_diagnostics": audits,
            "basis_failures": failures,
        },
    )


def _compute_dr_crossfit(
    local_sample: pd.DataFrame,
    unit: str,
    time: str,
    ps_controls: List[str],
    or_controls: List[str],
    *,
    fold_column: str,
    n_folds: int,
    ps_learner,
    or_learner,
    pscore_trim: Optional[float],
    compute_influence: bool,
    ps_with_time_fe: bool = True,
    ps_time_varying_slopes: bool = False,
    or_time_varying_slopes: bool = False,
    panel_unit: Optional[str] = None,
    ps_candidates=None,
    or_candidates=None,
    inner_cv_folds: int = 3,
    inner_cv_seed: Optional[int] = None,
    adaptive_propensity: bool = False,
    dr_normalization: str = "global",
    cohort_share_inference: str = "estimated",
) -> dict:
    """Cross-fitted DR score on one pooled local-horizon stack.

    Each held-out prediction is produced by a learner fitted on other
    physical units (or other declared inference clusters). Covariance first
    sums all dependent local-row contributions within ``unit``.
    """
    if fold_column not in local_sample:
        raise RuntimeError("The common cross-fit allocation is missing.")
    if dr_normalization == "cohort":
        sample = local_sample.sort_values(
            [time, "D_local", panel_unit or unit], ascending=[True, False, True],
            kind="stable", ignore_index=True,
        )
    else:
        sample = local_sample.reset_index(drop=True).copy()
    y = sample["outcome_local"].to_numpy(dtype=float)
    d = sample["D_local"].to_numpy(dtype=float)
    folds = sample[fold_column].to_numpy(dtype=int)
    n = len(sample)
    if n == 0 or not np.any(d == 1.0) or not np.any(d == 0.0):
        raise NuisanceConvergenceError(
            "DR cross-fitting requires event and clean-control rows."
        )

    p_oof = np.full(n, np.nan, dtype=float)
    m_oof = np.full(n, np.nan, dtype=float)
    ps_losses: list[float] = []
    or_losses: list[float] = []
    fold_counts: list[dict] = []
    ps_retained: dict[int, Tuple[str, ...]] = {}
    ps_dropped: dict[int, Tuple[str, ...]] = {}
    or_retained: dict[int, Tuple[str, ...]] = {}
    or_dropped: dict[int, Tuple[str, ...]] = {}
    inner_cv = {"propensity": {}, "outcome": {}}
    or_outer_year_support = {}

    for fold in range(int(n_folds)):
        evaluation = folds == fold
        if not np.any(evaluation):
            continue
        training = ~evaluation
        train = sample.loc[training].copy()
        held_out = sample.loc[evaluation].copy()
        d_train = train["D_local"].to_numpy(dtype=float)
        if train.empty or not np.any(d_train == 1.0) or not np.any(d_train == 0.0):
            raise NuisanceConvergenceError(
                f"Cross-fit fold {fold} has a degenerate training complement: "
                "both event and clean-control rows are required. Reduce "
                "cross_fit_folds or reconsider the support specification."
            )

        fold_seed = None if inner_cv_seed is None else inner_cv_seed + fold
        ps_template = ps_learner
        ps_fold_fe = ps_with_time_fe
        ps_fold_interactions = ps_time_varying_slopes
        if adaptive_propensity:
            ps_template, ps_basis, inner_cv["propensity"][fold] = _select_crossfit_propensity_basis(
                train, held_out, unit=unit, time=time, controls=ps_controls,
                candidates=ps_candidates, n_folds=inner_cv_folds, seed=fold_seed,
                pscore_trim=pscore_trim,
            )
            ps_fold_fe, ps_fold_interactions = ps_basis
        elif ps_candidates is not None:
            ps_template, inner_cv["propensity"][fold] = _select_crossfit_candidate(
                train, unit=unit, time=time, controls=ps_controls, candidates=ps_candidates,
                n_folds=inner_cv_folds, seed=fold_seed, role="propensity", pscore_trim=pscore_trim,
                add_time_fe=ps_with_time_fe, time_varying_slopes=ps_time_varying_slopes,
            )
        or_template = or_learner
        if or_candidates is not None:
            year_supported = held_out[time].isin(train.loc[d_train == 0.0, time])
            outside = held_out.loc[~year_supported, "D_local"]
            outside_events = int(outside.sum())
            or_outer_year_support[fold] = {
                "held_out_events_without_training_controls": outside_events,
                "held_out_controls_without_training_controls": len(outside) - outside_events,
            }
            if outside_events:
                raise NuisanceConvergenceError(
                    f"Tuned outcome in outer fold {fold}: {outside_events} held-out "
                    "entrants lack controls in the same training calendar year."
                )
            or_template, inner_cv["outcome"][fold] = _select_crossfit_candidate(
                train, unit=unit, time=time, controls=or_controls, candidates=or_candidates,
                n_folds=inner_cv_folds, seed=fold_seed, role="outcome",
                time_varying_slopes=or_time_varying_slopes,
            )

        _, X_ps_train, X_ps_eval, retained, dropped = _crossfit_design(
            train,
            held_out,
            response="D_local",
            time=time,
            controls=ps_controls,
            add_time_fe=ps_fold_fe,
            time_varying_slopes=ps_fold_interactions,
        )
        ps_retained[fold], ps_dropped[fold] = retained, dropped
        ps_model = fresh_learner(ps_template, role="propensity", fold=fold)
        try:
            ps_model.fit(X_ps_train, d_train)
            p_fold = classifier_probability(ps_model, X_ps_eval, fold=fold)
        except (TypeError, NuisanceConvergenceError):
            raise
        except Exception as exc:
            raise NuisanceConvergenceError(
                f"The propensity learner failed in cross-fit fold {fold} "
                f"({type(exc).__name__})."
            ) from exc

        control_train = d_train == 0.0
        y_or_train, X_or_train_all, X_or_eval, retained, dropped = _crossfit_design(
            train,
            held_out,
            response="outcome_local",
            time=time,
            controls=or_controls,
            reference_mask=control_train,
            time_varying_slopes=or_time_varying_slopes,
        )
        or_retained[fold], or_dropped[fold] = retained, dropped
        or_model = fresh_learner(or_template, role="outcome", fold=fold)
        try:
            or_model.fit(
                X_or_train_all[control_train], y_or_train[control_train]
            )
            m_fold = regression_prediction(or_model, X_or_eval, fold=fold)
        except (TypeError, NuisanceConvergenceError):
            raise
        except Exception as exc:
            raise NuisanceConvergenceError(
                f"The outcome learner failed in cross-fit fold {fold} "
                f"({type(exc).__name__})."
            ) from exc

        p_oof[evaluation] = p_fold
        m_oof[evaluation] = m_fold
        d_eval = d[evaluation]
        y_eval = y[evaluation]
        eps = np.finfo(float).eps
        p_loss = np.clip(p_fold, eps, 1.0 - eps)
        ps_losses.append(float(np.mean(
            -(d_eval * np.log(p_loss) + (1.0 - d_eval) * np.log(1.0 - p_loss))
        )))
        control_eval = d_eval == 0.0
        or_losses.append(
            float(np.mean((y_eval[control_eval] - m_fold[control_eval]) ** 2))
            if np.any(control_eval) else np.nan
        )
        fold_counts.append({
            "fold": int(fold),
            "n_training_rows": int(training.sum()),
            "n_training_event_rows": int((d_train == 1.0).sum()),
            "n_training_control_rows": int((d_train == 0.0).sum()),
            "n_evaluation_rows": int(evaluation.sum()),
        })

    if not np.all(np.isfinite(p_oof)) or not np.all(np.isfinite(m_oof)):
        raise NuisanceConvergenceError(
            "Cross-fitting did not produce a finite out-of-fold prediction "
            "for every supported local row."
        )
    raw_p = p_oof.copy()
    if pscore_trim is not None:
        p_oof = np.clip(p_oof, pscore_trim, 1.0 - pscore_trim)
    n_clipped = int(np.sum(raw_p != p_oof))
    if np.any(p_oof < 0.0) or np.any(p_oof >= 1.0):
        raise NuisanceConvergenceError(
            "Out-of-fold propensity predictions must satisfy 0 <= p < 1. "
            "Specify an explicit pscore_trim sensitivity value when the "
            "chosen classifier reaches a probability boundary."
        )

    odds = p_oof / (1.0 - p_oof)
    residual = y - m_oof
    n_moments = 1
    if dr_normalization == "cohort":
        estimate, row_influence, n_moments, cohort_details = _crossfit_cohort_score(
            sample, unit, time, d, residual, odds, cohort_share_inference,
        )
    else:
        event_count = float(d.sum())
        score_numerator = (d - (1.0 - d) * odds) * residual
        estimate = float(score_numerator.sum() / event_count)
        row_influence = (score_numerator - d * estimate) / event_count
    psi = pd.Series(row_influence).groupby(sample[unit], sort=False).sum()
    psi_unit = pd.Series(row_influence).groupby(
        sample[panel_unit or unit], sort=False
    ).sum()
    diagnostics = {
        "cross_fit_folds": int(n_folds),
        "cross_fit_active_folds": int(len(fold_counts)),
        "cross_fit_fold_counts": tuple(fold_counts),
        "ps_oof_log_loss": float(np.mean(ps_losses)),
        "or_oof_control_mse": float(np.nanmean(or_losses)),
        "pscore_trim": pscore_trim,
        "pscore_n_clipped": n_clipped,
        "propensity_min_raw": float(np.min(raw_p)),
        "propensity_max_raw": float(np.max(raw_p)),
        "propensity_min": float(np.min(p_oof)),
        "propensity_max": float(np.max(p_oof)),
        "ps_retained_columns_by_fold": ps_retained,
        "ps_dropped_columns_by_fold": ps_dropped,
        "ps_dropped_columns": tuple(sorted(set().union(*ps_dropped.values()))),
        "or_retained_columns_by_fold": or_retained,
        "or_dropped_columns_by_fold": or_dropped,
        "or_dropped_columns": tuple(sorted(set().union(*or_dropped.values()))),
        "cross_fit_score": "chang_panel_case_1",
        "cross_fit_normalization": "eligible_event_rows",
    }
    if dr_normalization == "cohort":
        diagnostics.update({
            "cross_fit_score": "cohort_normalized_dr",
            "cross_fit_normalization": "cohort_control_odds",
            "cross_fit_cohort_share_inference": cohort_share_inference,
            "cross_fit_cohort_diagnostics": cohort_details,
        })
    if ps_candidates is not None or or_candidates is not None:
        diagnostics["cross_fit_inner_cv_by_fold"] = inner_cv
    if or_candidates is not None:
        diagnostics["or_outer_year_support_by_fold"] = or_outer_year_support
    result = {
        "estimate": estimate,
        "se": se_from_influence(psi.to_numpy()) if compute_influence else np.nan,
        "n_moment_parameters": n_moments,
        "n_inference_rows": int(n),
        "n_inference_clusters": int(sample[unit].nunique()),
        **diagnostics,
    }
    if compute_influence:
        result["psi_by_cluster"] = psi.astype(float)
        result["psi_by_unit"] = psi_unit.astype(float)
    return result


# ---------------------------------------------------------------------------
# Main estimator class
# ---------------------------------------------------------------------------

class DRLPDID:
    """Estimate a formally defined DR-LP-DiD event-study path.

    ``estimation_method`` selects ``'ra'``, ``'ipw'``, ``'ipt'``,
    ``'dr-ipw'``, ``'dr-ipt'``, ``'ab-ipt'``, ``'dr-ab-ipt'``, or
    ``'dr-crossfit'`` on one common horizon-specific stack.  Approximate
    balance requires either an explicit positive ``balance_penalty`` or a
    certified deterministic ``balance_penalty_rate``. The ``'dr-ipt'`` and
    ``'dr-ab-ipt'`` methods default to ``outcome_regression='wls'`` with
    their own fitted odds. Pass ``outcome_regression='ols'`` for an
    unweighted clean-control regression. Cross-fitting accepts
    one learner template or a named set of candidates per nuisance. The
    candidates are compared by grouped inner CV inside each outer fit.

    Parametric propensity methods default to ``propensity_score="cohort_interacted"``.
    Use ``"cohort_fe"`` for cohort intercepts with common slopes or
    ``"pooled"`` for a single intercept and common slopes. Their default
    ``dr_normalization="cohort"`` normalizes control weights by entry date.
    The augmented parametric methods also default to cohort-interacted
    outcome slopes. Other outcome slope choices remain independent of
    the propensity specification.
    Cross-fitting accepts the same propensity basis choices, defaults to
    "cohort_fe", and uses the Chang score with global normalization by default.
    Set ``propensity_score="adaptive"`` with named propensity candidates to
    select the basis and learner inside each outer cluster fold.
    Set ``dr_normalization="cohort"`` for the within-cohort DR contrast.
    Its inference includes estimated entrant shares by default, or conditions
    on the observed shares with ``cohort_share_inference="fixed"``.
    ``pre_window`` and ``post_window`` follow the public ``diff-diff`` LP-DiD
    convention and default to 2 and 0. Passing both as ``None`` evaluates the
    largest data-supported event-time grid. ``horizons=(min_h, max_h)``
    remains as an explicit compatibility alias for older notebooks.
    For non-absorbing paths, ``non_absorbing`` is ``'first_entry'`` or
    ``'effect_stabilization'``.

    ``inference='cluster'`` reports the stacked M-estimation cluster sandwich;
    ``'multiplier'`` additionally reports simultaneous sup-t bands; and
    ``'cluster_bootstrap'`` fully re-estimates paired cluster samples.
    ``horizon_failure_policy='error'`` fails closed; the explicit
    ``'continue'`` option records a failed horizon as NaN and attempts later
    horizons without redefining scalar summaries over an incomplete window.
    """

    def __init__(
        self,
        estimation_method: str = "dr-ipt",
        pre_window: Optional[int] = 2,
        post_window: Optional[Union[int, Tuple[int, int]]] = 0,
        control_group: str = "clean",
        alpha: float = 0.05,
        cluster: Optional[str] = None,
        rank_deficient_action: str = "warn",
        non_absorbing: Optional[str] = None,
        stabilization_window: Optional[int] = None,
        switch_in: str = "sustained",
        control_pool: str = "stabilized_all",
        control_window: str = "horizon",
        df_convention: str = "cluster",
        *,
        inference: str = "cluster",
        small_sample_correction: str = "cr1",
        bootstrap_weights: str = "rademacher",
        n_bootstrap: int = 999,
        min_bootstrap_success: float = 0.90,
        seed: Optional[int] = None,
        propensity_score: Optional[str] = None,
        dr_normalization: Optional[str] = None,
        cohort_share_inference: Optional[str] = None,
        or_slope_structure: Optional[str] = None,
        history_policy: str = "diff_diff",
        left_censoring: str = "keep_as_control_after_L",
        or_training_support: str = "method_default",
        unsupported_event_policy: str = "drop",
        horizon_failure_policy: str = "error",
        balance_penalty: Optional[float] = None,
        balance_penalty_rate: Optional[Tuple[float, float]] = None,
        outcome_regression: Optional[str] = None,
        cross_fit_folds: int = 5,
        cross_fit_seed: Optional[int] = None,
        ps_learner=None,
        or_learner=None,
        ps_candidates=None,
        or_candidates=None,
        inner_cv_folds: int = 3,
        pscore_trim: Optional[float] = None,
        pre_aggregation=None,
        post_aggregation=None,
        # Explicit legacy spellings retained for reproducibility of notebooks
        # created before the literature-standard public surface.
        design: Optional[str] = None,
        horizons: Optional[Tuple[int, int]] = None,
        aggregate_window: Optional[Tuple[int, int]] = None,
        outcome_change_lags: int = 0,
    ) -> None:
        """Create a semiparametric DR-LP-DiD estimator.

        The public design vocabulary follows ``LPDID``. There is deliberately
        no ``reweight`` flag: every method targets the eligible-entry ATT on
        the supported semiparametric stack, while ``estimation_method`` selects
        the nuisance-score construction.
        """
        methods = {
            "ra": ("ra", None),
            "ipw": ("ipw", "generic"),
            "ipt": ("ipw", "improved"),
            "ab-ipt": ("ipw", "approximate"),
            "dr-ipw": ("dr", "generic"),
            "dr-ipt": ("dr", "improved"),
            "dr-ab-ipt": ("dr", "approximate"),
            "dr-crossfit": ("crossfit", "crossfit"),
        }
        em = str(estimation_method).lower().replace("_", "-").replace(" ", "")
        if em not in methods:
            raise ValueError(
                "estimation_method must be one of "
                "{'ra','ipw','ipt','ab-ipt','dr-ipw','dr-ipt',"
                "'dr-ab-ipt','dr-crossfit'}."
            )
        self.estimation_method = em
        self._family, self._ps_method = methods[em]
        parametric_propensity = self._family in {"ipw", "dr"}
        crossfit_method = self._family == "crossfit"
        if not (parametric_propensity or crossfit_method) and dr_normalization is not None:
            raise ValueError(
                "dr_normalization is available only for propensity-based methods."
            )
        self.propensity_score = None
        self.dr_normalization = None
        self.cohort_share_inference = None
        if parametric_propensity or crossfit_method:
            default_propensity = "cohort_interacted" if parametric_propensity else "cohort_fe"
            self.propensity_score = (
                default_propensity if propensity_score is None else str(propensity_score).strip().lower()
            )
            bases = {"cohort_interacted", "cohort_fe", "pooled"}
            if crossfit_method:
                bases.add("adaptive")
            if self.propensity_score not in bases:
                raise ValueError(
                    f"propensity_score must be one of {sorted(bases)} for {em!r}."
                )
        elif propensity_score is not None:
            raise ValueError("propensity_score is available only for propensity-based methods.")
        if parametric_propensity or crossfit_method:
            default_normalization = "cohort" if parametric_propensity else "global"
            self.dr_normalization = (
                default_normalization if dr_normalization is None else str(dr_normalization).strip().lower()
            )
            if self.dr_normalization not in {"cohort", "global"}:
                raise ValueError("dr_normalization must be 'cohort' or 'global'.")
        if crossfit_method and self.dr_normalization == "cohort":
            self.cohort_share_inference = (
                "estimated" if cohort_share_inference is None else str(cohort_share_inference).strip().lower()
            )
            if self.cohort_share_inference not in {"estimated", "fixed"}:
                raise ValueError("cohort_share_inference must be 'estimated' or 'fixed'.")
        elif cohort_share_inference is not None:
            raise ValueError("cohort_share_inference requires DR-CrossFit with dr_normalization='cohort'.")
        self.outcome_regression = None
        if em in {"dr-ipt", "dr-ab-ipt"}:
            self.outcome_regression = (
                "wls" if outcome_regression is None else str(outcome_regression).strip().lower()
            )
            if self.outcome_regression not in {"wls", "ols"}:
                raise ValueError("outcome_regression must be 'wls' or 'ols'.")
        elif outcome_regression is not None:
            raise ValueError("outcome_regression is only available for 'dr-ipt' and 'dr-ab-ipt'.")
        approximate_method = self._ps_method == "approximate"
        if approximate_method:
            if balance_penalty is None and balance_penalty_rate is None:
                raise ValueError(
                    "estimation_method='ab-ipt' or 'dr-ab-ipt' requires an "
                    "explicit positive balance_penalty or the deterministic "
                    "schedule balance_penalty_rate=(constant, exponent)."
                )
            if balance_penalty is not None and balance_penalty_rate is not None:
                raise ValueError(
                    "Specify exactly one of balance_penalty and "
                    "balance_penalty_rate for approximate-balancing methods."
                )
            if balance_penalty is not None:
                self.balance_penalty = float(balance_penalty)
                if (
                    not np.isfinite(self.balance_penalty)
                    or self.balance_penalty <= 0.0
                ):
                    raise ValueError(
                        "balance_penalty must be a finite positive number for "
                        "approximate-balancing methods."
                    )
                self.balance_penalty_rate = None
                warnings.warn(
                    f"{em} uses a fixed balance penalty. Its inference is "
                    "conditional on that penalty and the usual propensity-"
                    "score route to double robustness is not claimed; use "
                    "balance_penalty_rate=(c, a) with a>0.5 for the certified "
                    "vanishing-penalty sequence.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                if (
                    not isinstance(balance_penalty_rate, (tuple, list))
                    or len(balance_penalty_rate) != 2
                ):
                    raise ValueError(
                        "balance_penalty_rate must be a length-2 tuple "
                        "(constant, exponent)."
                    )
                constant = float(balance_penalty_rate[0])
                exponent = float(balance_penalty_rate[1])
                if not np.isfinite(constant) or constant <= 0.0:
                    raise ValueError(
                        "The balance_penalty_rate constant must be finite and "
                        "strictly positive."
                    )
                if not np.isfinite(exponent) or exponent <= 0.5:
                    raise ValueError(
                        "The balance_penalty_rate exponent must be finite and "
                        "strictly greater than 0.5 for root-cluster inference."
                    )
                self.balance_penalty = 0.0
                self.balance_penalty_rate = (constant, exponent)
        else:
            if balance_penalty is not None or balance_penalty_rate is not None:
                raise ValueError(
                    "balance_penalty and balance_penalty_rate are only defined "
                    "for estimation_method='ab-ipt' or 'dr-ab-ipt'."
                )
            self.balance_penalty = 0.0
            self.balance_penalty_rate = None
        self.ps_candidates = None
        self.or_candidates = None
        self.inner_cv_folds = None
        if crossfit_method:
            if self.propensity_score == "adaptive" and ps_candidates is None:
                raise ValueError("propensity_score='adaptive' requires named ps_candidates.")
            if (ps_learner is None and ps_candidates is None) or (or_learner is None and or_candidates is None):
                raise ValueError(
                    "estimation_method='dr-crossfit' requires explicit "
                    "ps_learner and or_learner templates or candidate mappings "
                    "for the corresponding nuisance."
                )
            if ps_learner is not None and ps_candidates is not None:
                raise ValueError("Specify exactly one of ps_learner and ps_candidates.")
            if or_learner is not None and or_candidates is not None:
                raise ValueError("Specify exactly one of or_learner and or_candidates.")
            self.ps_candidates = nuisance_candidates(ps_candidates, role="propensity")
            self.or_candidates = nuisance_candidates(or_candidates, role="outcome")
            if isinstance(inner_cv_folds, bool) or not isinstance(inner_cv_folds, Integral) or inner_cv_folds < 2:
                raise ValueError("inner_cv_folds must be an integer of at least 2.")
            if self.ps_candidates is not None or self.or_candidates is not None:
                self.inner_cv_folds = int(inner_cv_folds)
            elif inner_cv_folds != 3:
                raise ValueError("inner_cv_folds is only defined when using candidate mappings.")
            if isinstance(cross_fit_folds, bool) or int(cross_fit_folds) != cross_fit_folds:
                raise ValueError("cross_fit_folds must be an integer of at least 2.")
            self.cross_fit_folds = int(cross_fit_folds)
            if self.cross_fit_folds < 2:
                raise ValueError("cross_fit_folds must be an integer of at least 2.")
            if cross_fit_seed is None:
                raise ValueError(
                    "estimation_method='dr-crossfit' requires an explicit "
                    "integer cross_fit_seed for reproducibility."
                )
            if isinstance(cross_fit_seed, bool) or int(cross_fit_seed) != cross_fit_seed:
                raise ValueError("cross_fit_seed must be an integer.")
            self.cross_fit_seed = int(cross_fit_seed)
            self.ps_learner = ps_learner
            self.or_learner = or_learner
            if pscore_trim is None:
                self.pscore_trim = None
            else:
                self.pscore_trim = float(pscore_trim)
                if (
                    not np.isfinite(self.pscore_trim)
                    or not 0.0 < self.pscore_trim < 0.5
                ):
                    raise ValueError("pscore_trim must lie strictly between 0 and 0.5.")
        else:
            if ps_learner is not None or or_learner is not None or pscore_trim is not None:
                raise ValueError(
                    "ps_learner, or_learner, and pscore_trim are only defined "
                    "for estimation_method='dr-crossfit'."
                )
            if ps_candidates is not None or or_candidates is not None or inner_cv_folds != 3:
                raise ValueError(
                    "ps_candidates, or_candidates, and inner_cv_folds are only defined "
                    "for estimation_method='dr-crossfit'."
                )
            if cross_fit_folds != 5 or cross_fit_seed is not None:
                raise ValueError(
                    "cross_fit_folds and cross_fit_seed are only defined for "
                    "estimation_method='dr-crossfit'."
                )
            self.cross_fit_folds = 5
            self.cross_fit_seed = None
            self.ps_learner = None
            self.or_learner = None
            self.pscore_trim = None
        requested_or_support = str(or_training_support).lower()
        if requested_or_support not in {
            "method_default", "event_dates", "all_clean_controls"
        }:
            raise ValueError(
                "or_training_support must be 'method_default', "
                "'event_dates', or 'all_clean_controls'."
            )
        if requested_or_support == "method_default":
            # Dube-style RA learns common slopes from every eligible clean
            # control. Propensity-based methods remain on the formal local
            # event-date stack because the PS is undefined on control-only
            # calendar cells.
            requested_or_support = (
                "all_clean_controls" if self._family == "ra" else "event_dates"
            )
        if requested_or_support == "all_clean_controls" and self._family != "ra":
            raise NotImplementedError(
                "or_training_support='all_clean_controls' is currently "
                "certified only for estimation_method='ra'. DR-IPW and "
                "DR-IPT keep both nuisance scores on event dates until the "
                "auxiliary-OR influence function is separately certified."
            )
        self.or_training_support = requested_or_support
        self.unsupported_event_policy = str(unsupported_event_policy).lower()
        if self.unsupported_event_policy not in {"drop", "error"}:
            raise ValueError(
                "unsupported_event_policy must be 'drop' or 'error'."
            )
        self.horizon_failure_policy = str(horizon_failure_policy).lower()
        if self.horizon_failure_policy not in {"error", "continue"}:
            raise ValueError(
                "horizon_failure_policy must be 'error' or 'continue'."
            )
        self.dr_method = self._ps_method
        if rank_deficient_action not in {"warn", "error", "silent"}:
            raise ValueError(
                "rank_deficient_action must be 'warn', 'error', or 'silent'."
            )
        if df_convention != "cluster":
            raise NotImplementedError(
                "DRLPDID currently certifies df_convention='cluster' only."
            )
        self.rank_deficient_action = rank_deficient_action
        self.df_convention = df_convention

        legacy_design = None if design is None else str(design).lower()
        if legacy_design not in {None, "absorbing", "switching"}:
            raise ValueError("design must be 'absorbing' or 'switching'.")
        non_absorbing_mode = (
            None if non_absorbing is None else str(non_absorbing).lower()
        )
        if non_absorbing_mode not in {
            None, "first_entry", "effect_stabilization"
        }:
            raise ValueError(
                "non_absorbing must be None, 'first_entry', or "
                "'effect_stabilization'."
            )
        if legacy_design == "switching" and non_absorbing_mode is None:
            non_absorbing_mode = "effect_stabilization"
        if legacy_design == "absorbing" and non_absorbing_mode is not None:
            raise ValueError(
                "design='absorbing' conflicts with a non_absorbing mode."
            )
        self.non_absorbing = non_absorbing_mode
        self.design = "switching" if non_absorbing_mode is not None else "absorbing"

        requested_control = str(control_group).lower()
        if self.design == "absorbing":
            aliases = {"clean": "not_yet_treated", "not_yet_treated": "not_yet_treated",
                       "never_treated": "never_treated"}
            if requested_control not in aliases:
                raise ValueError(
                    "For absorbing treatment, control_group must be 'clean', "
                    "'not_yet_treated', or 'never_treated'."
                )
            self.clean_control = aliases[requested_control]
            if self.clean_control not in {"not_yet_treated", "never_treated"}:
                raise ValueError(
                    "For design='absorbing', control_group must be "
                    "'not_yet_treated' or 'never_treated'."
                )
            if stabilization_window is not None:
                raise ValueError(
                    "stabilization_window is only defined for design='switching'."
                )
            self.effect_stabilization = None
        else:
            if requested_control != "clean":
                raise ValueError(
                    "Non-absorbing designs use their formally defined clean "
                    "controls; set control_group='clean'."
                )
            if non_absorbing_mode == "effect_stabilization" and stabilization_window is None:
                raise ValueError(
                    "non_absorbing='effect_stabilization' requires "
                    "stabilization_window=L."
                )
            if non_absorbing_mode == "first_entry":
                if stabilization_window is not None:
                    raise ValueError(
                        "stabilization_window does not apply to "
                        "non_absorbing='first_entry'."
                    )
                self.clean_control = "first_entry"
                self.effect_stabilization = None
            else:
                if isinstance(stabilization_window, bool):
                    raise ValueError("stabilization_window must be a positive integer.")
                L = int(stabilization_window)
                if L != stabilization_window or L < 1:
                    raise ValueError("stabilization_window must be a positive integer.")
                self.clean_control = "stabilized"
                self.effect_stabilization = L
        self.control_group = requested_control
        self.switch_in = str(switch_in).lower()
        self.control_pool = str(control_pool).lower()
        self.control_window = str(control_window).lower()
        if self.switch_in not in {"sustained", "onset"}:
            raise ValueError("switch_in must be 'sustained' or 'onset'.")
        if self.control_pool not in {"stabilized_all", "untreated_only"}:
            raise ValueError(
                "control_pool must be 'stabilized_all' or 'untreated_only'."
            )
        if self.control_window not in {"horizon", "entry"}:
            raise ValueError("control_window must be 'horizon' or 'entry'.")
        if non_absorbing_mode != "effect_stabilization" and (
            self.switch_in != "sustained"
            or self.control_pool != "stabilized_all"
            or self.control_window != "horizon"
        ):
            raise ValueError(
                "switch_in, control_pool, and control_window are defined only "
                "for non_absorbing='effect_stabilization'."
            )
        self.cluster = cluster
        self.history_policy = str(history_policy).lower()
        if self.history_policy not in {"observed", "diff_diff"}:
            raise ValueError("history_policy must be 'observed' or 'diff_diff'.")
        self.left_censoring = str(left_censoring).lower()
        if self.left_censoring == "keep":
            self.left_censoring = "keep_as_control_after_l"
        if self.left_censoring not in {
            "error", "drop", "keep_as_control_after_l"
        }:
            raise ValueError(
                "left_censoring must be 'error', 'drop', or "
                "'keep_as_control_after_L'."
            )

        legacy_scalar_window = post_window if isinstance(post_window, tuple) else None
        if legacy_scalar_window is not None and aggregate_window is not None:
            raise ValueError(
                "Use aggregate_window or the legacy tuple-valued post_window, not both."
            )
        standard_window_defaults = pre_window == 2 and post_window == 0
        if horizons is not None and not (
            standard_window_defaults or isinstance(post_window, tuple)
        ):
            raise ValueError(
                "Use pre_window/post_window or the legacy horizons argument, not both."
            )
        if horizons is not None:
            try:
                raw_h_lo, raw_h_hi = horizons[0], horizons[1]
                h_lo, h_hi = int(raw_h_lo), int(raw_h_hi)
            except Exception as exc:
                raise ValueError("horizons must be a pair (min_h, max_h).") from exc
            if (
                isinstance(raw_h_lo, bool) or isinstance(raw_h_hi, bool)
                or h_lo != raw_h_lo or h_hi != raw_h_hi
            ):
                raise ValueError("horizons must contain two integers.")
            if h_lo > -1 or h_hi < 0 or h_hi < h_lo:
                raise ValueError(
                    "horizons must include the base h=-1 and at least h=0."
                )
            self.max_pre, self.max_post = abs(h_lo), h_hi
            self._automatic_aggregates = False
        else:
            def _window(value, name):
                if value is None:
                    return None
                if isinstance(value, bool) or int(value) != value or int(value) < 0:
                    raise ValueError(f"{name} must be a non-negative integer or None.")
                return int(value)
            self.max_pre = _window(pre_window, "pre_window")
            self.max_post = _window(
                None if legacy_scalar_window is not None else post_window,
                "post_window",
            )
            self._automatic_aggregates = True
        self.base_period = -1
        self.anticipation = 0

        requested_aggregate_window = aggregate_window or legacy_scalar_window
        if requested_aggregate_window is None:
            self.policy_window = None
        else:
            try:
                raw_lo, raw_hi = requested_aggregate_window[0], requested_aggregate_window[1]
                lo, hi = int(raw_lo), int(raw_hi)
            except Exception as exc:
                raise ValueError("aggregate_window must be a pair (lo, hi).") from exc
            if (
                isinstance(raw_lo, bool)
                or isinstance(raw_hi, bool)
                or lo != raw_lo
                or hi != raw_hi
            ):
                raise ValueError("aggregate_window must contain two integers.")
            if lo < 0 or hi < lo or (self.max_post is not None and hi > self.max_post):
                raise ValueError(
                    "aggregate_window must satisfy 0 <= lo <= hi <= post window."
                )
            self.policy_window = (lo, hi)

        default_or_slopes = "calendar_interacted" if self._family == "dr" else "common"
        self.or_slope_structure = (
            default_or_slopes if or_slope_structure is None else str(or_slope_structure).strip().lower()
        )
        if self.or_slope_structure not in {"common", "calendar_interacted"}:
            raise ValueError(
                "or_slope_structure must be 'common' or 'calendar_interacted'."
            )
        self.or_time_varying_slopes = (
            self.or_slope_structure == "calendar_interacted"
        )
        if self.policy_window is not None and post_aggregation is None:
            raise ValueError(
                "aggregate_window changes the scalar estimand; explicitly set "
                "post_aggregation='pooled', 'equal_horizon', "
                "'event_weighted', or 'all'."
            )
        self.pre_aggregations = normalize_aggregations(
            pre_aggregation,
            name="pre_aggregation",
            default=(("pooled",) if self._automatic_aggregates else ()),
        )
        self.post_aggregations = normalize_aggregations(
            post_aggregation,
            name="post_aggregation",
            default=(("pooled",) if self._automatic_aggregates else ()),
        )
        self.pre_aggregation = (
            self.pre_aggregations[0]
            if len(self.pre_aggregations) == 1 else (
                "all" if len(self.pre_aggregations) == 3 else self.pre_aggregations
            )
        )
        self.post_aggregation = (
            self.post_aggregations[0]
            if len(self.post_aggregations) == 1 else (
                "all" if len(self.post_aggregations) == 3 else self.post_aggregations
            )
        )
        self.small_sample_correction = str(small_sample_correction).lower()
        if self.small_sample_correction not in {"none", "cr1"}:
            raise ValueError("small_sample_correction must be 'none' or 'CR1'.")

        self.inference = str(inference).lower()
        if self.inference not in {"cluster", "multiplier", "cluster_bootstrap"}:
            raise ValueError(
                "inference must be 'cluster', 'multiplier', or "
                "'cluster_bootstrap'."
            )
        if self.inference == "cluster_bootstrap":
            if self.cohort_share_inference == "fixed":
                raise ValueError(
                    "Fixed cohort-share inference requires inference='cluster' or 'multiplier'."
                )
            if self.inner_cv_folds is not None:
                raise ValueError(
                    "Nested cross-fitting with candidate tuning requires inference='cluster' "
                    "or 'multiplier'. In the paired cluster_bootstrap, copies of a resampled "
                    "source cluster can enter different folds."
                )
            warnings.warn(
                "cluster_bootstrap is experimental in pydrlpdid. "
                "Use at least 999 replications for reported results and "
                "inspect bootstrap success diagnostics.",
                UserWarning,
                stacklevel=2,
            )
        if isinstance(n_bootstrap, bool) or int(n_bootstrap) != n_bootstrap:
            raise ValueError("n_bootstrap must be an integer.")
        self.n_bootstrap = int(n_bootstrap)
        if self.inference in {"multiplier", "cluster_bootstrap"} and self.n_bootstrap < 1:
            raise ValueError("n_bootstrap must be at least 1.")
        if self.inference in {"multiplier", "cluster_bootstrap"} and self.n_bootstrap < 99:
            warnings.warn(
                "Fewer than 99 bootstrap draws are suitable only for smoke "
                "testing, not reported inference.",
                UserWarning,
                stacklevel=2,
            )
        self.bootstrap_weights = str(bootstrap_weights).lower()
        if self.bootstrap_weights not in {"rademacher", "mammen", "webb"}:
            raise ValueError(
                "bootstrap_weights must be 'rademacher', 'mammen', or 'webb'."
            )
        self.min_bootstrap_success = float(min_bootstrap_success)
        if not 0.0 < self.min_bootstrap_success <= 1.0:
            raise ValueError("min_bootstrap_success must lie in (0, 1].")
        self.alpha = float(alpha)
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1.")
        self.seed = seed

        if isinstance(outcome_change_lags, bool):
            raise ValueError("outcome_change_lags must be a non-negative integer.")
        self.n_lagged_outcome_changes = int(outcome_change_lags)
        if (
            self.n_lagged_outcome_changes != outcome_change_lags
            or self.n_lagged_outcome_changes < 0
        ):
            raise ValueError("outcome_change_lags must be a non-negative integer.")
        self.include_lagged_outcome_change = self.n_lagged_outcome_changes > 0
        self.ps_with_time_fe = self.propensity_score in {"cohort_fe", "cohort_interacted"}
        self.ps_time_varying_slopes = self.propensity_score == "cohort_interacted"
        self.ps_clip = None
        self.lag_covariates = False
        self.time_policy = "calendar"
        self.results_ = None
        self.is_fitted_ = False

    def _resolve_pooled_horizons(self, pooled, *, kind: str):
        """Resolve diff-diff-style pooled-window requests."""
        if isinstance(pooled, bool):
            raise ValueError(
                f"{kind}_pooled must be None, an int, or a length-2 tuple."
            )
        if pooled is None:
            return None
        if isinstance(pooled, int):
            horizons = (
                list(range(-pooled, -1))
                if kind == "pre" else list(range(0, pooled + 1))
            )
        elif isinstance(pooled, tuple) and len(pooled) == 2:
            horizons = list(range(int(pooled[0]), int(pooled[1]) + 1))
        else:
            raise ValueError(
                f"{kind}_pooled must be None, an int, or a length-2 tuple."
            )
        if kind == "pre":
            invalid = [h for h in horizons if h >= -1]
            if self.max_pre is not None:
                invalid.extend(h for h in horizons if h < -self.max_pre)
        else:
            invalid = [h for h in horizons if h < 0]
            if self.max_post is not None:
                invalid.extend(h for h in horizons if h > self.max_post)
        invalid = sorted(set(invalid))
        if invalid:
            raise ValueError(
                f"Requested pooled {kind} horizons {invalid} fall outside "
                "the event-study window."
            )
        return horizons

    # ------------------------------------------------------------------
    # Dispatch to semiparametric estimator
    # ------------------------------------------------------------------

    def _fit_pooled_window(
        self, df, outcome, unit, time, horizons, kind,
        stack_controls, stack_user_covariates, ps_controls, or_controls,
        compute_influence, inference_cluster=None,
    ):
        """Estimate a pooled pre/post scalar on one complete common stack."""
        from .lpdid import _build_pooled_local

        hs = [int(h) for h in horizons]
        local = _build_pooled_local(
            df, outcome, unit, time, hs, kind, self.base_period,
            self.clean_control, self.effect_stabilization, stack_controls,
            user_covariates=stack_user_covariates,
            lag_covariates=self.lag_covariates,
            control_pool=self.control_pool,
            switch_in=self.switch_in,
            control_window=self.control_window,
        )
        if local.empty:
            return None
        local, or_training, support_diagnostics = _partition_support_samples(
            local,
            time,
            unsupported_event_policy=self.unsupported_event_policy,
            or_training_support=self.or_training_support,
        )
        if local.empty or local["D_local"].sum() == 0 or (local["D_local"] == 0).sum() == 0:
            return None
        result = self._fit_one(
            local,
            inference_cluster or unit,
            time,
            ps_controls,
            or_controls,
            compute_influence,
            or_training_sample=or_training,
            panel_unit=unit,
        )
        result["n_event_rows"] = int(local["D_local"].eq(1).sum())
        result.update(support_diagnostics)
        return result

    def _fit_one(
        self,
        local_sample: pd.DataFrame,
        unit: str,
        time: str,
        ps_controls: List[str],
        or_controls: List[str],
        compute_influence: bool,
        or_training_sample: Optional[pd.DataFrame] = None,
        panel_unit: Optional[str] = None,
    ) -> dict:
        """Dispatch to the appropriate semiparametric estimator."""
        balance_penalty = 0.0
        balance_penalty_clusters = None
        balance_penalty_mode = None
        if self._ps_method == "approximate":
            balance_penalty_clusters = int(local_sample[unit].nunique())
            if balance_penalty_clusters < 1:
                raise InferenceError(
                    "Approximate balance requires at least one independent "
                    "inference cluster."
                )
            if self.balance_penalty_rate is None:
                balance_penalty = float(self.balance_penalty)
                balance_penalty_mode = "fixed_by_user"
            else:
                constant, exponent = self.balance_penalty_rate
                balance_penalty = float(
                    constant * balance_penalty_clusters ** (-exponent)
                )
                balance_penalty_mode = "deterministic_cluster_rate"
        if self._family == "ra":
            result = _compute_ra(
                local_sample, unit, time, or_controls, compute_influence,
                or_time_varying_slopes=self.or_time_varying_slopes,
                or_training_sample=or_training_sample,
                panel_unit=panel_unit,
            )
        elif self._family == "ipw":
            result = _compute_ipw(
                local_sample,
                unit,
                time,
                ps_controls,
                self._ps_method,
                self.ps_clip,
                self.ps_with_time_fe,
                self.ps_time_varying_slopes,
                compute_influence,
                balance_penalty=balance_penalty,
                panel_unit=panel_unit,
                dr_normalization=self.dr_normalization,
            )
        elif self._family == "crossfit":
            result = _compute_dr_crossfit(
                local_sample,
                unit,
                time,
                ps_controls,
                or_controls,
                fold_column="_dr_crossfit_fold",
                n_folds=self.cross_fit_folds,
                ps_learner=self.ps_learner,
                or_learner=self.or_learner,
                pscore_trim=self.pscore_trim,
                compute_influence=compute_influence,
                ps_with_time_fe=self.ps_with_time_fe,
                ps_time_varying_slopes=self.ps_time_varying_slopes,
                or_time_varying_slopes=self.or_time_varying_slopes,
                panel_unit=panel_unit,
                ps_candidates=self.ps_candidates,
                or_candidates=self.or_candidates,
                inner_cv_folds=self.inner_cv_folds or 3,
                inner_cv_seed=self.cross_fit_seed,
                adaptive_propensity=self.propensity_score == "adaptive",
                dr_normalization=self.dr_normalization,
                cohort_share_inference=self.cohort_share_inference,
            )
        elif self._ps_method == "generic":
            result = _compute_dr_generic(
                local_sample,
                unit,
                time,
                ps_controls,
                or_controls,
                self.ps_clip,
                self.ps_with_time_fe,
                self.ps_time_varying_slopes,
                compute_influence,
                or_time_varying_slopes=self.or_time_varying_slopes,
                panel_unit=panel_unit,
                dr_normalization=self.dr_normalization,
            )
        else:
            result = _compute_dr_improved(
                local_sample,
                unit,
                time,
                ps_controls,
                or_controls,
                self.ps_clip,
                self.ps_with_time_fe,
                self.ps_time_varying_slopes,
                compute_influence,
                or_time_varying_slopes=self.or_time_varying_slopes,
                balance_penalty=balance_penalty,
                panel_unit=panel_unit,
                outcome_regression=self.outcome_regression,
                dr_normalization=self.dr_normalization,
            )

        if self._ps_method == "approximate":
            result["balance_penalty_mode"] = balance_penalty_mode
            result["balance_penalty_clusters"] = balance_penalty_clusters
            result["balance_penalty_rate"] = self.balance_penalty_rate

        factor = 1.0
        if (
            compute_influence
            and self.small_sample_correction == "cr1"
            and "psi_by_cluster" in result
        ):
            # CR1 follows the same cluster-sandwich convention used by the
            # benchmark LPDID engine: G/(G-1) times (n-1)/(n-K), with K equal
            # to the effective dimension of the moment system actually fitted.
            # The previous common full-DR reference dimension was convenient
            # for cross-method numerical identities but was not the method's
            # own finite-sample sandwich correction.
            k_reference = int(result["n_moment_parameters"])
            n = int(result["n_inference_rows"])
            g = int(result["n_inference_clusters"])
            if g <= 1 or n <= k_reference:
                message = (
                    "CR1 requires at least two clusters and more inference "
                    "rows than reference parameters; "
                    f"got G={g}, n={n}, K_ref={k_reference}."
                )
                if self.estimation_method not in {"dr-ipt", "dr-ab-ipt"}:
                    raise InferenceError(message)
                result["inference_unavailable_reason"] = "insufficient_cr1_degrees_of_freedom"
                result["sandwich_failure_message"] = message
            else:
                factor = float(np.sqrt(
                    (g / (g - 1.0))
                    * ((n - 1.0) / (n - k_reference))
                ))
                result["psi_by_cluster"] = factor * result["psi_by_cluster"]
                if "psi_by_unit" in result:
                    result["psi_by_unit"] = factor * result["psi_by_unit"]
                result["se"] = se_from_influence(result["psi_by_cluster"].to_numpy())
            result["cr1_parameters"] = k_reference
        if result.get("inference_unavailable_reason"):
            result.pop("psi_by_cluster", None)
            result.pop("psi_by_unit", None)
            result["se"] = np.nan
            factor = np.nan
        result["small_sample_factor"] = factor
        result["small_sample_variance_factor"] = float(factor ** 2)
        result["covariance_estimator"] = (
            "unavailable" if result.get("inference_unavailable_reason") else "cluster_sandwich"
        )
        return result

    # ------------------------------------------------------------------
    # Core estimation loop
    # ------------------------------------------------------------------

    def _fit_core(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        first_treat: Optional[str],
        treatment: Optional[str],
        covariates: Optional[List[str]],
        compute_influence: bool = True,
        *,
        _ps_covariates: Optional[List[str]] = None,
        _or_covariates: Optional[List[str]] = None,
        _n_lagged_outcome_changes: Optional[int] = None,
        _n_lagged_outcome_levels: int = 0,
        _absorbed_columns: Optional[List[str]] = None,
        _pooled_pre_horizons: Optional[List[int]] = None,
        _pooled_post_horizons: Optional[List[int]] = None,
        _cross_fit_fold: Optional[str] = None,
    ) -> dict:
        n_change_lags = (
            self.n_lagged_outcome_changes
            if _n_lagged_outcome_changes is None
            else int(_n_lagged_outcome_changes)
        )
        n_level_lags = int(_n_lagged_outcome_levels)
        include_change_lags = n_change_lags > 0
        base_covariates = list(covariates or [])
        ps_base_covariates = (
            base_covariates
            if _ps_covariates is None
            else list(_ps_covariates)
        )
        or_base_covariates = (
            base_covariates
            if _or_covariates is None
            else list(_or_covariates)
        )
        all_base_covariates = list(dict.fromkeys(
            base_covariates + ps_base_covariates + or_base_covariates
        ))
        if all_base_covariates:
            check_columns(data, all_base_covariates)
        df = prepare_panel(
            data, outcome, unit, time, first_treat, treatment,
            nonabsorbing=(self.non_absorbing is not None),
            n_lagged_outcome_changes=(
                n_change_lags
                if include_change_lags
                else 0
            ),
            n_lagged_outcome_levels=n_level_lags,
            left_censoring=self.left_censoring,
            time_policy=self.time_policy,
            history_policy=self.history_policy,
        )
        inference_cluster = self.cluster or unit
        cross_fit_assignment = None
        cross_fit_fold_counts = None
        if self._family == "crossfit":
            if _cross_fit_fold is None:
                fold_map, cross_fit_assignment = assign_member_folds(
                    df[inference_cluster], self.cross_fit_folds, self.cross_fit_seed
                )
            else:
                fold_map, cross_fit_assignment = validate_member_folds(
                    df[inference_cluster], df[_cross_fit_fold], self.cross_fit_folds
                )
            df["_dr_crossfit_fold"] = df[inference_cluster].map(fold_map)
            if df["_dr_crossfit_fold"].isna().any():
                raise RuntimeError("Cross-fit fold assignment failed for a cluster.")
            df["_dr_crossfit_fold"] = df["_dr_crossfit_fold"].astype(int)
            cross_fit_fold_counts = tuple(
                int((fold_map == fold).sum())
                for fold in range(self.cross_fit_folds)
            )
        data_max_pre, data_max_post = infer_windows(
            df, time, self.base_period, None, None
        )
        max_pre = data_max_pre if self.max_pre is None else self.max_pre
        max_post = data_max_post if self.max_post is None else self.max_post
        # The reported grid is the requested or data-inferred grid.
        # Data-unavailable horizons
        # remain explicit NaN rows rather than disappearing from the result.
        if self.effect_stabilization is not None:
            df = precompute_ccs(
                df, unit, int(self.effect_stabilization), max_pre, max_post
            )

        ps_controls = _control_columns(
            ps_base_covariates,
            include_change_lags,
            n_change_lags,
            n_level_lags,
        )
        or_controls = _control_columns(
            or_base_covariates,
            include_change_lags,
            n_change_lags,
            n_level_lags,
        )
        stack_controls = list(dict.fromkeys(ps_controls + or_controls))
        stack_user_covariates = all_base_covariates
        cluster_universe = pd.Index(df[inference_cluster].dropna().unique())
        unit_universe = pd.Index(df[unit].dropna().unique())
        psi_by_h: Dict[int, pd.Series] = {}
        psi_by_unit_h: Dict[int, pd.Series] = {}
        clusters_by_h: Dict[int, pd.Index] = {}
        rows: list[dict] = []
        unsupported_horizons: dict[int, str] = {}
        failed_horizons: dict[int, dict[str, str]] = {}
        inference_unavailable_horizons: dict[int, str] = {}
        nuisance_diagnostics: dict[int, dict] = {}
        support_diagnostics_by_h: dict[int, dict] = {}
        control_unit_ids: set = set()
        omitted_overlapping_outcome_controls: dict[int, tuple[str, ...]] = {}

        pre_horizons = list(range(-max_pre, -self.anticipation))
        post_horizons = list(range(0, max_post + 1))
        if (
            isinstance(self.base_period, int)
            and self.base_period == -1
            and -1 in pre_horizons
        ):
            pre_horizons.remove(-1)

        for h in pre_horizons + post_horizons:
            # For a placebo lead h<-1, outcome_local = Y_{t+h}-Y_{t-1}.
            # Generated changes ldy1,...,ldy(-h-1), and the target-period
            # level ly(-h), are algebraic components of that dependent
            # variable. Conditioning on them can make the placebo mechanically
            # rather than scientifically predictable.
            # RA is the Dube/diff-diff benchmark inside DRLPDID and therefore
            # retains the same lag basis, including a mechanically fitted
            # placebo when a lagged outcome change spans the placebo outcome.
            # Propensity and doubly robust methods keep the stricter native
            # convention: algebraic components of a placebo outcome are
            # omitted and reported rather than interpreted as pre-trend
            # evidence.
            overlapping = (
                {f"ldy{k}" for k in range(1, -int(h))}
                | {f"ly{-int(h)}"}
                if h < -1 and self._family != "ra" else set()
            )
            ps_controls_h = [c for c in ps_controls if c not in overlapping]
            or_controls_h = [c for c in or_controls if c not in overlapping]
            stack_controls_h = list(dict.fromkeys(ps_controls_h + or_controls_h))
            omitted = tuple(sorted(overlapping.intersection(stack_controls)))
            if omitted:
                omitted_overlapping_outcome_controls[int(h)] = omitted
            local = build_local_sample(
                df, outcome, unit, time, h, self.base_period,
                self.clean_control, self.effect_stabilization, stack_controls_h,
                user_covariates=stack_user_covariates,
                lag_covariates=self.lag_covariates,
                fixed_composition_H=None,
                control_pool=self.control_pool,
                switch_in=self.switch_in,
                control_window=self.control_window,
            )
            local, or_training, support_diagnostics = _partition_support_samples(
                local,
                time,
                unsupported_event_policy=self.unsupported_event_policy,
                or_training_support=self.or_training_support,
            )
            support_diagnostics_by_h[int(h)] = support_diagnostics
            if (
                local.empty
                or local["D_local"].sum() == 0
                or (local["D_local"] == 0).sum() == 0
            ):
                unsupported_horizons[int(h)] = "no_supported_reference_date"
                row = _nan_row(h)
                row["horizon_status"] = "unsupported"
                rows.append(row)
                psi_by_h[int(h)] = pd.Series(0.0, index=cluster_universe)
                psi_by_unit_h[int(h)] = pd.Series(0.0, index=unit_universe)
                clusters_by_h[int(h)] = pd.Index([])
                continue

            event_mask = local["D_local"] == 1
            control_mask = ~event_mask
            control_unit_ids.update(local.loc[control_mask, unit].tolist())
            counts = {
                "n_event_rows": int(event_mask.sum()),
                "n_event_units": int(local.loc[event_mask, unit].nunique()),
                "n_control_rows": int(control_mask.sum()),
                "n_control_units": int(local.loc[control_mask, unit].nunique()),
                "n_reference_dates": int(local[time].nunique()),
            }
            if self.design == "switching":
                counts.update({
                    "n_stable_zero_control_rows": int(
                        (control_mask & (local["_treat"] == 0)).sum()
                    ),
                    "n_stable_one_control_rows": int(
                        (control_mask & (local["_treat"] == 1)).sum()
                    ),
                })
            counts.update(support_diagnostics)
            try:
                fit = self._fit_one(
                    local, inference_cluster, time,
                    ps_controls_h, or_controls_h,
                    compute_influence,
                    or_training_sample=or_training,
                    panel_unit=unit,
                )
            except (NuisanceConvergenceError, JacobianError, InferenceError) as exc:
                message = str(exc)
                if self.horizon_failure_policy == "error":
                    if isinstance(exc, IPTConvergenceError):
                        raise IPTConvergenceError(
                            f"Horizon h={int(h)}: {message}"
                        ) from exc
                    if isinstance(exc, NuisanceConvergenceError):
                        raise NuisanceConvergenceError(
                            f"Horizon h={int(h)}: {message}"
                        ) from exc
                    if isinstance(exc, JacobianError):
                        raise JacobianError(
                            f"Horizon h={int(h)}: {message}"
                        ) from exc
                    raise InferenceError(
                        f"Horizon h={int(h)}: {message}"
                    ) from exc

                failure_type = type(exc).__name__
                failed_horizons[int(h)] = {
                    "exception_type": failure_type,
                    "message": message,
                }
                row = _nan_row(h)
                row.update(counts)
                row.update({
                    "horizon_status": "failed",
                    "failure_type": failure_type,
                    "failure_message": message,
                })
                rows.append(row)
                psi_by_h[int(h)] = pd.Series(0.0, index=cluster_universe)
                psi_by_unit_h[int(h)] = pd.Series(0.0, index=unit_universe)
                clusters_by_h[int(h)] = pd.Index([])
                continue

            est, se = fit["estimate"], fit["se"]
            nuisance_diagnostics[int(h)] = {
                key: value for key, value in fit.items()
                if (
                    key.startswith("ipt_")
                    or key.startswith("ps_")
                    or key.startswith("or_")
                    or key.startswith("propensity_")
                    or key.startswith("control_odds_")
                    or key.startswith("balance_")
                    or key.startswith("tilting_")
                    or key.startswith("sandwich_")
                    or key.startswith("cross_fit_")
                    or key.startswith("pscore_")
                    or key in {
                        "control_weight_ess", "small_sample_factor",
                        "small_sample_variance_factor",
                        "cr1_parameters", "covariance_estimator",
                        "n_moment_parameters", "n_inference_rows",
                        "n_inference_clusters", "inference_unavailable_reason",
                    }
                )
            }
            clusters_by_h[int(h)] = pd.Index(
                or_training[inference_cluster].dropna().unique()
            )
            row = _make_row(
                h, est, se, self.alpha,
                int(fit.get("n_inference_clusters", len(clusters_by_h[int(h)]))),
                counts=counts,
            )
            reason = fit.get("inference_unavailable_reason")
            row["horizon_status"] = "point_only" if reason else "estimated"
            if reason:
                row["inference_unavailable_reason"] = reason
                inference_unavailable_horizons[int(h)] = reason
            rows.append(row)
            if reason:
                continue

            local_psi = fit.get(
                "psi_by_cluster",
                pd.Series(
                    0.0, index=pd.Index(or_training[inference_cluster].unique())
                ),
            )
            psi_by_h[int(h)] = local_psi.reindex(
                cluster_universe, fill_value=0.0
            )
            local_unit_psi = fit.get(
                "psi_by_unit", pd.Series(0.0, index=unit_universe)
            )
            psi_by_unit_h[int(h)] = local_unit_psi.reindex(
                unit_universe, fill_value=0.0
            )

        if isinstance(self.base_period, int) and self.base_period == -1:
            rows.append({
                "horizon": -1, "estimate": 0.0, "se": np.nan,
                "t_stat": np.nan, "p_value": np.nan,
                "ci_lower": np.nan, "ci_upper": np.nan,
                "df": np.nan, "n_clusters": 0, "critical_value": np.nan,
                "n_event_rows": 0, "n_event_units": 0,
                "n_control_rows": 0, "n_control_units": 0,
                "n_reference_dates": 0,
                "horizon_status": "reference",
            })
            if self.design == "switching":
                rows[-1].update({
                    "n_stable_zero_control_rows": 0,
                    "n_stable_one_control_rows": 0,
                })
            psi_by_h[-1] = pd.Series(0.0, index=cluster_universe)
            psi_by_unit_h[-1] = pd.Series(0.0, index=unit_universe)
            clusters_by_h[-1] = pd.Index([])

        event_df = pd.DataFrame(rows).sort_values("horizon").reset_index(drop=True)
        if unsupported_horizons:
            details = ", ".join(
                f"h={h} ({reason})" for h, reason in sorted(unsupported_horizons.items())
            )
            warnings.warn(
                "Some horizons were not identified and were returned as NaN: " + details,
                stacklevel=2,
            )
        if failed_horizons:
            details = "; ".join(
                f"h={h} ({failure['exception_type']}: {failure['message']})"
                for h, failure in sorted(failed_horizons.items())
            )
            warnings.warn(
                "Some horizons failed during nuisance estimation or inference "
                "and were returned as NaN because "
                "horizon_failure_policy='continue': " + details,
                UserWarning,
                stacklevel=2,
            )
        if inference_unavailable_horizons:
            details = ", ".join(
                f"h={h} ({reason})"
                for h, reason in sorted(inference_unavailable_horizons.items())
            )
            warnings.warn(
                "Point estimates were retained without inference at these horizons: "
                + details,
                UserWarning,
                stacklevel=2,
            )

        # Scalar summaries. New-style calls expose pre/post aggregates by
        # default; legacy ``horizons=`` calls retain their opt-in behavior.
        scalar_rows: list[dict] = []
        scalar_specs: dict = {}
        psi_by_scalar: Dict[str, pd.Series] = {}
        scalar_missing_horizons: list[int] = []
        failed_aggregates: dict = {}
        by_h = event_df.set_index("horizon")

        def append_pooled_summary(
            term, window, horizons, pooled_controls, pooled_ps, pooled_or,
            unsupported=(),
        ):
            fit = {}
            failure = None
            if unsupported:
                failure = (
                    "unsupported_horizons",
                    f"These requested horizons are unsupported: {list(unsupported)}.",
                )
            else:
                try:
                    fit = self._fit_pooled_window(
                        df, outcome, unit, time, horizons, window,
                        pooled_controls, stack_user_covariates, pooled_ps, pooled_or,
                        compute_influence, inference_cluster=inference_cluster,
                    ) or {}
                except (NuisanceConvergenceError, JacobianError, InferenceError) as exc:
                    if self.horizon_failure_policy == "error":
                        raise
                    failure = (type(exc).__name__, str(exc))

            estimate = float(fit.get("estimate", np.nan))
            if failure is None and not np.isfinite(estimate):
                failure = (
                    "nonfinite_estimate" if fit else "no_common_support",
                    f"The common sample produced no finite estimate for horizons {horizons}."
                    if fit else f"No identified common sample for horizons {horizons}.",
                )
            if failure is not None:
                failure_type, message = failure
                failed_aggregates[term] = {
                    "failure_type": failure_type,
                    "message": message,
                }
                warnings.warn(
                    f"The pooled {window}-treatment aggregate was not estimated "
                    f"({failure_type}): {message}",
                    UserWarning,
                    stacklevel=3,
                )
                estimate = np.nan

            se = float(fit["se"]) if failure is None and compute_influence else np.nan
            row = {
                "term": term, "window": window, "aggregation": "pooled",
                "estimate": estimate, "se": se,
                **analytic_cluster_inference(
                    estimate, se, self.alpha,
                    int(fit.get("n_inference_clusters", 0)),
                ),
                "n_horizons": len(horizons),
                "horizons": tuple(horizons),
                "weights": None,
                "weight_basis": "joint_pooled_outcome_regression",
                "n_event_rows": fit.get("n_event_rows", np.nan),
                "aggregate_status": "estimated",
            }
            if failure is not None:
                row.update(
                    aggregate_status="failed",
                    failure_type=failure_type,
                    failure_message=message,
                )
            else:
                scalar_specs[term] = (horizons, "pooled")
                if compute_influence and "psi_by_cluster" in fit:
                    psi_by_scalar[term] = fit["psi_by_cluster"].reindex(
                        cluster_universe, fill_value=0.0
                    )
                if fit.get("inference_unavailable_reason"):
                    row["aggregate_status"] = "point_only"
                    row["inference_unavailable_reason"] = fit["inference_unavailable_reason"]
            scalar_rows.append(row)

        effective_policy_window = self.policy_window
        if self._automatic_aggregates and effective_policy_window is None:
            effective_policy_window = (0, max_post)

        resolved_pre_aggregations = list(self.pre_aggregations)
        if _pooled_pre_horizons is not None and not resolved_pre_aggregations:
            resolved_pre_aggregations = ["pooled"]
        if resolved_pre_aggregations:
            requested_pre = (
                list(range(-max_pre, -1))
                if _pooled_pre_horizons is None
                else [int(h) for h in _pooled_pre_horizons]
            )
            unsupported_pre = [
                h for h in requested_pre
                if h not in by_h.index or not np.isfinite(by_h.loc[h, "estimate"])
            ]
            if requested_pre and "pooled" in resolved_pre_aggregations:
                pooled_overlap = (
                    set().union(*(
                        (
                            {f"ldy{k}" for k in range(1, -int(h))}
                            | {f"ly{-int(h)}"}
                        )
                        for h in requested_pre if h < -1
                    ))
                    if any(h < -1 for h in requested_pre)
                    and self._family != "ra"
                    else set()
                )
                pooled_ps_controls = [
                    control for control in ps_controls
                    if control not in pooled_overlap
                ]
                pooled_or_controls = [
                    control for control in or_controls
                    if control not in pooled_overlap
                ]
                pooled_stack_controls = list(dict.fromkeys(
                    pooled_ps_controls + pooled_or_controls
                ))
                append_pooled_summary(
                    "pre [pooled]", "pre", requested_pre, pooled_stack_controls,
                    pooled_ps_controls, pooled_or_controls,
                    unsupported=unsupported_pre,
                )
            for method in resolved_pre_aggregations:
                if method == "pooled":
                    continue
                row, psi, missing = horizon_aggregate(
                    event_df, psi_by_h, clusters_by_h, cluster_universe,
                    requested_pre, window="pre", method=method,
                    alpha=self.alpha, compute_influence=compute_influence,
                )
                if row is None:
                    if missing:
                        warnings.warn(
                            f"The pre-treatment {method} summary was not "
                            f"estimated because horizons {missing} are unsupported.",
                            stacklevel=2,
                        )
                    continue
                scalar_rows.append(row)
                scalar_specs[str(row["term"])] = (
                    requested_pre, tuple(row["weights"])
                )
                if psi is not None:
                    psi_by_scalar[str(row["term"])] = psi

        requested_post_override = (
            None if _pooled_post_horizons is None
            else [int(h) for h in _pooled_post_horizons]
        )
        resolved_post_aggregations = list(self.post_aggregations)
        if requested_post_override is not None and not resolved_post_aggregations:
            resolved_post_aggregations = ["pooled"]
        if requested_post_override is not None:
            effective_policy_window = (
                (min(requested_post_override), max(requested_post_override))
                if requested_post_override else None
            )

        requested: list[int] = []
        if effective_policy_window is not None:
            lo, hi = effective_policy_window
            requested = (
                requested_post_override
                if requested_post_override is not None
                else list(range(lo, hi + 1))
            )
        if (
            effective_policy_window is not None
            and "pooled" in resolved_post_aggregations
        ):
            lo, hi = effective_policy_window
            term = (
                "post [pooled]" if self._automatic_aggregates
                else f"ATT pooled [{lo},{hi}]"
            )
            append_pooled_summary(
                term, "post", requested, stack_controls, ps_controls, or_controls,
            )
            if term in failed_aggregates:
                scalar_missing_horizons.extend(
                    h for h in requested
                    if h not in by_h.index or not np.isfinite(by_h.loc[h, "estimate"])
                )
        if effective_policy_window is not None:
            lo, hi = effective_policy_window
            for method in resolved_post_aggregations:
                if method == "pooled":
                    continue
                row, psi, missing = horizon_aggregate(
                    event_df, psi_by_h, clusters_by_h, cluster_universe,
                    requested, window="post", method=method,
                    alpha=self.alpha, compute_influence=compute_influence,
                )
                if row is None:
                    scalar_missing_horizons.extend(missing)
                    if missing:
                        warnings.warn(
                            f"The post-treatment {method} ATT was not estimated "
                            f"because horizons {missing} are unsupported.",
                            stacklevel=2,
                        )
                    continue
                if not self._automatic_aggregates:
                    row["term"] = (
                        f"ATT policy-window [{lo},{hi}] [{method}]"
                    )
                scalar_rows.append(row)
                scalar_specs[str(row["term"])] = (
                    requested, tuple(row["weights"])
                )
                if psi is not None:
                    psi_by_scalar[str(row["term"])] = psi
        scalar_missing_horizons = sorted(set(scalar_missing_horizons))

        rank_dropped_columns: dict[int, tuple[str, ...]] = {}
        for horizon, diagnostics in nuisance_diagnostics.items():
            dropped = sorted(set(
                diagnostics.get("ps_dropped_columns", ())
                + diagnostics.get("ipt_dropped_columns", ())
                + diagnostics.get("or_dropped_columns", ())
            ))
            if dropped:
                rank_dropped_columns[int(horizon)] = tuple(dropped)
        if rank_dropped_columns:
            detail = "; ".join(
                f"h={h}: {list(columns)}"
                for h, columns in sorted(rank_dropped_columns.items())
            )
            message = (
                "Rank-deficient DRLPDID nuisance design detected. "
                "Deterministic rank reduction dropped: " + detail + "."
            )
            if self.rank_deficient_action == "error":
                raise ValueError(message)
            if self.rank_deficient_action == "warn":
                warnings.warn(message, UserWarning, stacklevel=2)

        from . import __version__

        metadata: dict = {
            "package_version": __version__,
            "estimator_identity": f"drlpdid_{self.estimation_method}",
            "estimator_label": {
                "ra": "RA",
                "ipw": "IPW",
                "ipt": "IPT",
                "ab-ipt": "AB-IPT",
                "dr-ipw": "DRLPDID-IPW",
                "dr-ipt": "DRLPDID-IPT",
                "dr-ab-ipt": "DRLPDID-AB-IPT",
                "dr-crossfit": "DRLPDID-CrossFit",
            }[self.estimation_method],
            "design": self.design,
            "estimation_method": self.estimation_method,
            "outcome_regression": self.outcome_regression,
            "balance_penalty": (
                self.balance_penalty
                if (
                    self._ps_method == "approximate"
                    and self.balance_penalty_rate is None
                ) else None
            ),
            "balance_penalty_rate": (
                self.balance_penalty_rate
                if self._ps_method == "approximate" else None
            ),
            "balance_penalty_selection": (
                (
                    "fixed_by_user"
                    if self.balance_penalty_rate is None
                    else "deterministic_cluster_rate"
                )
                if self._ps_method == "approximate"
                else None
            ),
            "approximate_balance_inference": (
                (
                    "or_route_conditional_on_fixed_penalty"
                    if self.balance_penalty_rate is None
                    else "union_model_root_cluster_under_documented_conditions"
                )
                if self._ps_method == "approximate"
                else None
            ),
            "cross_fit_folds": (
                self.cross_fit_folds if self._family == "crossfit" else None
            ),
            "cross_fit_seed": (
                self.cross_fit_seed if self._family == "crossfit" else None
            ),
            "cross_fit_member": (
                inference_cluster if self._family == "crossfit" else None
            ),
            "cross_fit_fold_counts": cross_fit_fold_counts,
            "cross_fit_fold_assignment": cross_fit_assignment,
            "cross_fit_fold_column": _cross_fit_fold,
            "cohort_share_inference": self.cohort_share_inference,
            "inner_cv_folds": self.inner_cv_folds,
            "ps_candidates": (
                {name: learner_parameters(template) for name, template in self.ps_candidates.items()}
                if self.ps_candidates is not None else None
            ),
            "or_candidates": (
                {name: learner_parameters(template) for name, template in self.or_candidates.items()}
                if self.or_candidates is not None else None
            ),
            "ps_learner": (
                type(self.ps_learner).__name__ if self.ps_learner is not None else None
            ),
            "ps_learner_parameters": (
                learner_parameters(self.ps_learner)
                if self._family == "crossfit" else None
            ),
            "or_learner": (
                type(self.or_learner).__name__ if self.or_learner is not None else None
            ),
            "or_learner_parameters": (
                learner_parameters(self.or_learner)
                if self._family == "crossfit" else None
            ),
            "pscore_trim": (
                self.pscore_trim if self._family == "crossfit" else None
            ),
            "cross_fit_inference_scope": (
                "root_cluster_if_both_nuisances_satisfy_product_rate"
                if self._family == "crossfit" else None
            ),
            "control_group": self.control_group,
            "clean_control_rule": self.clean_control,
            "non_absorbing": self.non_absorbing,
            "stabilization_window": self.effect_stabilization,
            "nonabsorbing_switch_in": (
                self.switch_in
                if self.non_absorbing == "effect_stabilization" else None
            ),
            "nonabsorbing_control_pool": (
                self.control_pool
                if self.non_absorbing == "effect_stabilization" else None
            ),
            "nonabsorbing_control_window": (
                self.control_window
                if self.non_absorbing == "effect_stabilization" else None
            ),
            "horizons": (-max_pre, max_post),
            "evaluated_horizons": (-max_pre, max_post),
            "pre_window": max_pre,
            "post_window": max_post,
            "base_period": -1,
            "aggregate_window": effective_policy_window,
            "pre_pooled_horizons": tuple(
                list(range(-max_pre, -1))
                if _pooled_pre_horizons is None else _pooled_pre_horizons
            ),
            "post_pooled_horizons": tuple(
                list(range(effective_policy_window[0], effective_policy_window[1] + 1))
                if requested_post_override is None and effective_policy_window is not None
                else (requested_post_override or [])
            ),
            "pre_aggregation": self.pre_aggregation,
            "post_aggregation": self.post_aggregation,
            "pre_aggregations": tuple(resolved_pre_aggregations),
            "post_aggregations": tuple(resolved_post_aggregations),
            "primary_post_aggregation": (
                resolved_post_aggregations[0]
                if resolved_post_aggregations else None
            ),
            "aggregation_inference": "conditional_on_realized_design",
            "post_window_missing_horizons": scalar_missing_horizons,
            "support": "reference_dates_with_events_and_clean_controls",
            "target_support": "event_dates_with_clean_controls",
            "or_training_support": self.or_training_support,
            "unsupported_event_policy": self.unsupported_event_policy,
            "horizon_failure_policy": self.horizon_failure_policy,
            "support_diagnostics": support_diagnostics_by_h,
            "composition": "as_observed",
            "cluster_level": inference_cluster,
            "df_convention": self.df_convention,
            "inference": self.inference,
            "covariance_estimator": "cluster_sandwich",
            "small_sample_correction": self.small_sample_correction,
            "reference_distribution": "student_t_G_minus_1",
            "propensity_score": self.propensity_score,
            "dr_normalization": self.dr_normalization,
            "or_slope_structure": self.or_slope_structure,
            "outcome_change_lags": n_change_lags,
            "outcome_level_lags": n_level_lags,
            "absorb": tuple(_absorbed_columns or []),
            "history_policy": self.history_policy,
            "left_censoring": self.left_censoring,
            "multiplier_weights": (
                self.bootstrap_weights if self.inference == "multiplier" else None
            ),
            "event_weighting": (
                "eligible_switch_in_events"
                if self.design == "switching" else "treated_entries"
            ),
            "covariates": base_covariates,
            "ps_covariates": ps_base_covariates,
            "or_covariates": or_base_covariates,
            "unsupported_horizons": unsupported_horizons,
            "failed_horizons": failed_horizons,
            "failed_aggregates": failed_aggregates,
            "inference_unavailable_horizons": inference_unavailable_horizons,
            "inference_unavailable_scalars": {
                row["term"]: row["inference_unavailable_reason"]
                for row in scalar_rows if row.get("inference_unavailable_reason")
            },
            "rank_deficient_action": self.rank_deficient_action,
            "rank_dropped_columns": rank_dropped_columns,
            "nuisance_diagnostics": nuisance_diagnostics,
            "omitted_overlapping_outcome_controls": (
                omitted_overlapping_outcome_controls
            ),
        }

        return {
            "panel": df,
            "event_study": event_df,
            "scalars": pd.DataFrame(scalar_rows),
            "scalar_specs": scalar_specs,
            "psi_by_scalar": psi_by_scalar,
            "psi_by_h": psi_by_h,
            "psi_by_unit_h": psi_by_unit_h,
            "cluster_universe": cluster_universe,
            "unit_universe": unit_universe,
            "n_obs": int(df.shape[0]),
            "n_treated_units": int(df.loc[df["_treated_ever"] == 1, unit].nunique()),
            "n_control_units": int(len(control_unit_ids)),
            "n_cohorts": int(df.loc[df["_first_treat"] > 0, "_first_treat"].nunique()),
            "n_periods": int(df[time].nunique()),
            "metadata": metadata,
        }

    # ------------------------------------------------------------------
    # Public fit method
    # ------------------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
        outcome: str,
        unit: str,
        time: str,
        treatment: Optional[str] = None,
        covariates: Optional[List[str]] = None,
        ylags: int = 0,
        dylags: int = 0,
        absorb: Optional[List[str]] = None,
        post_pooled=None,
        pre_pooled=None,
        only_event: bool = False,
        only_pooled: bool = False,
        survey_design=None,
        *,
        first_treat: Optional[str] = None,
        ps_covariates: Optional[List[str]] = None,
        or_covariates: Optional[List[str]] = None,
        cross_fit_fold: Optional[str] = None,
    ) -> DRLPDIDResults:
        """Fit the DR-LP-DiD estimator.

        Parameters
        ----------
        data : pd.DataFrame
            Long-format panel dataset.
        outcome : str
            Outcome variable column name.
        unit : str
            Unit identifier column name.
        time : str
            Time identifier column name.
        treatment : str, optional
            Binary treatment indicator column.
        covariates : list of str, optional
            Predetermined covariates used in both local nuisance models.
        ylags, dylags : int, default 0
            Predetermined outcome-level and outcome-change lags included in
            both nuisance bases. Placebo-overlapping changes are omitted and
            recorded rather than mechanically fitting a lead for propensity
            and doubly robust methods. The RA benchmark retains the Dube et al.
            convention so it remains numerically comparable with ``LPDID``.
        absorb : list of str, optional
            Categorical factors expanded into a deterministic dummy basis for
            both nuisance models.
        post_pooled, pre_pooled : int or length-2 tuple, optional
            Diff-diff-style custom pooled windows. When omitted, the public
            pre/post rows use the complete requested event-study windows.
        only_event, only_pooled : bool, default False
            Restrict the public result surface while retaining the complete
            internal calculation needed for valid aggregates.
        first_treat : str, optional
            First-treatment period column (0 for never-treated). This is an
            advanced alternative to supplying the observed treatment path.
        ps_covariates, or_covariates : list of str, optional
            Advanced overrides for the propensity-score and outcome-regression
            bases. When omitted, each falls back to ``covariates``.
        cross_fit_fold : str, optional
            Column with a predeclared outer fold for DR-CrossFit. The integer
            labels must range from 0 to ``cross_fit_folds - 1`` and be constant
            within the original inference cluster across all dates.

        Returns
        -------
        DRLPDIDResults
            Result object with ``event_study`` (including simultaneous CIs
            when ``inference='multiplier'``), ``scalars``, and
            ``print_summary()``.
        """
        if survey_design is not None:
            raise NotImplementedError(
                "survey_design is not certified for semiparametric DRLPDID."
            )
        if only_event and only_pooled:
            raise ValueError("only_event and only_pooled cannot both be True.")
        if cross_fit_fold is not None:
            if self._family != "crossfit" or self.inference == "cluster_bootstrap":
                raise ValueError("cross_fit_fold requires DR-CrossFit with cluster or multiplier inference.")
            if cross_fit_fold == "_dr_crossfit_fold":
                raise ValueError("Use a different name for the input cross_fit_fold column.")
            check_columns(data, [cross_fit_fold])
        for name, value in (("ylags", ylags), ("dylags", dylags)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if dylags and self.n_lagged_outcome_changes:
            raise ValueError(
                "Use fit(..., dylags=) or the legacy constructor "
                "outcome_change_lags=, not both."
            )
        resolved_dylags = int(dylags or self.n_lagged_outcome_changes)
        pooled_pre_horizons = self._resolve_pooled_horizons(
            pre_pooled, kind="pre"
        )
        pooled_post_horizons = self._resolve_pooled_horizons(
            post_pooled, kind="post"
        )
        if pre_pooled is not None and not pooled_pre_horizons and not only_event:
            raise ValueError(
                "pooled pre window is empty; use only_event=True or request "
                "at least one lead before h=-1."
            )
        if post_pooled is not None and self.policy_window is not None:
            raise ValueError(
                "Use fit(..., post_pooled=) or the legacy constructor "
                "aggregate_window=, not both."
            )

        covariates = list(covariates or [])
        absorb = list(absorb or [])
        data_for_fit = data
        absorbed_dummy_columns: list[str] = []
        if absorb:
            missing_columns = [column for column in absorb if column not in data]
            if missing_columns:
                raise ValueError(f"Absorbed columns not found: {missing_columns}")
            data_for_fit = data.copy()
            for factor_number, column in enumerate(absorb):
                values = data_for_fit[column]
                dummies = pd.get_dummies(
                    values,
                    prefix=f"__pyd_dr_absorb_{factor_number}",
                    drop_first=True,
                    dtype=float,
                )
                if not dummies.empty:
                    dummies.loc[values.isna(), :] = float("nan")
                    data_for_fit = pd.concat([data_for_fit, dummies], axis=1)
                    absorbed_dummy_columns.extend(dummies.columns.astype(str))
            covariates.extend(absorbed_dummy_columns)

        resolved_ps_covariates = (
            None if ps_covariates is None
            else list(ps_covariates) + absorbed_dummy_columns
        )
        resolved_or_covariates = (
            None if or_covariates is None
            else list(or_covariates) + absorbed_dummy_columns
        )

        if self.design == "absorbing" and first_treat is None and treatment is None:
            raise ValueError(
                "Absorbing treatment requires either first_treat or the "
                "observed binary treatment path."
            )
        if self.design == "switching" and treatment is None:
            raise ValueError(
                "design='switching' requires the observed binary treatment path."
            )
        if self.cluster is not None:
            check_columns(data_for_fit, [self.cluster])
            if data_for_fit[self.cluster].isna().any():
                raise ValueError("The cluster column contains missing values.")
            unit_to_cluster = data_for_fit.groupby(unit, sort=False)[self.cluster].nunique(
                dropna=False
            )
            if (unit_to_cluster != 1).any():
                raise ValueError(
                    "Each panel unit must belong to exactly one inference cluster."
                )

        # The original-sample analytic influence surfaces are retained for
        # every inference mode. Cluster-bootstrap refits still skip influence
        # construction, but the fitted result remains auditable and exposes
        # both analytic contributions and the active bootstrap covariance.
        compute_influence = True
        core = self._fit_core(
            data_for_fit, outcome, unit, time, first_treat, treatment, covariates,
            compute_influence=compute_influence,
            _ps_covariates=resolved_ps_covariates,
            _or_covariates=resolved_or_covariates,
            _n_lagged_outcome_changes=resolved_dylags,
            _n_lagged_outcome_levels=int(ylags),
            _absorbed_columns=absorb,
            _pooled_pre_horizons=pooled_pre_horizons,
            _pooled_post_horizons=pooled_post_horizons,
            _cross_fit_fold=cross_fit_fold,
        )
        event_df = core["event_study"].copy()
        scalars = core["scalars"].copy()
        (
            unit_influence,
            cluster_influence,
            analytic_event_vcov,
        ) = build_event_inference_surfaces(
            event_df,
            self.base_period,
            core["psi_by_h"],
            core["cluster_universe"],
            core.get("psi_by_unit_h"),
            core.get("unit_universe"),
        )
        active_event_vcov = analytic_event_vcov.copy()
        bootstrap_draws = pd.DataFrame()
        unavailable_horizons = core["metadata"]["inference_unavailable_horizons"]
        unavailable_scalars = core["metadata"]["inference_unavailable_scalars"]
        failed_aggregates = core["metadata"]["failed_aggregates"]

        if self.inference == "multiplier":
            rng = np.random.default_rng(self.seed)
            event_df = event_df.sort_values("horizon").reset_index(drop=True)
            event_df["multiplier_ci_lower"] = np.nan
            event_df["multiplier_ci_upper"] = np.nan
            event_df["multiplier_p_value"] = np.nan
            event_df["sim_ci_lower"] = np.nan
            event_df["sim_ci_upper"] = np.nan
            band_mask = (
                np.isfinite(event_df["estimate"])
                & np.isfinite(event_df["se"])
                & (event_df["se"] > 0)
            )
            band_es = event_df.loc[band_mask].copy()
            band_horizons = [int(h) for h in band_es["horizon"].tolist()]
            if band_horizons:
                Psi = np.column_stack([
                    core["psi_by_h"][h].reindex(
                        core["cluster_universe"], fill_value=0.0
                    ).to_numpy(dtype=float)
                    for h in band_horizons
                ])
                mb = run_multiplier_bootstrap(
                    band_es["estimate"].to_numpy(dtype=float),
                    Psi, band_es["se"].to_numpy(dtype=float),
                    self.n_bootstrap, self.bootstrap_weights, self.alpha, rng,
                )
                event_df.loc[band_mask, "multiplier_ci_lower"] = mb["ci_lower"]
                event_df.loc[band_mask, "multiplier_ci_upper"] = mb["ci_upper"]
                event_df.loc[band_mask, "multiplier_p_value"] = mb["p_values"]
                if not unavailable_horizons:
                    event_df.loc[band_mask, "sim_ci_lower"] = mb["sim_ci_lower"]
                    event_df.loc[band_mask, "sim_ci_upper"] = mb["sim_ci_upper"]
            core["metadata"].update({
                "multiplier": {
                    "critical_value": (
                        mb["cband_crit"] if band_horizons and not unavailable_horizons else np.nan
                    ),
                    "weight_type": self.bootstrap_weights,
                    "n_bootstrap": self.n_bootstrap,
                    "seed": self.seed,
                    "simultaneous_band_horizons": () if unavailable_horizons else tuple(band_horizons),
                    "pointwise_horizons": tuple(band_horizons),
                }
            })
            if not scalars.empty:
                scalars["multiplier_ci_lower"] = np.nan
                scalars["multiplier_ci_upper"] = np.nan
                scalars["multiplier_p_value"] = np.nan
                scalar_bootstrapped: list[str] = []
                for idx, row in scalars.iterrows():
                    term = str(row["term"])
                    psi = core["psi_by_scalar"].get(term)
                    se = float(row["se"])
                    if psi is None or not np.isfinite(se) or se <= 0:
                        continue
                    mb_scalar = run_multiplier_bootstrap(
                        np.asarray([float(row["estimate"])]),
                        psi.reindex(
                            core["cluster_universe"], fill_value=0.0
                        ).to_numpy(dtype=float)[:, None],
                        np.asarray([se]),
                        self.n_bootstrap,
                        self.bootstrap_weights,
                        self.alpha,
                        rng,
                    )
                    scalars.loc[idx, "multiplier_ci_lower"] = mb_scalar["ci_lower"][0]
                    scalars.loc[idx, "multiplier_ci_upper"] = mb_scalar["ci_upper"][0]
                    scalars.loc[idx, "multiplier_p_value"] = mb_scalar["p_values"][0]
                    scalar_bootstrapped.append(term)
                core["metadata"]["multiplier"]["scalar_terms"] = tuple(
                    scalar_bootstrapped
                )

        bootstrap_scalars = [
            row.term for row in scalars.itertuples(index=False)
            if np.isfinite(row.estimate) and row.term not in unavailable_scalars
        ]
        bootstrap_has_target = (
            bool(bootstrap_scalars)
            or (
                event_df["horizon"].ne(self.base_period)
                & np.isfinite(event_df["estimate"])
                & ~event_df["horizon"].isin(unavailable_horizons)
            ).any()
        )
        if self.inference == "cluster_bootstrap" and (
            bootstrap_has_target
            or not (unavailable_horizons or unavailable_scalars or failed_aggregates)
        ):
            rng = np.random.default_rng(self.seed)
            original = {
                "event_index": [
                    h for h in event_df["horizon"] if h not in unavailable_horizons
                ],
                "event_hat": dict(zip(event_df["horizon"], event_df["estimate"])),
                "event_covariance_horizons": [
                    int(row["horizon"])
                    for _, row in event_df.iterrows()
                    if int(row["horizon"]) != self.base_period
                    and np.isfinite(row["estimate"])
                    and np.isfinite(row["se"])
                ],
                "scalar_terms": bootstrap_scalars,
                "scalar_hat": (
                    dict(zip(scalars["term"], scalars["estimate"]))
                    if "term" in scalars else {}
                ),
            }

            def _refit(boot_df):
                fitted = self._fit_core(
                    boot_df, outcome, unit, time, first_treat, treatment,
                    covariates, compute_influence=False,
                    _ps_covariates=resolved_ps_covariates,
                    _or_covariates=resolved_or_covariates,
                    _n_lagged_outcome_changes=resolved_dylags,
                    _n_lagged_outcome_levels=int(ylags),
                    _absorbed_columns=absorb,
                    _pooled_pre_horizons=pooled_pre_horizons,
                    _pooled_post_horizons=pooled_post_horizons,
                )
                return {
                    "event_study": fitted["event_study"],
                    "scalars": fitted["scalars"],
                }

            boot = run_cluster_bootstrap(
                _refit,
                data_for_fit.copy(),
                self.cluster or unit,
                self.n_bootstrap,
                self.alpha,
                rng,
                original,
                min_success_rate=self.min_bootstrap_success,
                panel_unit=unit,
            )
            for frame_name, boot_name, key in (
                ("event", "event_boot", "horizon"),
                ("scalar", "scalar_boot", "term"),
            ):
                frame = event_df if frame_name == "event" else scalars
                if frame.empty or key not in frame:
                    continue
                merged = frame.merge(
                    boot[boot_name], on=key, how="left", suffixes=("", "_bootstrap")
                )
                for column in ("se", "ci_lower", "ci_upper", "p_value", "t_stat"):
                    boot_column = f"{column}_bootstrap"
                    if boot_column in merged:
                        merged[column] = merged[boot_column]
                        merged.drop(columns=[boot_column], inplace=True)
                if frame_name == "event":
                    event_df = merged
                else:
                    scalars = merged
            if "horizon" in event_df:
                reference = event_df["horizon"].eq(self.base_period)
                for column in (
                    "se", "t_stat", "p_value", "ci_lower", "ci_upper",
                    "df", "critical_value",
                ):
                    if column in event_df:
                        event_df.loc[reference, column] = np.nan
            core["metadata"]["cluster_bootstrap"] = {
                "n_requested": boot["n_requested"],
                "n_successful": boot["n_successful"],
                "n_joint_event_successful": boot["n_joint_event_successful"],
                "success_rate": boot["success_rate"],
                "failures": boot["failures"],
                "interval": "percentile",
                "seed": self.seed,
            }
            bootstrap_draws = boot["event_draws"].copy()
            active_event_vcov = pd.DataFrame(
                np.nan,
                index=analytic_event_vcov.index,
                columns=analytic_event_vcov.columns,
                dtype=float,
            )
            if not boot["event_vcov"].empty:
                hs = list(boot["event_vcov"].index)
                active_event_vcov.loc[hs, hs] = boot["event_vcov"].to_numpy(
                    dtype=float
                )
        elif self.inference == "cluster_bootstrap":
            core["metadata"]["cluster_bootstrap"] = {
                "n_requested": self.n_bootstrap,
                "n_successful": 0,
                "n_joint_event_successful": 0,
                "skipped_reason": "no_target_with_available_inference",
                "seed": self.seed,
            }

        for frame in (event_df, scalars):
            if not frame.empty:
                frame["coefficient"] = frame["estimate"]
                frame["conf_low"] = frame["ci_lower"]
                frame["conf_high"] = frame["ci_upper"]
        event_study_stable = pd.DataFrame()
        if only_event:
            scalars = scalars.iloc[0:0].copy()
        if only_pooled:
            event_df = event_df.iloc[0:0].copy()
            empty_surface = pd.DataFrame(dtype=float)
            unit_influence = empty_surface.copy()
            cluster_influence = empty_surface.copy()
            analytic_event_vcov = empty_surface.copy()
            active_event_vcov = empty_surface.copy()
            bootstrap_draws = empty_surface.copy()

        small_sample_details = build_small_sample_details(
            core["event_study"],
            self.base_period,
            self.small_sample_correction,
            self.inference,
            core["metadata"].get("nuisance_diagnostics", {}),
        )
        if only_pooled:
            small_sample_details = small_sample_details.iloc[0:0].copy()
        covariance_source = (
            "paired_cluster_bootstrap"
            if self.inference == "cluster_bootstrap" else "cluster_sandwich"
        )
        if unavailable_horizons and not np.isfinite(active_event_vcov.to_numpy(dtype=float)).any():
            covariance_source = "unavailable"
        core["metadata"]["event_study_vcov_source"] = covariance_source
        core["metadata"]["influence_function_level"] = {
            "unit": unit,
            "cluster": self.cluster or unit,
            "finite_sample_scaling": "active analytic CR1 scaling",
        }

        result = DRLPDIDResults(
            estimator_name=core["metadata"]["estimator_label"],
            n_obs=core["n_obs"],
            n_treated_units=core["n_treated_units"],
            n_control_units=core["n_control_units"],
            n_cohorts=core["n_cohorts"],
            n_periods=core["n_periods"],
            base_period=self.base_period,
            clean_control=self.clean_control,
            effect_stabilization=self.effect_stabilization,
            anticipation=self.anticipation,
            inference=self.inference,
            alpha=self.alpha,
            event_study=event_df,
            event_study_stable=event_study_stable,
            scalars=scalars,
            metadata=core["metadata"],
            estimation_method=self.estimation_method,
            dr_method=self.dr_method,
            covariates=core["metadata"].get("covariates", list(covariates or [])),
            target_estimand="ATT",
            _event_study_vcov=active_event_vcov,
            _analytic_event_study_vcov=analytic_event_vcov,
            _influence_functions=unit_influence,
            _cluster_influence_functions=cluster_influence,
            _bootstrap_draws=bootstrap_draws,
            _small_sample_correction_details=small_sample_details,
        )
        self.results_ = result
        self.is_fitted_ = True
        return result


# ---------------------------------------------------------------------------
# Shared row helpers (also used by lpdid.py via direct call)
# ---------------------------------------------------------------------------

def _nan_row(h: int) -> dict:
    return {
        "horizon": int(h),
        "estimate": np.nan, "se": np.nan,
        "t_stat": np.nan, "p_value": np.nan,
        "ci_lower": np.nan, "ci_upper": np.nan,
        "n_event_rows": 0, "n_event_units": 0,
        "n_control_rows": 0, "n_control_units": 0,
        "n_reference_dates": 0,
    }


def _make_row(
    h: int,
    est: float,
    se: float,
    alpha: float,
    n_clusters: int,
    counts: Optional[dict] = None,
) -> dict:
    row = {
        "horizon": int(h),
        "estimate": est,
        "se": se,
        **analytic_cluster_inference(est, se, alpha, n_clusters),
    }
    if counts:
        row.update(counts)
    return row
