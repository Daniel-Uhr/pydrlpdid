from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from ._panel_utils import p_value_two_sided
from ._errors import JacobianError


def multiplier_weights(
    n_bootstrap: int,
    n_clusters: int,
    weight_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a (B,G) matrix of multiplier weights."""
    weight_type = str(weight_type).lower()
    if weight_type == "rademacher":
        return rng.choice([-1.0, 1.0], size=(n_bootstrap, n_clusters))
    if weight_type == "mammen":
        sqrt5 = np.sqrt(5.0)
        val1 = -(sqrt5 - 1.0) / 2.0
        val2 = (sqrt5 + 1.0) / 2.0
        p1 = (sqrt5 + 1.0) / (2.0 * sqrt5)
        return rng.choice([val1, val2], size=(n_bootstrap, n_clusters), p=[p1, 1.0 - p1])
    if weight_type == "webb":
        values = np.array(
            [-np.sqrt(3.0 / 2.0), -1.0, -np.sqrt(1.0 / 2.0), np.sqrt(1.0 / 2.0), 1.0, np.sqrt(3.0 / 2.0)]
        )
        return rng.choice(values, size=(n_bootstrap, n_clusters))
    raise ValueError("weight_type must be one of {'rademacher','mammen','webb'}.")


def resample_clusters(
    df: pd.DataFrame,
    cluster_col: str,
    rng: np.random.Generator,
    panel_unit: Optional[str] = None,
) -> pd.DataFrame:
    """Paired cluster resampling with replacement and unique bootstrap IDs.

    When the inference cluster is coarser than the physical panel unit, every
    selected cluster brings all of its units.  Unit identifiers are relabelled
    within each bootstrap draw so that selecting the same cluster more than
    once does not create duplicate unit-time observations.
    """
    clusters = pd.Index(df[cluster_col].drop_duplicates())
    if len(clusters) == 0:
        return df.copy()
    sampled = rng.choice(clusters.to_numpy(), size=len(clusters), replace=True)
    pieces = []
    for b, cid in enumerate(sampled):
        part = df.loc[df[cluster_col] == cid].copy()
        if panel_unit is not None and panel_unit != cluster_col:
            part[panel_unit] = part[panel_unit].map(
                lambda value: f"boot_{b}_{value}"
            )
        part[cluster_col] = f"boot_{b}_{cid}"
        pieces.append(part)
    return pd.concat(pieces, axis=0, ignore_index=True)


def percentile_ci(draws: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Percentile confidence interval from bootstrap draws."""
    draws = np.asarray(draws, dtype=float)
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        return (np.nan, np.nan)
    return (
        float(np.percentile(draws, 100.0 * alpha / 2.0)),
        float(np.percentile(draws, 100.0 * (1.0 - alpha / 2.0))),
    )


def bootstrap_p_value(original_effect: float, centered_draws: np.ndarray) -> float:
    """Two-sided bootstrap p-value using centered draws."""
    centered_draws = np.asarray(centered_draws, dtype=float)
    centered_draws = centered_draws[np.isfinite(centered_draws)]
    if centered_draws.size == 0 or not np.isfinite(original_effect):
        return np.nan
    return float(np.mean(np.abs(centered_draws) >= abs(original_effect)))


def numeric_jacobian(moment_func, theta_hat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of mean moments."""
    theta_hat = np.asarray(theta_hat, dtype=float)
    g0 = np.asarray(moment_func(theta_hat), dtype=float)
    q = g0.shape[0]
    p = theta_hat.shape[0]
    A = np.zeros((q, p), dtype=float)
    for j in range(p):
        step = eps * max(1.0, abs(theta_hat[j]))
        tp = theta_hat.copy()
        tp[j] += step
        tm = theta_hat.copy()
        tm[j] -= step
        gp = np.asarray(moment_func(tp), dtype=float)
        gm = np.asarray(moment_func(tm), dtype=float)
        A[:, j] = (gp - gm) / (2.0 * step)
    return A


def _equilibrate_jacobian(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equilibrate rows and columns by invertible diagonal changes of scale."""
    balanced = matrix.copy()
    n = matrix.shape[0]
    left, right = np.ones(n), np.ones(n)
    for _ in range(20):
        row = np.max(np.abs(balanced), axis=1)
        row_step = np.divide(1.0, np.sqrt(row), out=np.ones(n), where=row > 0.0)
        left *= row_step
        balanced *= row_step[:, None]
        col = np.max(np.abs(balanced), axis=0)
        col_step = np.divide(1.0, np.sqrt(col), out=np.ones(n), where=col > 0.0)
        right *= col_step
        balanced *= col_step
    if not (np.all(np.isfinite(balanced)) and np.all(np.isfinite(left)) and np.all(np.isfinite(right))):
        raise JacobianError("Diagonal equilibration of the stacked Jacobian is non-finite.")
    return balanced, left, right


def _solve_equilibrated_target(A, balanced, left, right, target):
    """Solve A.T @ v = target and certify the solution in the original system."""
    transpose = A.T
    absolute_transpose = np.abs(transpose)
    absolute_target = np.abs(target)
    tolerance = 100 * np.finfo(float).eps
    v = left * np.linalg.solve(balanced.T, right * target)
    max_refinements = 3
    for refinements in range(max_refinements + 1):
        residual = target - transpose @ v
        reference = absolute_transpose @ np.abs(v) + absolute_target
        if not (np.isfinite(v).all() and np.isfinite(residual).all() and np.isfinite(reference).all()):
            break
        if np.all(np.abs(residual) <= tolerance * reference):
            return v
        if refinements < max_refinements:
            # Correct the residual in the original coordinates using the same
            # scaled system. This retains the original componentwise check.
            v += left * np.linalg.solve(balanced.T, right * residual)
    raise JacobianError("The equilibrated solve did not reproduce the target derivative.")


def stacked_influence(
    theta_hat: np.ndarray,
    moments_obs_func,
    cluster_ids,
    target_grad=None,
    eps: float = 1e-6,
    *,
    condition_limit: float = 1e12,
    unit_ids=None,
    analytic_jacobian: Optional[np.ndarray] = None,
) -> dict:
    """Compute the cluster sandwich for a just-identified moment system.

    The influence sign follows ``-A^{-1} score``. Singular or severely
    ill-conditioned Jacobians are errors rather than silently pseudo-inverted.
    The returned cluster contributions implement the uncorrected sandwich

    ``A^{-1} (sum_g S_g S_g') A^{-1}' / n^2``,

    where ``A`` is the Jacobian of the mean moments and ``S_g`` is the sum of
    observation-level moments in cluster ``g``.  Finite-sample corrections are
    deliberately applied by the estimator, after it has selected the relevant
    parameter count.  Returning the bread, meat, and covariance makes the
    inferential calculation auditable instead of exposing only a standard
    error.

    When an analytic derivative is provided, rank and conditioning are
    verified after invertible diagonal equilibration. The moments and their
    target contrast are kept in the original estimating system.
    """
    theta_hat = np.asarray(theta_hat, dtype=float)
    m_i = np.asarray(moments_obs_func(theta_hat), dtype=float)
    if m_i.ndim == 1:
        m_i = m_i[:, None]
    n, q = m_i.shape
    if n == 0:
        raise ValueError("The sample is empty for cluster-influence computation.")

    cluster_ids = pd.Series(cluster_ids).reset_index(drop=True)
    if unit_ids is None:
        unit_ids = cluster_ids.copy()
    else:
        unit_ids = pd.Series(unit_ids).reset_index(drop=True)
        if len(unit_ids) != n:
            raise ValueError("unit_ids must have one label per moment row.")
    scores = pd.DataFrame(m_i)
    scores["_cluster"] = cluster_ids.to_numpy()
    grouped = scores.groupby("_cluster", sort=False).sum()
    cluster_labels = grouped.index.to_list()
    S = grouped.to_numpy(dtype=float)

    analytic = analytic_jacobian is not None
    if analytic:
        A = np.asarray(analytic_jacobian, dtype=float)
    else:
        mean_moment = lambda th: np.asarray(moments_obs_func(th), dtype=float).mean(axis=0)
        A = numeric_jacobian(mean_moment, theta_hat, eps=eps)
    if A.shape != (q, len(theta_hat)) or q != len(theta_hat):
        raise JacobianError(
            f"Stacked system must be square for certified inference; got Jacobian {A.shape}."
        )
    if not np.all(np.isfinite(A)):
        raise JacobianError("The stacked Jacobian is non-finite.")
    if analytic:
        checked, left, right = _equilibrate_jacobian(A)
    else:
        checked = A
    singular_values = np.linalg.svd(checked, compute_uv=False)
    tol = np.finfo(float).eps * max(A.shape) * (singular_values[0] if singular_values.size else 0.0)
    rank = int(np.sum(singular_values > tol))
    min_sv = float(singular_values[-1]) if singular_values.size else 0.0
    cond = float(np.inf if min_sv == 0 else singular_values[0] / min_sv)
    details = {"jacobian_rank": rank, "jacobian_condition": cond}
    if analytic:
        details.update(jacobian_raw_condition=float(np.linalg.cond(A)),
                       jacobian_min_singular_value=min_sv)
    if rank < A.shape[0] or not np.isfinite(cond) or cond > condition_limit:
        error = JacobianError(
            f"Stacked Jacobian is singular or ill-conditioned: "
            f"rank={rank}/{A.shape[0]}, condition={cond:.3e}, "
            f"limit={condition_limit:.3e}, min_singular_value={min_sv:.3e}."
        )
        error.diagnostics = details
        raise error
    if analytic:
        Ainv = right[:, None] * np.linalg.solve(checked, np.diag(left))
        if not np.all(np.isfinite(Ainv)):
            error = JacobianError("The equilibrated Jacobian inverse is non-finite.")
            error.diagnostics = details
            raise error
    else:
        Ainv = np.linalg.inv(A)
    meat = (S.T @ S) / float(n ** 2)
    covariance_full = Ainv @ meat @ Ainv.T
    common = {
        "jacobian": A,
        "bread": Ainv,
        "meat": meat,
        "n_obs": int(n),
        "n_clusters": int(len(cluster_labels)),
        **details,
    }
    if target_grad is None:
        psi_obs = -(m_i @ Ainv.T) / n
        psi = -(S @ Ainv.T) / n
        unit_frame = pd.DataFrame(psi_obs)
        unit_frame["_unit"] = unit_ids.to_numpy()
        unit_grouped = unit_frame.groupby("_unit", sort=False).sum()
        return {
            "cluster_labels": cluster_labels,
            "psi": psi,
            "unit_labels": unit_grouped.index.to_list(),
            "psi_by_unit": unit_grouped.to_numpy(dtype=float),
            "covariance": covariance_full,
            **common,
        }

    g = np.asarray(target_grad(theta_hat), dtype=float).reshape(-1, 1)
    if analytic:
        try:
            v = _solve_equilibrated_target(A, checked, left, right, g[:, 0])
        except JacobianError as error:
            error.diagnostics = details
            raise
    else:
        v = (Ainv.T @ g).reshape(-1)
    psi_obs = -(m_i @ v) / n
    psi_tau = -(S @ v) / n
    unit_frame = pd.DataFrame({
        "_unit": unit_ids.to_numpy(),
        "_psi": psi_obs,
    })
    unit_grouped = unit_frame.groupby("_unit", sort=False)["_psi"].sum()
    covariance_target = np.array([[psi_tau @ psi_tau]]) if analytic else g.T @ covariance_full @ g
    return {
        "cluster_labels": cluster_labels,
        "psi": psi_tau.reshape(-1, 1),
        "unit_labels": unit_grouped.index.to_list(),
        "psi_by_unit": unit_grouped.to_numpy(dtype=float).reshape(-1, 1),
        "covariance": covariance_target,
        "target_gradient": g.reshape(-1),
        **common,
    }


def se_from_influence(psi: np.ndarray) -> float:
    """Cluster-robust standard error from cluster-level influence values."""
    psi = np.asarray(psi, dtype=float).reshape(-1)
    if not np.all(np.isfinite(psi)):
        return np.nan
    return float(np.sqrt(np.sum(psi ** 2)))


def run_multiplier_bootstrap(
    tau_hat: np.ndarray,
    Psi: np.ndarray,
    se_h: np.ndarray,
    n_bootstrap: int,
    weight_type: str,
    alpha: float,
    rng: np.random.Generator,
) -> dict:
    """Multiplier bootstrap for the full event-study path with simultaneous bands."""
    tau_hat = np.asarray(tau_hat, dtype=float).reshape(-1)
    Psi = np.asarray(Psi, dtype=float)
    se_h = np.asarray(se_h, dtype=float).reshape(-1)
    G, H = Psi.shape
    if H != tau_hat.size:
        raise ValueError("Psi columns must match tau_hat length.")

    W = multiplier_weights(n_bootstrap, G, weight_type, rng)
    centered = W @ Psi
    draws = centered + tau_hat.reshape(1, -1)

    ci_lower = np.full(H, np.nan)
    ci_upper = np.full(H, np.nan)
    p_values = np.full(H, np.nan)
    for h in range(H):
        ci_lower[h], ci_upper[h] = percentile_ci(draws[:, h], alpha)
        p_values[h] = bootstrap_p_value(tau_hat[h], centered[:, h])

    studentized = centered / np.where(se_h > 0, se_h, np.nan)[None, :]
    with np.errstate(invalid="ignore"):
        sup_t = np.nanmax(np.abs(studentized), axis=1)
    cband_crit = float(np.nanquantile(sup_t, 1.0 - alpha)) if np.isfinite(sup_t).any() else np.nan
    sim_ci_lower = tau_hat - cband_crit * se_h
    sim_ci_upper = tau_hat + cband_crit * se_h

    return {
        "draws": draws,
        "se": se_h,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_values": p_values,
        "cband_crit": cband_crit,
        "sim_ci_lower": sim_ci_lower,
        "sim_ci_upper": sim_ci_upper,
        "weight_type": weight_type,
        "n_bootstrap": n_bootstrap,
    }


def run_cluster_bootstrap(
    fit_func,
    data: pd.DataFrame,
    cluster_col: str,
    n_bootstrap: int,
    alpha: float,
    rng: np.random.Generator,
    original_estimates: dict,
    min_success_rate: float = 0.90,
    panel_unit: Optional[str] = None,
) -> dict:
    """Paired cluster bootstrap for event-study paths and scalar summaries."""
    event_index = list(original_estimates["event_index"])
    scalar_terms = list(original_estimates["scalar_terms"])
    B_event = {k: [] for k in event_index}
    B_scalar = {k: [] for k in scalar_terms}

    failures: Counter[str] = Counter()
    n_successful = 0
    for _ in range(n_bootstrap):
        boot_df = resample_clusters(
            data, cluster_col, rng, panel_unit=panel_unit
        )
        try:
            boot = fit_func(boot_df)
        except Exception as exc:  # recorded, never silently treated as a draw
            failures[type(exc).__name__] += 1
            continue
        n_successful += 1
        es = boot["event_study"].set_index("horizon")
        scalar_df = boot.get("scalars", pd.DataFrame())
        sc = (
            scalar_df.set_index("term")
            if "term" in scalar_df.columns
            else pd.DataFrame(index=pd.Index([], name="term"))
        )
        for h in event_index:
            B_event[h].append(float(es.loc[h, "estimate"]) if h in es.index else np.nan)
        for term in scalar_terms:
            B_scalar[term].append(float(sc.loc[term, "estimate"]) if term in sc.index else np.nan)

    success_rate = n_successful / n_bootstrap if n_bootstrap else 0.0
    if success_rate < float(min_success_rate):
        detail = ", ".join(f"{k}={v}" for k, v in sorted(failures.items())) or "none recorded"
        raise RuntimeError(
            "Cluster bootstrap did not meet the required success rate: "
            f"{n_successful}/{n_bootstrap} ({success_rate:.1%}) successful; "
            f"required {float(min_success_rate):.1%}. Failures: {detail}."
        )

    event_draws = pd.DataFrame(B_event)
    active_event_index = list(
        original_estimates.get(
            "event_covariance_horizons",
            [
                h for h in event_index
                if np.isfinite(original_estimates["event_hat"].get(h, np.nan))
            ],
        )
    )
    if active_event_index:
        joint_mask = np.isfinite(
            event_draws[active_event_index].to_numpy(dtype=float)
        ).all(axis=1)
        joint_event_draws = event_draws.loc[joint_mask, active_event_index].copy()
    else:
        joint_event_draws = pd.DataFrame(index=event_draws.index)
    n_joint_valid = int(len(joint_event_draws))
    if active_event_index and n_joint_valid / n_bootstrap < float(min_success_rate):
        raise RuntimeError(
            "Cluster bootstrap has only "
            f"{n_joint_valid}/{n_bootstrap} jointly finite event-study paths, "
            "below min_success_rate."
        )

    event_rows = []
    for h in event_index:
        draws = (
            joint_event_draws[h].to_numpy(dtype=float)
            if h in active_event_index
            else np.asarray(B_event[h], dtype=float)
        )
        n_valid = int(np.isfinite(draws).sum())
        if not np.isfinite(original_estimates["event_hat"][h]):
            event_rows.append({
                "horizon": h, "se": np.nan, "ci_lower": np.nan,
                "ci_upper": np.nan, "p_value": np.nan, "t_stat": np.nan,
                "n_bootstrap_valid": n_valid,
            })
            continue
        if h in active_event_index and n_valid / n_bootstrap < float(min_success_rate):
            raise RuntimeError(
                f"Cluster bootstrap horizon h={h} has only {n_valid}/{n_bootstrap} "
                "finite estimates, below min_success_rate."
            )
        se = float(np.nanstd(draws, ddof=1)) if n_valid > 1 else np.nan
        lo, hi = percentile_ci(draws, alpha)
        p = bootstrap_p_value(original_estimates["event_hat"][h], draws - np.nanmean(draws))
        t = original_estimates["event_hat"][h] / se if np.isfinite(se) and se > 0 else np.nan
        event_rows.append({"horizon": h, "se": se, "ci_lower": lo, "ci_upper": hi, "p_value": p, "t_stat": t, "n_bootstrap_valid": n_valid})

    scalar_rows = []
    for term in scalar_terms:
        draws = np.asarray(B_scalar[term], dtype=float)
        n_valid = int(np.isfinite(draws).sum())
        if n_valid / n_bootstrap < float(min_success_rate):
            raise RuntimeError(
                f"Cluster bootstrap scalar {term!r} has only "
                f"{n_valid}/{n_bootstrap} finite estimates, below "
                "min_success_rate."
            )
        se = float(np.nanstd(draws, ddof=1)) if n_valid > 1 else np.nan
        lo, hi = percentile_ci(draws, alpha)
        p = bootstrap_p_value(original_estimates["scalar_hat"][term], draws - np.nanmean(draws))
        t = original_estimates["scalar_hat"][term] / se if np.isfinite(se) and se > 0 else np.nan
        scalar_rows.append({"term": term, "se": se, "ci_lower": lo, "ci_upper": hi, "p_value": p, "t_stat": t, "n_bootstrap_valid": n_valid})

    if len(active_event_index) == 0:
        event_vcov = pd.DataFrame(dtype=float)
    elif n_joint_valid <= 1:
        event_vcov = pd.DataFrame(
            np.nan,
            index=pd.Index(active_event_index, name="horizon"),
            columns=pd.Index(active_event_index, name="horizon"),
        )
    else:
        covariance = np.atleast_2d(
            np.cov(joint_event_draws.to_numpy(dtype=float), rowvar=False, ddof=1)
        )
        event_vcov = pd.DataFrame(
            covariance,
            index=pd.Index(active_event_index, name="horizon"),
            columns=pd.Index(active_event_index, name="horizon"),
        )

    return {
        "event_boot": pd.DataFrame(
            event_rows,
            columns=["horizon", "se", "ci_lower", "ci_upper", "p_value", "t_stat", "n_bootstrap_valid"],
        ),
        "scalar_boot": pd.DataFrame(
            scalar_rows,
            columns=["term", "se", "ci_lower", "ci_upper", "p_value", "t_stat", "n_bootstrap_valid"],
        ),
        "n_requested": int(n_bootstrap),
        "n_successful": int(n_successful),
        "n_joint_event_successful": int(n_joint_valid),
        "success_rate": float(success_rate),
        "failures": dict(failures),
        "event_draws": joint_event_draws.reset_index(drop=True),
        "event_vcov": event_vcov,
    }

