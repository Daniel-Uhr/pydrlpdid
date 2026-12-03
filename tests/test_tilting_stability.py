from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.special import softmax

from pydrlpdid import DRLPDID
from pydrlpdid._inference import stacked_influence
from pydrlpdid.drlpdid import IPTConvergenceError, _compute_dr_improved


def repeated_control_stack():
    # The same six original control states occur at two dates. Treated states
    # are distinct, and the outcome basis is richer than the tilting basis.
    date = np.repeat([10, 12], 8)
    state = np.r_[np.arange(8), np.arange(6), 8, 9]
    treated = np.tile([0, 0, 0, 0, 0, 0, 1, 1], 2)
    x = np.array([
        -2, -1, 0, 0.5, 1, 2, 0.2, 1.4,
        -2.5, -0.8, -0.15, 0.7, 1.8, 2.2, 0.3, 0.9,
    ])
    z = np.array([
        -0.8, 0.4, 1.3, -0.9, 0.1, 0.7, 1.2, -0.1,
        0.1, -0.6, 0.5, -0.7, 1.1, 0.9, 0.05, 0.8,
    ])
    y = 0.1 * date + 0.7 * x - 0.9 * z + 0.15 * (x + 0.3) ** 2 + (1 + 0.2 * z) * treated
    return pd.DataFrame({"state": state, "date": date, "D_local": treated,
                         "outcome_local": y, "x": x, "z": z})


def profile_reference(frame, penalty, case_weights):
    """Solve one slope independently after imposing the control mass by date."""
    treated = frame.D_local.to_numpy(dtype=bool)
    controls = ~treated
    x, z, y = (frame[column].to_numpy() for column in ("x", "z", "outcome_local"))
    second_date = frame.date.to_numpy() == frame.date.max()
    date_cells = (~second_date, second_date)
    x_variance = np.average((x - np.average(x, weights=case_weights)) ** 2, weights=case_weights)

    def weights_for(slope):
        weights = np.zeros(len(frame))
        for cell in date_cells:
            positions = cell & controls
            mass = case_weights[cell & treated].sum()
            weights[positions] = mass * softmax(np.log(case_weights[positions]) + slope * x[positions])
        return weights

    def score(slope):
        weighted_control_x = weights_for(slope) @ x
        treated_x = case_weights[treated] @ x[treated]
        return (weighted_control_x - treated_x) / case_weights.sum() + penalty * x_variance * slope

    weights = weights_for(brentq(score, -10.0, 10.0, xtol=1e-14))
    or_design = np.column_stack([np.ones(len(frame)), second_date, x, z])
    root_weight = np.sqrt(weights[controls])
    weighted_design = root_weight[:, None] * or_design[controls]
    beta, _, rank, _ = np.linalg.lstsq(weighted_design, root_weight * y[controls], rcond=None)
    residual = y - or_design @ beta
    att = np.average(residual[treated], weights=case_weights[treated]) - np.average(residual, weights=weights)
    return att, weights, rank


def fit_local(frame, penalty):
    return _compute_dr_improved(
        frame, "state", "date", ps_controls=["x"], or_controls=["x", "z"],
        ps_clip=None, ps_with_time_fe=True, ps_time_varying_slopes=False,
        compute_influence=True, balance_penalty=penalty, outcome_regression="wls",
    )


def test_target_sandwich_refines_a_rejected_first_solve(monkeypatch):
    jacobian = np.diag([2., 4.])
    target = np.ones(2)
    moments = np.array([[1., 4.], [-1., -4.]])
    solve = np.linalg.solve
    right_hand_sides = []

    def solve_with_initial_roundoff(matrix, rhs):
        solution = solve(matrix, rhs)
        if rhs.ndim == 1:
            right_hand_sides.append(rhs.copy())
            if len(right_hand_sides) == 1:
                # Make the first solve fail the componentwise certification.
                solution[1] += 1e-11
        return solution

    monkeypatch.setattr(np.linalg, "solve", solve_with_initial_roundoff)
    result = stacked_influence(
        np.zeros(2), lambda _: moments, np.arange(2),
        target_grad=lambda _: target, analytic_jacobian=jacobian,
    )

    assert len(right_hand_sides) == 2
    np.testing.assert_allclose(result["psi"].ravel(), [-.75, .75], rtol=0, atol=1e-14)
    np.testing.assert_allclose(result["covariance"], [[1.125]], rtol=0, atol=1e-14)


@pytest.mark.parametrize("penalty", [0.0, 0.02])
def test_tilting_matches_independent_root_and_state_weight_derivative(penalty):
    frame = repeated_control_stack()
    fit = fit_local(frame, penalty)
    one = np.ones(len(frame))
    point, weights, rank = profile_reference(frame, penalty, one)
    state_weight = pd.Series(weights).groupby(frame.state).sum()
    row_ess = weights.sum() ** 2 / np.square(weights).sum()
    state_ess = weights.sum() ** 2 / np.square(state_weight).sum()

    assert rank == len(fit["or_retained_columns"]) == 4
    assert fit["estimate"] == pytest.approx(point, abs=2e-8)
    assert fit["control_weight_ess"] == pytest.approx(row_ess, rel=2e-8)
    assert fit["tilting_control_cluster_ess"] == pytest.approx(state_ess, rel=2e-8)
    assert fit["tilting_max_control_cluster_share"] == pytest.approx(state_weight.max() / weights.sum(), rel=2e-8)
    assert fit["tilting_treated_cluster_count"] == 4
    assert fit["tilting_control_cluster_count"] == 6
    assert state_ess < row_ess
    assert fit["sandwich_jacobian_rank"] == rank + 3 + 2  # PS coordinates and two means.
    assert np.isfinite(fit["tilting_or_weighted_condition"])
    assert np.isfinite(fit["sandwich_jacobian_raw_condition"])
    assert np.isfinite(fit["sandwich_jacobian_condition"])

    step = 1e-4
    derivative = {}
    for state in frame.state.unique():
        direction = step * frame.state.eq(state).to_numpy()
        plus = profile_reference(frame, penalty, one + direction)[0]
        minus = profile_reference(frame, penalty, one - direction)[0]
        derivative[state] = (plus - minus) / (2 * step)
    reference = pd.Series(derivative)
    np.testing.assert_allclose(fit["psi_by_cluster"].reindex(reference.index), reference, atol=2e-8, rtol=2e-7)
    assert fit["se"] == pytest.approx(np.linalg.norm(reference), abs=2e-8)


@pytest.mark.parametrize("penalty", [0.0, 0.02])
def test_tilting_point_and_cluster_scores_survive_change_of_units(penalty):
    frame = repeated_control_stack()
    original = fit_local(frame, penalty)
    scaled = fit_local(frame.assign(x=lambda d: 1000 * d.x + 35, z=lambda d: d.z / 100), penalty)
    assert scaled["estimate"] == pytest.approx(original["estimate"], abs=2e-8)
    assert scaled["tilting_control_cluster_ess"] == pytest.approx(original["tilting_control_cluster_ess"], rel=2e-8)
    np.testing.assert_allclose(scaled["psi_by_cluster"], original["psi_by_cluster"], atol=2e-8, rtol=2e-7)


@pytest.fixture(scope="module")
def terminal_bacon():
    data_path = Path(__file__).resolve().parents[1] / "data" / "bacon_example.dta"
    raw = pd.read_stata(data_path, convert_categoricals=False)
    status = raw.groupby("stfips").post.max()
    never = status.index[status.eq(0)]
    data = raw.loc[raw.stfips.isin(never) | raw["_nfd"].eq(1976)].copy()
    data = data.sort_values(["stfips", "year"])
    data["asmrh_l1"] = data.groupby("stfips").asmrh.shift(1)
    return data.assign(
        stfips=data.stfips.astype(int), year=data.year.astype(int), g=data["_nfd"].fillna(0).astype(int),
    ).dropna(subset=["asmrh_l1"])


def test_exact_tilting_still_rejects_a_disjoint_control_hull(terminal_bacon):
    entry = terminal_bacon.query("year == 1976").set_index("stfips")
    y = terminal_bacon.pivot(index="stfips", columns="year", values="asmrs")
    local = entry.assign(date=1976, D_local=entry.g.eq(1976).astype(int),
                         outcome_local=y[1995] - y[1975]).reset_index()
    assert local.query("D_local == 1").asmrh_l1.max() < local.query("D_local == 0").asmrh_l1.min()
    with pytest.raises(IPTConvergenceError):
        _compute_dr_improved(
            local, "stfips", "date", ps_controls=["asmrh_l1"], or_controls=["asmrh_l1"],
            ps_clip=None, ps_with_time_fe=True, ps_time_varying_slopes=False,
            compute_influence=False, balance_penalty=0.0, outcome_regression="wls",
        )


@pytest.mark.parametrize("inference", ["multiplier", "cluster_bootstrap"])
@pytest.mark.filterwarnings("ignore:Perfect separation or prediction detected")
def test_degenerate_terminal_cell_keeps_the_point_but_no_inference(terminal_bacon, inference):
    with pytest.warns(UserWarning, match="fixed balance penalty"):
        result = DRLPDID(
            estimation_method="dr-ab-ipt", horizons=(-1, 19),
            aggregate_window=(18, 19), post_aggregation="equal_horizon",
            balance_penalty=0.001, outcome_regression="wls", small_sample_correction="none",
            horizon_failure_policy="continue", cluster="stfips", inference=inference,
            n_bootstrap=99, seed=98, history_policy="observed", left_censoring="error",
        ).fit(terminal_bacon, outcome="asmrs", unit="stfips", time="year", first_treat="g", covariates=["asmrh_l1"])

    events = result.event_study.set_index("horizon")
    terminal = events.loc[19]
    assert terminal["estimate"] == pytest.approx(-112.472, abs=0.02)
    assert terminal["horizon_status"] == "point_only"
    assert terminal["inference_unavailable_reason"]
    assert 19 in result.metadata["inference_unavailable_horizons"]
    assert 19 not in result.metadata["failed_horizons"]
    diagnostics = result.metadata["nuisance_diagnostics"][19]
    assert diagnostics["tilting_treated_cluster_count"] == 1
    assert diagnostics["tilting_control_cluster_count"] == 5
    assert diagnostics["tilting_marginal_disjoint_reference_cells"] == 1
    assert diagnostics["tilting_max_control_cluster_share"] > 0.99
    assert terminal[["se", "p_value", "ci_lower", "ci_upper"]].isna().all()
    assert result.event_study_vcov.loc[19].isna().all()
    assert result.event_study_vcov[19].isna().all()
    assert result.influence_functions[19].isna().all()
    assert result.cluster_influence_functions[19].isna().all()
    post = result.aggregate("post", "equal_horizon")
    assert post["estimate"] == pytest.approx(events.loc[[18, 19], "estimate"].mean())
    assert post[["se", "p_value", "ci_lower", "ci_upper"]].isna().all()
    for col in ("sim_ci_lower", "sim_ci_upper"):
        if col in events:
            assert events.loc[events.index != -1, col].isna().all()


def test_pointwise_bootstrap_does_not_replace_the_missing_full_band():
    state = np.repeat(np.arange(8), 7)
    year = np.tile(np.arange(1, 8), 8)
    g = np.where(state >= 6, 4, 0)
    x = np.array([-2., -1., 0., 1., 2., 3., .6, 1.3])[state]
    y = 0.1 * year * x + np.sin(state + year) * 0.2 + 1.2 * ((g > 0) & (year >= g))
    panel = pd.DataFrame({"state": state, "year": year, "g": g, "x": x, "y": y})
    panel = panel.loc[~(panel.state.eq(7) & panel.year.eq(6))]
    with pytest.warns(UserWarning, match="fixed balance penalty"):
        result = DRLPDID(
            estimation_method="dr-ab-ipt", horizons=(-1, 2),
            post_aggregation="equal_horizon", balance_penalty=0.02,
            small_sample_correction="none", cluster="state", inference="multiplier",
            n_bootstrap=99, seed=102, history_policy="observed", left_censoring="error",
        ).fit(panel, outcome="y", unit="state", time="year", first_treat="g", covariates=["x"])

    events = result.event_study.set_index("horizon")
    assert events.loc[2, "horizon_status"] == "point_only"
    assert np.isfinite(events.loc[[0, 1], "multiplier_ci_lower"]).all()
    assert events.loc[[0, 1, 2], ["sim_ci_lower", "sim_ci_upper"]].isna().all().all()
    assert result.metadata["multiplier"]["pointwise_horizons"] == (0, 1)
    assert result.metadata["multiplier"]["simultaneous_band_horizons"] == ()
