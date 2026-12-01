import numpy as np
import pandas as pd
import pytest
from scipy.optimize import root

from pydrlpdid import DRLPDID
from pydrlpdid.drlpdid import _compute_dr_improved

from test_formal_api import absorbing_panel


def test_outcome_regression_validates_choices_and_methods():
    with pytest.raises(ValueError, match="outcome_regression"):
        DRLPDID(estimation_method="dr-ipt", outcome_regression="invalid")
    with pytest.raises(ValueError, match="outcome_regression"):
        DRLPDID(estimation_method="ra", outcome_regression="wls")


@pytest.mark.parametrize("method", ["dr-ipt", "dr-ab-ipt"])
@pytest.mark.parametrize("switching", [False, True])
def test_default_wls_and_explicit_ols_in_public_fit(method, switching):
    data = absorbing_panel().assign(state=lambda df: df["id"] // 4)
    options = dict(estimation_method=method, horizons=(-1, 1), cluster="state")
    design = {"first_treat": "g"}
    if switching:
        reversals = data["g"].gt(0) & data["id"].mod(2).eq(0) & data["time"].ge(data["g"] + 2)
        data.loc[reversals, "w"] = 0
        data.loc[reversals, "y"] -= 2.0
        options.update(design="switching", stabilization_window=2)
        design = {"treatment": "w"}
    if method == "dr-ab-ipt":
        options["balance_penalty_rate"] = (1.0, 0.75)
    fit_options = dict(outcome="y", unit="id", time="time", covariates=["x"], **design)

    default = DRLPDID(**options).fit(data, **fit_options)
    wls = DRLPDID(**options, outcome_regression="wls").fit(data, **fit_options)
    ols = DRLPDID(**options, outcome_regression="ols").fit(data, **fit_options)

    assert default.metadata["outcome_regression"] == wls.metadata["outcome_regression"] == "wls"
    assert ols.metadata["outcome_regression"] == "ols"
    pd.testing.assert_frame_equal(default.event_study, wls.event_study)
    pd.testing.assert_frame_equal(default.event_study_vcov, wls.event_study_vcov)
    for result in (wls, ols):
        event = result.event_study.set_index("horizon").loc[[0, 1]]
        influence = result.cluster_influence_functions.loc[:, [0, 1]].to_numpy()
        assert np.isfinite(event[["estimate", "se"]].to_numpy()).all()
        np.testing.assert_allclose(event["se"]**2, (influence**2).sum(axis=0), atol=1e-12)


@pytest.mark.parametrize("regression", ["ols", "wls"])
def test_approximate_regression_cluster_influence_matches_weighted_refits(regression):
    # This deterministic fixture contains repeated clusters and two calendar cells.
    index = np.arange(72)
    cluster = np.tile(np.arange(36), 2)
    dates = np.repeat([3, 8], 36)
    x = np.sin(index * 0.9)
    z = np.cos(index * 0.4)
    treated = (x + 0.2 * z > 0.35) | (index % 7 == 0)
    y = 0.07 * dates + 0.6 * x + 0.8 * treated + np.cos(index * 0.7) + x**2
    local = pd.DataFrame(dict(cluster=cluster, time=dates, x=x, z=z,
                              D_local=treated.astype(int), outcome_local=y))
    penalty = 0.10
    result = _compute_dr_improved(local, unit="cluster", time="time", ps_controls=["x", "z"],
                                  or_controls=["x"], ps_clip=None, ps_with_time_fe=True,
                                  ps_time_varying_slopes=False, compute_influence=True,
                                  balance_penalty=penalty, outcome_regression=regression)

    q = np.column_stack((np.ones(len(y)), dates == 8, x, z))
    design = q[:, :3]
    controls = ~treated

    def estimate(case_weights):
        centered = q - np.average(q, axis=0, weights=case_weights)
        variance = np.average(centered**2, axis=0, weights=case_weights)
        variance[:2] = 0.0  # Calendar margins are balanced without penalty.

        def score(coefficient):
            odds = np.exp(q @ coefficient)
            balance = q.T @ (case_weights * (treated - controls * odds))
            return balance / case_weights.sum() - penalty * variance * coefficient

        solved = root(score, np.zeros(q.shape[1]), tol=1e-11)
        assert np.max(np.abs(score(solved.x))) < 1e-10
        odds = np.exp(q[controls] @ solved.x)
        control_weights = case_weights[controls] * odds
        regression_weights = control_weights if regression == "wls" else case_weights[controls]
        sqrt_weights = np.sqrt(regression_weights)
        coefficients = np.linalg.lstsq(
            sqrt_weights[:, None] * design[controls], sqrt_weights * y[controls], rcond=None
        )[0]
        residual = y - design @ coefficients
        return (np.average(residual[treated], weights=case_weights[treated])
                - np.average(residual[controls], weights=control_weights))

    assert result["estimate"] == pytest.approx(estimate(np.ones(len(y))), abs=1e-8)
    step = 1e-4
    numerical = []
    for label in result["psi_by_cluster"].index:
        shift = step * (cluster == label)
        numerical.append((estimate(1 + shift) - estimate(1 - shift)) / (2 * step))
    np.testing.assert_allclose(result["psi_by_cluster"], numerical, atol=2e-8, rtol=1e-6)
    assert result["se"] == pytest.approx(np.linalg.norm(numerical), abs=2e-8)
