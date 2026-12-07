"""Public regression tests for cohort propensity and normalization in 0.12."""
import numpy as np
import pandas as pd
import pytest

from pydrlpdid import DRLPDID
from pydrlpdid.drlpdid import (
    _compute_dr_generic,
    _fit_or_ols_controls,
    _fit_ps_logit,
)


def panel(switching):
    rng = np.random.default_rng(2718)
    groups = np.repeat(np.arange(4), [64, 31, 39, 41])
    covariates = rng.normal(size=len(groups)) + np.take([0, 0.45, -0.55, 0.15], groups)
    treatment_dates = {0: (), 1: tuple(range(4, 12)), 2: tuple(range(8, 12)),
                       3: tuple(range(4, 12))}
    if switching:
        treatment_dates[1] = (4, 5)
        treatment_dates[2] = (9, 10, 11)
        treatment_dates[3] = (4, 5, 9, 10, 11)
    rows = []
    for unit, (g, x) in enumerate(zip(groups, covariates)):
        for year in range(1, 12):
            treated = int(year in treatment_dates[g])
            y0 = (year + x * np.sin(year / 2) + 0.08 * year * x**2
                  + rng.normal(scale=0.6))
            rows.append((unit, unit // 2, int(g), year, treated, x, y0 + (1 + x) * treated))
    return pd.DataFrame(rows, columns=["id", "region", "group", "year", "d", "x", "y"])


def fit(capture, data, switching, *, method="dr-ipw", **options):
    """Capture the single h=0 stack passed through the public API."""
    design = (dict(non_absorbing="effect_stabilization", stabilization_window=2,
                   switch_in="sustained", control_pool="untreated_only",
                   control_window="horizon", history_policy="observed")
              if switching else dict(control_group="never_treated"))
    model = DRLPDID(
        estimation_method=method, cluster="region", pre_window=1, post_window=0,
        small_sample_correction="none", post_aggregation="equal_horizon", **design, **options,
    )
    fit_one = model._fit_one

    def record(sample, *args, **kwargs):
        capture.append(sample.copy())
        return fit_one(sample, *args, **kwargs)

    model._fit_one = record
    result = model.fit(
        data, outcome="y", unit="id", time="year", treatment="d",
        covariates=["x"], only_event=True,
    )
    assert len(capture) == 1
    return result


@pytest.mark.parametrize("switching", [False, True])
def test_default_matches_separate_cohort_points_and_cluster_scores(switching):
    stack = []
    data = panel(switching)
    result = fit(stack, data, switching)
    sample = stack[0]
    if switching:
        reentry = sample.loc[sample["year"].eq(9) & sample["D_local"].eq(1)]
        assert reentry["id"].isin(data.loc[data["group"].eq(3), "id"]).sum() == 41
        assert sample.loc[sample["D_local"].eq(0), "_treat"].eq(0).all()
    assert sample["year"].nunique() == 2
    assert result.metadata["propensity_score"] == "cohort_interacted"
    assert result.metadata["dr_normalization"] == "cohort"
    assert result.metadata["or_slope_structure"] == "calendar_interacted"

    n_treated = int(sample["D_local"].sum())
    cohort_fits = []
    for _, cell in sample.groupby("year"):
        native = _compute_dr_generic(
            cell, "region", "year", ["x"], ["x"], None, True, False, True,
            panel_unit="id",
        )
        cohort_fits.append((cell, native, cell["D_local"].sum() / n_treated))
    target = sum(weight * native["estimate"] for _, native, weight in cohort_fits)
    actual = result.cluster_influence_functions[0]
    expected = pd.Series(0.0, index=actual.index)
    for cell, native, weight in cohort_fits:
        expected = expected.add(weight * native["psi_by_cluster"], fill_value=0)
        cluster_events = cell.groupby("region")["D_local"].sum()
        expected = expected.add(
            cluster_events * (native["estimate"] - target) / n_treated, fill_value=0,
        )

    event = result.event_study.set_index("horizon").loc[0]
    np.testing.assert_allclose(event["estimate"], target, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual, expected.reindex(actual.index), rtol=1e-6, atol=5e-9)
    np.testing.assert_allclose(event["se"], np.linalg.norm(expected), rtol=1e-6, atol=5e-9)


@pytest.mark.parametrize(
    "propensity_score, time_fe",
    [("cohort_fe", True), ("pooled", False)],
)
def test_ps_restrictions_keep_cohort_normalization_or_and_risk_sets(propensity_score, time_fe):
    data = panel(True)
    baseline, restricted = [], []
    default = fit(baseline, data, True)
    result = fit(restricted, data, True, propensity_score=propensity_score)
    pd.testing.assert_frame_equal(baseline[0], restricted[0])
    sample = restricted[0]
    assert result.metadata["propensity_score"] == propensity_score
    assert result.metadata["dr_normalization"] == "cohort"
    assert result.metadata["or_slope_structure"] == "calendar_interacted"

    _, probability = _fit_ps_logit(
        sample, "year", ["x"], None, add_time_fe=time_fe, time_varying_slopes=False,
    )
    _, predicted = _fit_or_ols_controls(
        sample, "year", ["x"], add_time_fe=True, time_varying_slopes=True,
    )
    work = sample.assign(
        residual=sample["outcome_local"].to_numpy() - predicted,
        odds=probability / (1 - probability),
    )
    point = 0.0
    for _, cell in work.groupby("year"):
        treated = cell.loc[cell["D_local"].eq(1)]
        control = cell.loc[cell["D_local"].eq(0)]
        difference = treated["residual"].mean() - np.average(
            control["residual"], weights=control["odds"],
        )
        point += len(treated) * difference / work["D_local"].sum()
    actual = result.event_study.set_index("horizon").loc[0, "estimate"]
    np.testing.assert_allclose(actual, point, rtol=1e-11, atol=1e-12)
    assert abs(actual - default.event_study.set_index("horizon").loc[0, "estimate"]) > 1e-7


def test_exact_interacted_ipt_dr_agrees_with_ipt_on_nested_or():
    data = panel(False)
    ipt = fit([], data, False, method="ipt")
    dr_ipt = fit([], data, False, method="dr-ipt")
    a, b = (result.event_study.set_index("horizon").loc[0]
            for result in (ipt, dr_ipt))
    np.testing.assert_allclose(a["estimate"], b["estimate"], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize(
    "method,option,value",
    [
        ("ra", "propensity_score", "pooled"),
        ("ra", "dr_normalization", "cohort"),
        ("dr-crossfit", "dr_normalization", "unknown"),
        ("dr-ipw", "propensity_score", "adaptive"),
        ("dr-crossfit", "propensity_score", "unknown"),
    ],
)
def test_inapplicable_propensity_options_are_rejected(method, option, value):
    with pytest.raises(ValueError, match=option):
        DRLPDID(estimation_method=method, **{option: value})


def test_separated_cohort_is_reported_without_discarding_later_horizons():
    data = panel(False)
    # Keep only never-treated observations below the minimum covariate of
    # entrants at g=4. The controls at g+1 still have overlap.
    lower = data.loc[data["group"].isin([1, 3]), "x"].min()
    remove_at_entry = (data["group"].eq(0) & data["year"].eq(4)
                       & data["x"].ge(lower))
    data.loc[remove_at_entry, "y"] = np.nan
    model = DRLPDID(
        estimation_method="dr-ipw", control_group="never_treated",
        pre_window=1, post_window=1, horizon_failure_policy="continue",
        small_sample_correction="none", post_aggregation="equal_horizon",
    )
    with pytest.warns(UserWarning, match="horizon_failure_policy"):
        result = model.fit(
            data, outcome="y", unit="id", time="year", treatment="d",
            covariates=["x"], only_event=True,
        )
    study = result.event_study.set_index("horizon")
    assert study.loc[0, "horizon_status"] == "failed"
    assert np.isnan(study.loc[0, "estimate"])
    assert 0 in result.metadata["failed_horizons"]
    assert study.loc[1, "horizon_status"] == "estimated"
    assert np.isfinite(study.loc[1, "estimate"])
