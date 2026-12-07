from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pydrlpdid import DRLPDID
from pydrlpdid.drlpdid import IPTConvergenceError


DATA = Path(__file__).resolve().parents[1] / "data" / "bacon_example.dta"


@pytest.fixture(scope="module")
def bacon_panel():
    raw = pd.read_stata(DATA)
    status = raw.groupby("stfips", sort=True)["post"].agg(["min", "max"])
    always_treated = set(
        status.index[status["min"].eq(1) & status["max"].eq(1)]
    )
    data = raw.loc[~raw["stfips"].isin(always_treated)].copy()
    data["id"] = data["stfips"].astype(int)
    data["year"] = data["year"].astype(int)
    data["g"] = data["_nfd"].fillna(0).astype(int)
    data["y"] = data["asmrs"].astype(float)
    return data


def fit_bacon(data, *, policy, post, inference="cluster"):
    return DRLPDID(
        estimation_method="ipt",
        horizons=(-2, post),
        propensity_score="cohort_fe",
        dr_normalization="global",
        horizon_failure_policy=policy,
        cluster="id",
        inference=inference,
        bootstrap_weights="webb",
        n_bootstrap=99,
        seed=1234,
        history_policy="observed",
        left_censoring="error",
        unsupported_event_policy="drop",
    ).fit(
        data,
        outcome="y",
        unit="id",
        time="year",
        first_treat="g",
        covariates=["asmrh"],
    )


def test_horizon_failure_policy_is_validated():
    with pytest.raises(ValueError, match="horizon_failure_policy"):
        DRLPDID(horizon_failure_policy="silently_guess")


def test_default_policy_still_fails_closed_at_bacon_h20(bacon_panel):
    with pytest.raises(IPTConvergenceError, match=r"Horizon h=20"):
        fit_bacon(bacon_panel, policy="error", post=20)


def test_continue_records_failure_and_estimates_later_horizons(bacon_panel):
    with pytest.warns(UserWarning, match="horizon_failure_policy='continue'"):
        result = fit_bacon(
            bacon_panel,
            policy="continue",
            post=21,
            inference="multiplier",
        )

    event = result.event_study.set_index("horizon")
    assert np.isnan(event.loc[20, "estimate"])
    assert np.isnan(event.loc[20, "sim_ci_lower"])
    assert event.loc[20, "horizon_status"] == "failed"
    assert event.loc[20, "failure_type"] == "IPTConvergenceError"
    assert event.loc[20, "n_event_units"] == 30
    assert event.loc[20, "n_control_units"] == 5
    assert event.loc[20, "n_reference_dates"] == 8

    assert np.isfinite(event.loc[21, "estimate"])
    assert np.isfinite(event.loc[21, "sim_ci_lower"])
    assert event.loc[21, "horizon_status"] == "estimated"

    failure = result.metadata["failed_horizons"][20]
    assert failure["exception_type"] == "IPTConvergenceError"
    assert "balancing moments" in failure["message"]
    band_horizons = result.metadata["multiplier"][
        "simultaneous_band_horizons"
    ]
    assert 20 not in band_horizons
    assert 21 in band_horizons


def pooled_failure_panel(window):
    """Each horizon has overlap, but their common control sample does not."""
    missing_periods = (0, 1) if window == "pre" else (3, 4)
    rows = []
    for unit, x in enumerate([0.4, 0.6, -2.0, -1.0, 1.0, 2.0]):
        treated = unit < 2
        for time in range(6):
            y = (unit + 1) * time**2 + int(treated and time >= 3)
            if (x, time) in {(1.0, missing_periods[1]), (2.0, missing_periods[0])}:
                y = np.nan
            rows.append({
                "id": unit, "time": time, "x": x, "y": y, "g": 3 if treated else 0,
            })
    return pd.DataFrame(rows)


def fit_pooled_failure(data, *, policy, pre_window=3, **options):
    return DRLPDID(
        estimation_method="ipt",
        pre_window=pre_window,
        post_window=1,
        control_group="never_treated",
        horizon_failure_policy=policy,
        small_sample_correction="none",
        **options,
    ).fit(
        data, outcome="y", unit="id", time="time", first_treat="g", covariates=["x"],
    )


@pytest.mark.parametrize("window, horizons", [("pre", (-3, -2)), ("post", (0, 1))])
def test_continue_preserves_horizons_when_pooled_fit_fails(window, horizons):
    data = pooled_failure_panel(window)
    with pytest.warns(UserWarning, match=f"pooled {window}-treatment aggregate"):
        result = fit_pooled_failure(data, policy="continue")

    expected = fit_pooled_failure(
        data, policy="error",
        pre_aggregation="equal_horizon", post_aggregation="equal_horizon",
    )
    pd.testing.assert_frame_equal(result.event_study, expected.event_study)
    assert result.metadata["failed_horizons"] == {}
    assert result.metadata["post_window_missing_horizons"] == []

    row = result.aggregate(window, "pooled")
    assert row["aggregate_status"] == "failed"
    assert row["horizons"] == horizons
    assert row[["estimate", "se", "ci_lower", "ci_upper", "p_value"]].isna().all()
    assert row["failure_type"] == "IPTConvergenceError"
    assert "balancing moments" in row["failure_message"]
    assert result.metadata["failed_aggregates"][row["term"]] == {
        "failure_type": row["failure_type"],
        "message": row["failure_message"],
    }
    assert row["term"] not in result.metadata["inference_unavailable_scalars"]
    assert "Aggregate unavailable" in result.summary()

    other = "post" if window == "pre" else "pre"
    assert np.isfinite(result.aggregate(other, "pooled")["estimate"])
    with pytest.raises(IPTConvergenceError, match="balancing moments"):
        fit_pooled_failure(data, policy="error")


def test_failed_primary_pooled_fit_does_not_replace_headline_att():
    data = pooled_failure_panel("post")
    with pytest.warns(UserWarning, match="pooled post-treatment aggregate"):
        result = fit_pooled_failure(
            data, policy="continue", post_aggregation=("pooled", "equal_horizon"),
        )

    assert np.isnan(result.att)
    assert np.isfinite(result.aggregate("post", "equal_horizon")["estimate"])


@pytest.mark.parametrize("inference", ["multiplier", "cluster_bootstrap"])
def test_unavailable_pooled_fit_does_not_block_event_inference(inference):
    sample = pooled_failure_panel("post")
    data = pd.concat([sample.assign(id=sample.id + 6 * i) for i in range(4)],
                     ignore_index=True)
    with pytest.warns(UserWarning, match="pooled post-treatment aggregate"):
        result = fit_pooled_failure(
            data, policy="continue", pre_window=1, inference=inference,
            n_bootstrap=9, seed=893, min_bootstrap_success=0.5,
        )

    event = result.event_study.set_index("horizon")
    assert np.isfinite(event.loc[[0, 1], "se"]).all()
    row = result.aggregate("post", "pooled")
    assert row["aggregate_status"] == "failed"
    assert row[["estimate", "se", "ci_lower", "ci_upper"]].isna().all()
    if inference == "multiplier":
        assert row["term"] not in result.metadata["multiplier"]["scalar_terms"]
        assert np.isfinite(event.loc[[0, 1], "sim_ci_lower"]).all()
    else:
        assert np.isnan(row["n_bootstrap_valid"])
        assert np.isfinite(result.event_study_vcov.loc[[0, 1], [0, 1]]).all().all()


@pytest.mark.parametrize("method", ["ab-ipt", "dr-ab-ipt"])
def test_approximate_balance_estimates_the_bacon_h20_gap(bacon_panel, method):
    with pytest.warns(UserWarning, match="fixed balance penalty"):
        result = DRLPDID(
            estimation_method=method,
            horizons=(-2, 20),
            propensity_score="cohort_fe",
            dr_normalization="global",
            or_slope_structure="common",
            balance_penalty=1e-3,
            cluster="id",
            history_policy="observed",
            left_censoring="error",
            unsupported_event_policy="drop",
        ).fit(
            bacon_panel,
            outcome="y",
            unit="id",
            time="year",
            first_treat="g",
            covariates=["asmrh"],
        )
    event = result.event_study.set_index("horizon")
    assert np.isfinite(
        event.loc[20, ["estimate", "se"]].to_numpy(dtype=float)
    ).all()
    diagnostic = result.metadata["nuisance_diagnostics"][20]
    assert diagnostic["tilting_penalized_score_error"] < 1e-8
    assert diagnostic["balance_unpenalized_max_abs_difference"] < 1e-8
    assert diagnostic["balance_max_abs_standardized_difference"] > 0.0
