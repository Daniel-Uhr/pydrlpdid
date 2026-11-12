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


@pytest.mark.parametrize("method", ["ab-ipt", "dr-ab-ipt"])
def test_approximate_balance_estimates_the_bacon_h20_gap(bacon_panel, method):
    with pytest.warns(UserWarning, match="fixed balance penalty"):
        result = DRLPDID(
            estimation_method=method,
            horizons=(-2, 20),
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
