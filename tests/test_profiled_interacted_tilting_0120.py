"""Regression for regularized propensity optimization with cohort interactions."""
import numpy as np
import pytest

from pydrlpdid import DRLPDID

from test_horizon_failure_policy import bacon_panel  # noqa: F401


@pytest.mark.parametrize("method", ["ab-ipt", "dr-ab-ipt"])
def test_interacted_regularization_solves_bacon_cohort_margins(bacon_panel, method):
    with pytest.warns(UserWarning, match="fixed balance penalty"):
        result = DRLPDID(
            estimation_method=method,
            horizons=(-2, 0),
            balance_penalty=1e-3,
            cluster="id",
            history_policy="observed",
            left_censoring="error",
            unsupported_event_policy="drop",
        ).fit(
            bacon_panel, outcome="y", unit="id", time="year",
            first_treat="g", covariates=["asmrh"], only_event=True,
        )

    lead = result.event_study.set_index("horizon").loc[-2]
    assert np.isfinite(lead["estimate"])
    assert result.metadata["propensity_score"] == "cohort_interacted"
    diagnostic = result.metadata["nuisance_diagnostics"][-2]
    assert diagnostic["tilting_penalized_score_error"] < 1e-9
    assert diagnostic["balance_unpenalized_max_abs_difference"] < 1e-8
