import numpy as np
import pytest

from pydrlpdid import DRLPDID

from test_formal_api import absorbing_panel


FIT = dict(outcome="y", unit="id", time="time", first_treat="g")


def test_approximate_methods_require_an_explicit_positive_penalty():
    for method in ("ab-ipt", "dr-ab-ipt"):
        with pytest.raises(ValueError, match="explicit positive"):
            DRLPDID(estimation_method=method)
        with pytest.raises(ValueError, match="finite positive"):
            DRLPDID(estimation_method=method, balance_penalty=0.0)
    with pytest.raises(ValueError, match="only defined"):
        DRLPDID(estimation_method="ipt", balance_penalty=1e-3)
    with pytest.raises(ValueError, match="exactly one"):
        DRLPDID(
            estimation_method="dr-ab-ipt",
            balance_penalty=1e-3,
            balance_penalty_rate=(1.0, 0.75),
        )
    with pytest.raises(ValueError, match="length-2"):
        DRLPDID(estimation_method="dr-ab-ipt", balance_penalty_rate=(1.0,))
    with pytest.raises(ValueError, match="strictly greater than 0.5"):
        DRLPDID(
            estimation_method="dr-ab-ipt",
            balance_penalty_rate=(1.0, 0.5),
        )


@pytest.mark.parametrize("method", ["ab-ipt", "dr-ab-ipt"])
def test_approximate_methods_report_balance_overlap_and_conditional_inference(method):
    with pytest.warns(UserWarning, match="fixed balance penalty"):
        result = DRLPDID(
            estimation_method=method,
            horizons=(-2, 2),
            balance_penalty=1e-3,
        ).fit(absorbing_panel(), covariates=["x"], **FIT)

    assert result.metadata["balance_penalty"] == pytest.approx(1e-3)
    assert result.metadata["approximate_balance_inference"] == (
        "or_route_conditional_on_fixed_penalty"
    )
    supported = result.event_study.query("horizon != -1")
    assert np.isfinite(supported[["estimate", "se"]].to_numpy()).all()
    for diagnostic in result.metadata["nuisance_diagnostics"].values():
        assert diagnostic["balance_penalty"] == pytest.approx(1e-3)
        assert diagnostic["tilting_penalized_score_error"] < 1e-8
        assert diagnostic["balance_unpenalized_max_abs_difference"] < 1e-8
        assert diagnostic["control_weight_ess"] > 0
        columns = diagnostic["balance_penalized_columns"]
        assert columns and all(name.endswith(":x") for name in columns)


@pytest.mark.parametrize("method", ["ab-ipt", "dr-ab-ipt"])
def test_vanishing_penalty_schedule_uses_independent_cluster_count(method):
    result = DRLPDID(
        estimation_method=method,
        horizons=(-2, 2),
        cluster="state",
        balance_penalty_rate=(2.0, 0.75),
    ).fit(
        absorbing_panel().assign(state=lambda frame: frame["id"] // 5),
        covariates=["x"],
        **FIT,
    )
    assert result.metadata["balance_penalty"] is None
    assert result.metadata["balance_penalty_rate"] == pytest.approx((2.0, 0.75))
    assert result.metadata["balance_penalty_selection"] == (
        "deterministic_cluster_rate"
    )
    assert result.metadata["approximate_balance_inference"] == (
        "union_model_root_cluster_under_documented_conditions"
    )
    for diagnostic in result.metadata["nuisance_diagnostics"].values():
        g = diagnostic["balance_penalty_clusters"]
        assert diagnostic["balance_penalty_mode"] == "deterministic_cluster_rate"
        assert diagnostic["balance_penalty"] == pytest.approx(2.0 * g ** (-0.75))
        assert diagnostic["balance_penalty_rate"] == pytest.approx((2.0, 0.75))


def test_rate_schedule_matches_the_same_realized_fixed_penalty():
    data = absorbing_panel()
    scheduled = DRLPDID(
        estimation_method="dr-ab-ipt",
        horizons=(-1, 0),
        balance_penalty_rate=(1.5, 0.75),
        small_sample_correction="none",
    ).fit(data, covariates=["x"], **FIT)
    realized = scheduled.metadata["nuisance_diagnostics"][0]["balance_penalty"]
    with pytest.warns(UserWarning, match="fixed balance penalty"):
        fixed = DRLPDID(
            estimation_method="dr-ab-ipt",
            horizons=(-1, 0),
            balance_penalty=realized,
            small_sample_correction="none",
        ).fit(data, covariates=["x"], **FIT)
    np.testing.assert_allclose(
        scheduled.event_study[["estimate", "se"]],
        fixed.event_study[["estimate", "se"]],
        atol=1e-11,
        rtol=1e-11,
    )


@pytest.mark.parametrize("method", ["ab-ipt", "dr-ab-ipt"])
def test_approximate_balance_is_invariant_to_covariate_units(method):
    data = absorbing_panel()
    with pytest.warns(UserWarning):
        original = DRLPDID(
            estimation_method=method,
            horizons=(-2, 2),
            balance_penalty=1e-2,
        ).fit(data, covariates=["x"], **FIT)
    rescaled = data.copy()
    rescaled["x"] *= 100.0
    with pytest.warns(UserWarning):
        changed_units = DRLPDID(
            estimation_method=method,
            horizons=(-2, 2),
            balance_penalty=1e-2,
        ).fit(rescaled, covariates=["x"], **FIT)
    np.testing.assert_allclose(
        original.event_study["estimate"],
        changed_units.event_study["estimate"],
        atol=2e-8,
        rtol=2e-8,
    )
    np.testing.assert_allclose(
        original.event_study["se"],
        changed_units.event_study["se"],
        atol=2e-7,
        rtol=2e-7,
    )


def test_approximate_augmentation_is_not_forced_to_equal_pure_tilting():
    data = absorbing_panel()
    with pytest.warns(UserWarning):
        pure = DRLPDID(
            estimation_method="ab-ipt",
            horizons=(-2, 2),
            balance_penalty=0.1,
        ).fit(data, covariates=["x"], **FIT)
    with pytest.warns(UserWarning):
        augmented = DRLPDID(
            estimation_method="dr-ab-ipt",
            horizons=(-2, 2),
            balance_penalty=0.1,
        ).fit(data, covariates=["x"], **FIT)
    difference = np.nanmax(np.abs(
        pure.event_study["estimate"] - augmented.event_study["estimate"]
    ))
    assert difference > 1e-8
