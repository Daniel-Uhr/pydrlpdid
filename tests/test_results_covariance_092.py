import numpy as np
import pandas as pd
import pytest

from pydrlpdid import DRLPDID, LPDID

from test_formal_api import absorbing_panel


def nested_cluster_panel():
    data = absorbing_panel().copy()
    ordered = {value: idx for idx, value in enumerate(pd.unique(data["id"]))}
    data["state"] = data["id"].map(lambda value: ordered[value] // 2)
    return data


def fit_estimator(kind, *, inference="cluster", n_bootstrap=199):
    data = nested_cluster_panel()
    common_fit = dict(
        data=data,
        outcome="y",
        unit="id",
        time="time",
        treatment="w",
        covariates=["x"],
    )
    if kind == "dr":
        result = DRLPDID(
            estimation_method="dr-ipw",
            pre_window=2,
            post_window=2,
            cluster="state",
            inference=inference,
            n_bootstrap=n_bootstrap,
            min_bootstrap_success=0.60,
            seed=731,
        ).fit(**common_fit)
    else:
        result = LPDID(
            pre_window=2,
            post_window=2,
            reweight=True,
            cluster="state",
            inference=inference,
            n_bootstrap=n_bootstrap,
            seed=731,
        ).fit(**common_fit)
    return data, result


@pytest.mark.parametrize("kind", ["dr", "lp"])
def test_public_influence_surfaces_reproduce_event_covariance(kind):
    data, result = fit_estimator(kind)
    horizons = result.event_study.loc[
        result.event_study["horizon"].ne(-1)
        & result.event_study["se"].notna(),
        "horizon",
    ].astype(int).tolist()

    assert list(result.event_study_vcov.index) == horizons
    assert list(result.event_study_vcov.columns) == horizons
    assert -1 not in result.event_study_vcov.index
    assert list(result.influence_functions.columns) == horizons
    assert list(result.cluster_influence_functions.columns) == horizons

    covariance = result.cluster_influence_functions.to_numpy().T @ (
        result.cluster_influence_functions.to_numpy()
    )
    np.testing.assert_allclose(
        result.event_study_vcov.to_numpy(), covariance, rtol=1e-11, atol=1e-13
    )
    event = result.event_study.set_index("horizon").loc[horizons]
    np.testing.assert_allclose(
        np.diag(result.event_study_vcov),
        event["se"].to_numpy(dtype=float) ** 2,
        rtol=1e-11,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        result.event_study_vcov,
        result.event_study_vcov.T,
        rtol=0,
        atol=1e-13,
    )
    assert np.linalg.eigvalsh(result.event_study_vcov).min() >= -1e-12

    mapping = data[["id", "state"]].drop_duplicates().set_index("id")["state"]
    manual = result.influence_functions.groupby(mapping).sum()
    pd.testing.assert_frame_equal(
        manual.sort_index(),
        result.cluster_influence_functions.sort_index(),
        check_names=False,
        rtol=1e-11,
        atol=1e-13,
    )

    details = result.small_sample_correction_details.set_index("horizon").loc[horizons]
    np.testing.assert_allclose(
        details["variance_factor"], details["se_factor"] ** 2,
        rtol=1e-13, atol=1e-15,
    )
    assert details["applied_to_active_covariance"].all()


def test_multiplier_uses_the_analytic_event_covariance():
    _, result = fit_estimator("dr", inference="multiplier", n_bootstrap=19)
    pd.testing.assert_frame_equal(
        result.event_study_vcov, result.analytic_event_study_vcov
    )
    assert result.bootstrap_draws.empty


@pytest.mark.parametrize("kind", ["dr", "lp"])
def test_cluster_bootstrap_exposes_joint_draw_covariance(kind):
    _, result = fit_estimator(kind, inference="cluster_bootstrap", n_bootstrap=7)
    assert not result.bootstrap_draws.empty
    expected = result.bootstrap_draws.cov()
    pd.testing.assert_frame_equal(
        result.event_study_vcov.loc[expected.index, expected.columns],
        expected,
        rtol=1e-12,
        atol=1e-14,
    )
    event = result.event_study.set_index("horizon").loc[expected.index]
    np.testing.assert_allclose(
        np.diag(result.event_study_vcov.loc[expected.index, expected.columns]),
        event["se"].to_numpy(dtype=float) ** 2,
        rtol=1e-12,
        atol=1e-14,
    )
    details = result.small_sample_correction_details
    assert not details["applied_to_active_covariance"].any()
    assert result.metadata["cluster_bootstrap"]["n_joint_event_successful"] == len(
        result.bootstrap_draws
    )


def test_failed_or_unsupported_horizons_are_explicit_nan_covariance_rows():
    result = DRLPDID(
        estimation_method="ra",
        pre_window=2,
        post_window=20,
        horizon_failure_policy="continue",
    ).fit(
        absorbing_panel(), outcome="y", unit="id", time="time",
        treatment="w", covariates=["x"],
    )
    unsupported = result.event_study.loc[
        result.event_study["horizon"].ne(-1)
        & result.event_study["se"].isna(),
        "horizon",
    ].astype(int).tolist()
    assert unsupported
    for horizon in unsupported:
        assert result.event_study_vcov.loc[horizon].isna().all()
        assert result.event_study_vcov[horizon].isna().all()
        assert result.influence_functions[horizon].isna().all()
        assert result.cluster_influence_functions[horizon].isna().all()


def test_public_covariance_properties_return_defensive_copies():
    _, result = fit_estimator("dr")
    covariance = result.event_study_vcov
    covariance.iloc[0, 0] = -999.0
    assert result.event_study_vcov.iloc[0, 0] != -999.0

    influence = result.influence_functions
    influence.iloc[0, 0] = -999.0
    assert result.influence_functions.iloc[0, 0] != -999.0


def test_pmd_public_normalization_is_excluded_from_all_surfaces():
    data = nested_cluster_panel()
    result = LPDID(
        pre_window=2,
        post_window=2,
        reweight=True,
        cluster="state",
        pmd=2,
    ).fit(
        data,
        outcome="y",
        unit="id",
        time="time",
        treatment="w",
        covariates=["x"],
    )
    assert result.event_study.loc[
        result.event_study["horizon"].eq(-1), "estimate"
    ].eq(0.0).all()
    assert -1 not in result.event_study_vcov.index
    assert -1 not in result.influence_functions.columns
    assert -1 not in result.cluster_influence_functions.columns


@pytest.mark.parametrize("kind", ["dr", "lp"])
def test_only_pooled_does_not_expose_hidden_event_surfaces(kind):
    data = nested_cluster_panel()
    if kind == "dr":
        result = DRLPDID(
            estimation_method="ra", pre_window=2, post_window=2,
            cluster="state",
        ).fit(
            data, outcome="y", unit="id", time="time", treatment="w",
            covariates=["x"], only_pooled=True,
        )
    else:
        result = LPDID(
            pre_window=2, post_window=2, reweight=True, cluster="state",
        ).fit(
            data, outcome="y", unit="id", time="time", treatment="w",
            covariates=["x"], only_pooled=True,
        )
    assert result.event_study.empty
    assert result.event_study_vcov.empty
    assert result.influence_functions.empty
    assert result.cluster_influence_functions.empty
    assert result.small_sample_correction_details.empty
