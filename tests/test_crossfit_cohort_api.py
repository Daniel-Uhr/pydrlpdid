"""Regression and score checks for the opt-in cohort-normalized DR-CrossFit."""

import numpy as np
import pandas as pd
import pytest

from pydrlpdid import DRLPDID, drlpdid
from pydrlpdid._errors import SupportError
from test_dr_crossfit import (
    FixedRegressor, LinearRegressor, MeanClassifier, SimpleLogit, absorbing_panel,
)
from test_propensity_0120 import panel as treatment_panel


class OddsColumnClassifier:
    """Read the prespecified odds in the single propensity covariate."""

    def fit(self, features, treatment):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features):
        odds = features[:, 1]
        return np.column_stack((1.0 / (1.0 + odds), odds / (1.0 + odds)))


@pytest.fixture
def local_stack():
    # Physical units and their coarser sampling clusters repeat across dates.
    return pd.DataFrame({
        "id": [10, 11, 12, 13, 14, 15, 16] * 2,
        "state": [0, 1, 2, 0, 3, 4, 5] * 2,
        "g": [3] * 7 + [5] * 7,
        "D_local": [1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0],
        "outcome_local": [3.1, 2.7, 1.1, 2.4, 2.1, 1.5, 4.2,
                          4.2, 3.6, 7.4, 5.1, 6.4, 5.8, 2.8],
        "odds": [0.4, 0.9, 0.8, 0.2, 0.43, 0.7, 1.15,
                 0.5, 2.2, 3.7, 0.95, 1.1, 1.9, 1.3],
        "_fold": [0, 1, 2, 0, 0, 1, 2] * 2,
    })


def local_score(stack, share_inference):
    return drlpdid._compute_dr_crossfit(
        stack, "state", "g", ["odds"], [],
        fold_column="_fold", n_folds=3,
        ps_learner=OddsColumnClassifier(), or_learner=FixedRegressor(0.0),
        pscore_trim=None, compute_influence=True, ps_with_time_fe=False,
        panel_unit="id", dr_normalization="cohort",
        cohort_share_inference=share_inference,
    )


def direct_contrast(stack, sampling_weights, share_inference):
    """Slow weighted-ratio oracle, also evaluated off the original sample."""
    weighted = stack.assign(sampling_weight=sampling_weights)
    cells = []
    shares = []
    for _, cohort in weighted.groupby("g", sort=False):
        treated = cohort.loc[cohort["D_local"] == 1]
        controls = cohort.loc[cohort["D_local"] == 0]
        observed = np.average(treated["outcome_local"], weights=treated["sampling_weight"])
        comparison = np.average(
            controls["outcome_local"], weights=controls["odds"] * controls["sampling_weight"],
        )
        cells.append(observed - comparison)
        shares.append(len(treated) if share_inference == "fixed" else treated["sampling_weight"].sum())
    return np.average(cells, weights=shares)


def test_cohort_crossfit_score_matches_cluster_perturbation(local_stack):
    answers = {}
    for share_inference in ("fixed", "estimated"):
        result = local_score(local_stack, share_inference)
        original_weights = np.ones(len(local_stack))
        expected_effect = direct_contrast(local_stack, original_weights, share_inference)
        np.testing.assert_allclose(result["estimate"], expected_effect, atol=1e-13, rtol=0)
        influence = result["psi_by_cluster"].sort_index()
        derivatives = {}
        step = 1e-5
        for state in influence.index:
            perturbation = step * local_stack["state"].eq(state).to_numpy()
            plus = direct_contrast(local_stack, original_weights + perturbation, share_inference)
            minus = direct_contrast(local_stack, original_weights - perturbation, share_inference)
            derivatives[state] = (plus - minus) / (2 * step)
        np.testing.assert_allclose(influence, pd.Series(derivatives), atol=1e-9, rtol=0)
        np.testing.assert_allclose(result["se"], np.linalg.norm(influence), atol=1e-13, rtol=0)
        mapping = local_stack.drop_duplicates("id").set_index("id")["state"]
        unit_scores = result["psi_by_unit"].groupby(mapping).sum().sort_index()
        np.testing.assert_allclose(unit_scores, influence, atol=1e-13, rtol=0)
        answers[share_inference] = result

    assert answers["fixed"]["estimate"] == answers["estimated"]["estimate"]
    assert not np.allclose(answers["fixed"]["psi_by_cluster"], answers["estimated"]["psi_by_cluster"])


@pytest.mark.parametrize("share_inference", ["fixed", "estimated"])
def test_cohort_crossfit_is_invariant_to_cohort_odds_scaling(local_stack, share_inference):
    original = local_score(local_stack, share_inference)
    scaled = local_stack.assign(
        odds=local_stack["odds"] * local_stack["g"].map({3: 0.5, 5: 2.7}),
    )
    result = local_score(scaled, share_inference)
    np.testing.assert_allclose(result["estimate"], original["estimate"], atol=1e-13, rtol=0)
    np.testing.assert_allclose(result["psi_by_cluster"], original["psi_by_cluster"], atol=1e-13, rtol=0)


def test_cohort_crossfit_rejects_zero_local_control_odds(local_stack):
    no_mass = local_stack["D_local"].eq(0) & local_stack["g"].eq(5)
    local_stack.loc[no_mass, "odds"] = 0
    with pytest.raises(SupportError, match="control weight mass"):
        local_score(local_stack, "fixed")


def crossfit_model(**changes):
    settings = {
        "estimation_method": "dr-crossfit",
        "pre_window": 2,
        "post_window": 1,
        "control_group": "never_treated",
        "cluster": "state",
        "cross_fit_folds": 3,
        "cross_fit_seed": 77,
        "ps_learner": SimpleLogit(),
        "or_learner": LinearRegressor(),
        "small_sample_correction": "none",
    }
    settings.update(changes)
    return DRLPDID(**settings)


def fit_absorbing(model, data, **kwargs):
    return model.fit(
        data, outcome="y", unit="id", time="time", first_treat="g",
        covariates=["x"], only_event=True, **kwargs,
    )


def test_explicit_global_crossfit_preserves_legacy_results():
    data = absorbing_panel(n_per_group=20)
    default = fit_absorbing(crossfit_model(), data)
    explicit = fit_absorbing(crossfit_model(dr_normalization="global"), data)
    for name in ("event_study", "event_study_vcov", "cluster_influence_functions"):
        pd.testing.assert_frame_equal(getattr(default, name), getattr(explicit, name), check_exact=True)
    assert {value["cross_fit_score"] for value in default.metadata["nuisance_diagnostics"].values()} == {
        "chang_panel_case_1",
    }


def test_adaptive_crossfit_uses_common_inner_rows_and_keeps_states_separate(monkeypatch):
    data = absorbing_panel(n_per_group=20)
    data["outer"] = data["state"] % 3
    build_design = drlpdid._crossfit_design
    calls = []

    def verify_partition(train, held, **options):
        assert set(train["state"]).isdisjoint(held["state"])
        calls.append(options["response"])
        return build_design(train, held, **options)

    monkeypatch.setattr(drlpdid, "_crossfit_design", verify_partition)
    result = fit_absorbing(crossfit_model(
        dr_normalization="cohort", cohort_share_inference="fixed", propensity_score="adaptive",
        ps_learner=None, ps_candidates={"intercept": MeanClassifier(), "logit": SimpleLogit()},
        or_learner=None, or_candidates={"ols": LinearRegressor(), "zero": FixedRegressor(0.0)},
        or_slope_structure="calendar_interacted", inner_cv_folds=2,
        inference="multiplier", bootstrap_weights="rademacher", n_bootstrap=99, seed=26,
    ), data, cross_fit_fold="outer")
    assert set(calls) == {"D_local", "outcome_local"}
    assert dict(result.metadata["cross_fit_fold_assignment"]) == (
        data.drop_duplicates("state").set_index("state")["outer"].to_dict()
    )
    for diagnostics in result.metadata["nuisance_diagnostics"].values():
        for outer_fold, choice in diagnostics["cross_fit_inner_cv_by_fold"]["propensity"].items():
            recipes = choice["basis_diagnostics"]
            assert set(recipes) == {"pooled", "cohort_fe", "cohort_interacted"}
            assert choice["selected_basis"] in recipes
            assert choice["selected"] in {"intercept", "logit"}
            assert len({info["scored_rows"] for info in recipes.values()}) == 1
            assert all(info["folds"] == recipes["pooled"]["folds"] for info in recipes.values())
            for info in recipes.values():
                assert all(int(state) % 3 != outer_fold for state, _ in info["fold_assignment"])

    estimated = result.event_study.query("horizon_status == 'estimated'").set_index("horizon")
    assert len(estimated) == 3
    assert np.isfinite(estimated[["sim_ci_lower", "sim_ci_upper"]]).all().all()
    scores = result.cluster_influence_functions.loc[:, estimated.index].to_numpy()
    cov = result.event_study_vcov.loc[estimated.index, estimated.index].to_numpy()
    np.testing.assert_allclose(cov, scores.T @ scores, atol=1e-13, rtol=1e-10)
    np.testing.assert_allclose(np.diag(cov), estimated["se"] ** 2, atol=1e-13, rtol=1e-10)


def test_adaptive_requires_candidates_and_explicit_folds_respect_sampling_cluster():
    with pytest.raises(ValueError, match="candidates"):
        crossfit_model(dr_normalization="cohort", propensity_score="adaptive")
    with pytest.raises(ValueError, match="cohort"):
        crossfit_model(dr_normalization="global", cohort_share_inference="fixed")
    data = absorbing_panel(n_per_group=20)
    data["outer"] = data["state"] % 3
    data.loc[data["id"].eq(0), "outer"] = 2
    with pytest.raises(ValueError, match="(?i)cluster|member"):
        fit_absorbing(crossfit_model(dr_normalization="cohort"), data, cross_fit_fold="outer")


def test_adaptive_drops_the_same_unseen_inner_cohort_rows_for_every_basis(monkeypatch):
    train = pd.DataFrame({
        "state": np.arange(9),
        "g": [3, 3, 3, 3, 5, 5, 5, 5, 7],
        "D_local": [0, 0, 1, 1, 0, 0, 1, 1, 0],
    })
    held = pd.DataFrame({"state": [9, 10], "g": [3, 5], "D_local": [0, 1]})
    assignment = pd.Series(train["state"].to_numpy() % 2, index=train["state"])
    monkeypatch.setattr(
        drlpdid, "assign_inner_member_folds",
        lambda *args: (assignment, tuple(assignment.items())),
    )
    _, _, diagnostics = drlpdid._select_crossfit_propensity_basis(
        train, held, unit="state", time="g", controls=[],
        candidates={"constant": MeanClassifier()}, n_folds=2, seed=1, pscore_trim=None,
    )
    recipes = diagnostics["basis_diagnostics"]
    assert set(recipes) == {"pooled", "cohort_fe", "cohort_interacted"}
    for audit in recipes.values():
        assert audit["available_validation_rows"] == 9
        assert audit["scored_rows"] == 8
        assert audit["folds"][0]["missing_training_year_rows"] == 1


def test_cohort_crossfit_runs_for_sustained_switch_ins():
    model = DRLPDID(
        estimation_method="dr-crossfit", dr_normalization="cohort",
        pre_window=1, post_window=1, cross_fit_folds=3, cross_fit_seed=41,
        cluster="region", ps_learner=SimpleLogit(), or_learner=LinearRegressor(),
        non_absorbing="effect_stabilization", stabilization_window=2,
        switch_in="sustained", control_pool="untreated_only",
        control_window="horizon", history_policy="observed",
    )
    results = model.fit(
        treatment_panel(True), outcome="y", unit="id", time="year",
        treatment="d", covariates=["x"], only_event=True,
    )
    assert results.metadata["dr_normalization"] == "cohort"
    assert results.metadata["cohort_share_inference"] == "estimated"
    post = results.event_study.set_index("horizon").loc[[0, 1]]
    assert post["horizon_status"].eq("estimated").all()
    assert np.isfinite(post[["estimate", "se"]]).all().all()
