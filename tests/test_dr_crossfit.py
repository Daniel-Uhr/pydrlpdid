import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit

from pydrlpdid import DRLPDID
from pydrlpdid import drlpdid
from pydrlpdid.drlpdid import _compute_dr_crossfit
from pydrlpdid._errors import NuisanceConvergenceError


class MeanClassifier:
    """Minimal probability learner used to expose the score algebra."""

    def fit(self, X, y):
        self.probability_ = float(np.mean(y))
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.probability_, dtype=float)
        return np.column_stack([1.0 - p, p])


class MeanRegressor:
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_, dtype=float)


class FixedRegressor:
    def __init__(self, prediction):
        self.prediction = prediction

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), self.prediction, dtype=float)


class SimpleLogit:
    """Small unpenalized logit with the sklearn classifier protocol."""

    def fit(self, X, y):
        beta = np.zeros(X.shape[1], dtype=float)
        for _ in range(100):
            p = expit(X @ beta)
            w = np.maximum(p * (1.0 - p), 1e-8)
            z = X @ beta + (y - p) / w
            new = np.linalg.lstsq(X * np.sqrt(w)[:, None], z * np.sqrt(w), rcond=None)[0]
            if np.max(np.abs(new - beta)) < 1e-9:
                beta = new
                break
            beta = new
        self.beta_ = beta
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X):
        p = expit(X @ self.beta_)
        return np.column_stack([1.0 - p, p])


class LinearRegressor:
    def fit(self, X, y):
        self.beta_ = np.linalg.lstsq(X, y, rcond=None)[0]
        return self

    def predict(self, X):
        return X @ self.beta_


def absorbing_panel(seed=541, n_per_group=35):
    rng = np.random.default_rng(seed)
    cohorts = np.repeat([3, 4, 5, 0], n_per_group)
    rows = []
    for i, g in enumerate(cohorts):
        x = rng.normal()
        alpha = rng.normal()
        state = i // 5
        for t in range(1, 9):
            w = int(g > 0 and t >= g)
            y = alpha + 0.25 * t + 0.15 * x * t + 1.2 * w + rng.normal(scale=0.25)
            rows.append((i, state, t, g, w, x, y))
    return pd.DataFrame(rows, columns=["id", "state", "time", "g", "w", "x", "y"])


class CrossFitScoreTests(unittest.TestCase):
    def test_score_and_cluster_payload_match_manual_oracle(self):
        local = pd.DataFrame({
            "id": [0, 0, 1, 1, 2, 2, 3, 3],
            "time": [1, 2] * 4,
            "D_local": [1, 0, 0, 1, 0, 0, 1, 0],
            "outcome_local": [3.0, 1.0, 0.0, 2.5, 1.5, 0.5, 4.0, 1.0],
            "_dr_crossfit_fold": [0, 0, 1, 1, 2, 2, 3, 3],
        })
        result = _compute_dr_crossfit(
            local,
            "id",
            "time",
            [],
            [],
            fold_column="_dr_crossfit_fold",
            n_folds=4,
            ps_learner=MeanClassifier(),
            or_learner=MeanRegressor(),
            pscore_trim=None,
            compute_influence=True,
        )

        d = local["D_local"].to_numpy(dtype=float)
        y = local["outcome_local"].to_numpy(dtype=float)
        p = np.empty(len(local))
        m = np.empty(len(local))
        fold = local["_dr_crossfit_fold"].to_numpy()
        for k in range(4):
            train = fold != k
            test = fold == k
            p[test] = np.mean(d[train])
            m[test] = np.mean(y[train & (d == 0)])
        rho = (d - (1.0 - d) * p / (1.0 - p)) * (y - m)
        theta = float(rho.sum() / d.sum())
        row_if = (rho - d * theta) / d.sum()
        expected_if = pd.Series(row_if).groupby(local["id"], sort=False).sum()

        self.assertAlmostEqual(result["estimate"], theta, places=13)
        np.testing.assert_allclose(
            result["psi_by_cluster"].to_numpy(), expected_if.to_numpy(), atol=1e-13
        )
        self.assertAlmostEqual(
            result["se"], float(np.sqrt(np.sum(expected_if.to_numpy() ** 2))), places=13
        )

    def test_two_period_score_matches_diff_diff_chang_oracle(self):
        try:
            from diff_diff._dr_scores import (
                chang_panel_score,
                chang_panel_score_augmented,
            )
        except ImportError:
            self.skipTest("diff-diff is not installed in this test environment")
        local = pd.DataFrame({
            "id": np.arange(12),
            "time": np.ones(12, dtype=int),
            "D_local": [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0],
            "outcome_local": [2.2, 0.2, 0.8, 2.6, 0.4, 1.0, 2.8, 0.6, 1.2, 3.0, 0.7, 1.1],
            "_dr_crossfit_fold": [0, 1, 2, 1, 0, 2, 2, 0, 1, 0, 1, 2],
        })
        result = _compute_dr_crossfit(
            local, "id", "time", [], [],
            fold_column="_dr_crossfit_fold", n_folds=3,
            ps_learner=MeanClassifier(), or_learner=MeanRegressor(),
            pscore_trim=None, compute_influence=True,
        )
        d = local["D_local"].to_numpy(dtype=float)
        y = local["outcome_local"].to_numpy(dtype=float)
        fold = local["_dr_crossfit_fold"].to_numpy()
        p, m = np.empty(len(local)), np.empty(len(local))
        for k in range(3):
            train, test = fold != k, fold == k
            p[test] = d[train].mean()
            m[test] = y[train & (d == 0)].mean()
        treated_share = float(d.mean())
        summand = chang_panel_score(y, d, m, p, treated_share)
        theta = float(summand.mean())
        chang_if = chang_panel_score_augmented(summand, d, theta, treated_share)
        self.assertAlmostEqual(result["estimate"], theta, places=13)
        np.testing.assert_allclose(
            result["psi_by_cluster"].to_numpy(), chang_if / len(local), atol=1e-13
        )

    def test_public_api_uses_one_common_cluster_cohesive_allocation(self):
        df = absorbing_panel()
        result = DRLPDID(
            estimation_method="dr-crossfit",
            horizons=(-2, 2),
            cluster="state",
            cross_fit_folds=4,
            cross_fit_seed=719,
            ps_learner=SimpleLogit(),
            or_learner=LinearRegressor(),
            pscore_trim=0.01,
            inference="cluster",
        ).fit(
            df,
            outcome="y",
            unit="id",
            time="time",
            first_treat="g",
            covariates=["x"],
        )
        assignment = dict(result.metadata["cross_fit_fold_assignment"])
        self.assertEqual(set(assignment), set(df["state"].unique()))
        self.assertEqual(len(result.metadata["cross_fit_fold_counts"]), 4)
        self.assertEqual(result.metadata["cross_fit_member"], "state")
        supported = result.event_study.query("horizon != -1")
        self.assertTrue(np.isfinite(supported["estimate"]).all())
        self.assertTrue(np.isfinite(supported["se"]).all())
        for diagnostics in result.metadata["nuisance_diagnostics"].values():
            self.assertEqual(diagnostics["cross_fit_folds"], 4)
            self.assertEqual(diagnostics["cross_fit_score"], "chang_panel_case_1")
            self.assertGreaterEqual(diagnostics["propensity_min"], 0.01)
            self.assertLessEqual(diagnostics["propensity_max"], 0.99)

    def test_default_propensity_matches_explicit_cohort_fixed_effects(self):
        data = absorbing_panel(n_per_group=25)
        settings = dict(
            estimation_method="dr-crossfit", horizons=(-2, 2), cluster="state",
            cross_fit_folds=3, cross_fit_seed=419, ps_learner=SimpleLogit(),
            or_learner=LinearRegressor(), pscore_trim=0.01, inference="cluster",
        )
        fit_args = dict(outcome="y", unit="id", time="time", first_treat="g", covariates=["x"])
        implicit = DRLPDID(**settings).fit(data, **fit_args)
        explicit = DRLPDID(propensity_score="cohort_fe", **settings).fit(data, **fit_args)

        self.assertEqual(implicit.metadata["propensity_score"], "cohort_fe")
        self.assertEqual(implicit.metadata["cross_fit_fold_assignment"], explicit.metadata["cross_fit_fold_assignment"])
        for field in ("event_study", "cluster_influence_functions", "event_study_vcov"):
            pd.testing.assert_frame_equal(getattr(implicit, field), getattr(explicit, field), check_exact=True)

    def test_multiplier_reuses_orthogonal_cluster_score(self):
        df = absorbing_panel(seed=812)
        common = dict(
            estimation_method="dr-crossfit",
            horizons=(-2, 1),
            cross_fit_folds=3,
            cross_fit_seed=17,
            ps_learner=SimpleLogit(),
            or_learner=LinearRegressor(),
            pscore_trim=0.01,
            small_sample_correction="none",
        )
        analytic = DRLPDID(inference="cluster", **common).fit(
            df, outcome="y", unit="id", time="time",
            first_treat="g", covariates=["x"],
        )
        simultaneous = DRLPDID(
            inference="multiplier", n_bootstrap=99,
            bootstrap_weights="webb", seed=991, **common
        ).fit(
            df, outcome="y", unit="id", time="time",
            first_treat="g", covariates=["x"],
        )
        np.testing.assert_allclose(
            analytic.event_study[["estimate", "se"]],
            simultaneous.event_study[["estimate", "se"]],
            equal_nan=True,
        )
        estimated = simultaneous.event_study.query("horizon_status == 'estimated'")
        self.assertTrue(np.isfinite(estimated["sim_ci_lower"]).all())
        self.assertTrue(np.isfinite(estimated["sim_ci_upper"]).all())

    def test_paired_bootstrap_allows_event_path_without_scalar(self):
        df = absorbing_panel(seed=913, n_per_group=8)
        with self.assertWarns(UserWarning):
            result = DRLPDID(
                estimation_method="dr-crossfit",
                horizons=(-2, 0),
                cross_fit_folds=2,
                cross_fit_seed=71,
                ps_learner=MeanClassifier(),
                or_learner=MeanRegressor(),
                pscore_trim=0.01,
                inference="cluster_bootstrap",
                n_bootstrap=2,
                min_bootstrap_success=0.5,
                seed=72,
            ).fit(
                df, outcome="y", unit="id", time="time",
                first_treat="g", covariates=["x"],
            )
        self.assertTrue(result.scalars.empty)
        self.assertEqual(result.bootstrap_n_requested, 2)
        self.assertGreaterEqual(result.bootstrap_n_successful, 1)
        base = result.event_study.set_index("horizon").loc[-1]
        self.assertTrue(np.isnan(base["se"]))
        self.assertTrue(np.isnan(base["p_value"]))

    def test_learners_and_trim_are_crossfit_only(self):
        with self.assertRaisesRegex(ValueError, "explicit ps_learner"):
            DRLPDID(estimation_method="dr-crossfit")
        with self.assertRaisesRegex(ValueError, "explicit.*cross_fit_seed"):
            DRLPDID(
                estimation_method="dr-crossfit",
                ps_learner=MeanClassifier(),
                or_learner=MeanRegressor(),
            )
        with self.assertRaisesRegex(ValueError, "only defined"):
            DRLPDID(estimation_method="dr-ipw", ps_learner=MeanClassifier())
        with self.assertRaisesRegex(ValueError, "strictly between"):
            DRLPDID(
                estimation_method="dr-crossfit",
                ps_learner=MeanClassifier(),
                or_learner=MeanRegressor(),
                cross_fit_seed=1,
                pscore_trim=0.5,
            )


class NestedCrossFitTests(unittest.TestCase):
    def test_public_propensity_features_reach_inner_and_outer_designs(self):
        data = absorbing_panel(n_per_group=25).assign(z=lambda frame: frame["x"] ** 2)
        build_design = drlpdid._crossfit_design
        select_candidate = drlpdid._select_crossfit_candidate
        for propensity in ("cohort_fe", "cohort_interacted", "pooled"):
            with self.subTest(propensity=propensity):
                inner = False
                observed = set()

                def record_candidate(*args, **kwargs):
                    nonlocal inner
                    inner = True
                    try:
                        return select_candidate(*args, **kwargs)
                    finally:
                        inner = False

                def record_design(training, evaluation, **kwargs):
                    result = build_design(training, evaluation, **kwargs)
                    response = kwargs["response"]
                    observed.add((response, inner))
                    rows = pd.concat((training, evaluation), ignore_index=True)
                    calendar = pd.get_dummies(rows["time"], dtype=float).to_numpy()
                    if response == "outcome_local":
                        expected = np.column_stack((calendar, calendar * rows[["z"]].to_numpy()))
                    else:
                        x = rows[["x"]].to_numpy()
                        if propensity == "pooled":
                            expected = np.column_stack((np.ones(len(rows)), x))
                        elif propensity == "cohort_fe":
                            expected = np.column_stack((calendar, x))
                        else:
                            expected = np.column_stack((calendar, calendar * x))
                    actual = np.vstack((result[1], result[2]))
                    self.assertEqual(actual.shape, expected.shape)
                    coefficients = np.linalg.lstsq(actual, expected, rcond=None)[0]
                    np.testing.assert_allclose(actual @ coefficients, expected, atol=1e-10, rtol=0)
                    return result

                with patch.object(drlpdid, "_crossfit_design", side_effect=record_design), patch.object(
                    drlpdid, "_select_crossfit_candidate", side_effect=record_candidate
                ):
                    fit = DRLPDID(
                        estimation_method="dr-crossfit", propensity_score=propensity,
                        or_slope_structure="calendar_interacted", pre_window=1, post_window=0,
                        control_group="never_treated", cluster="state", cross_fit_folds=3,
                        cross_fit_seed=419, ps_candidates={"logit": SimpleLogit()},
                        or_learner=LinearRegressor(), inner_cv_folds=2, pscore_trim=0.01,
                    ).fit(
                        data, outcome="y", unit="id", time="time", first_treat="g",
                        ps_covariates=["x"], or_covariates=["z"], only_event=True,
                    )

                self.assertEqual(fit.metadata["propensity_score"], propensity)
                self.assertEqual(fit.metadata["dr_normalization"], "global")
                self.assertEqual(observed, {("D_local", True), ("D_local", False), ("outcome_local", False)})
                self.assertTrue(np.isfinite(fit.event_study.set_index("horizon").loc[0, "estimate"]))

    def test_candidate_selection_uses_only_outer_training_clusters(self):
        local = pd.DataFrame(
            [(cluster, year, treated, 0.0, cluster % 3)
             for cluster in range(12) for year in (1, 2) for treated in (0, 1)],
            columns=["cluster", "year", "D_local", "outcome_local", "fold"],
        )
        options = dict(
            fold_column="fold", n_folds=3, ps_learner=MeanClassifier(), or_learner=None,
            or_candidates={"zero": FixedRegressor(0.0), "large": FixedRegressor(100.0)},
            inner_cv_folds=2, inner_cv_seed=71, pscore_trim=None, compute_influence=True,
        )
        held_out = set(local.loc[local.fold.eq(0), "cluster"])
        with patch.object(drlpdid, "_crossfit_design", wraps=drlpdid._crossfit_design) as design:
            original = _compute_dr_crossfit(local, "cluster", "year", [], [], **options)
            changed = local.assign(outcome_local=np.where(local.fold.eq(0), 300.0, 0.0))
            perturbed = _compute_dr_crossfit(changed, "cluster", "year", [], [], **options)

        self.assertGreater(len(design.call_args_list), 12)
        for call in design.call_args_list:
            train, validation = call.args[:2]
            self.assertTrue(set(train.cluster).isdisjoint(validation.cluster))

        by_fold = "cross_fit_inner_cv_by_fold"
        a = original[by_fold]["outcome"]
        b = perturbed[by_fold]["outcome"]
        self.assertEqual(a[0]["selected"], "zero")
        self.assertEqual(b[0]["selected"], "zero")
        self.assertEqual(a[0]["losses"], b[0]["losses"])
        self.assertEqual(b[1]["selected"], "large")
        self.assertTrue(held_out.isdisjoint(dict(b[0]["fold_assignment"])))
        self.assertEqual(set(dict(b[0]["fold_assignment"])), set(local.cluster) - held_out)

    def test_public_single_candidate_matches_fixed_learners(self):
        data = absorbing_panel(n_per_group=25)
        common = dict(estimation_method="dr-crossfit", horizons=(-1, 1), cluster="state",
                      cross_fit_folds=3, cross_fit_seed=419, inference="cluster")
        fit_args = dict(outcome="y", unit="id", time="time", first_treat="g", covariates=["x"])
        fixed = DRLPDID(ps_learner=MeanClassifier(), or_learner=MeanRegressor(), **common).fit(data, **fit_args)
        nested = DRLPDID(ps_candidates={"mean": MeanClassifier()}, or_candidates={"mean": MeanRegressor()},
                         inner_cv_folds=2, **common).fit(data, **fit_args)
        pd.testing.assert_frame_equal(nested.event_study, fixed.event_study)
        self.assertEqual(nested.metadata["cross_fit_fold_assignment"], fixed.metadata["cross_fit_fold_assignment"])
        for diagnostics in nested.metadata["nuisance_diagnostics"].values():
            by_role = diagnostics["cross_fit_inner_cv_by_fold"]
            for role in ("propensity", "outcome"):
                self.assertEqual(len(by_role[role]), 3)
                self.assertTrue(all(fold["selected"] == "mean" for fold in by_role[role].values()))

    def test_nested_propensity_fails_with_only_one_treated_cluster(self):
        train = pd.DataFrame({"cluster": range(8), "year": 1, "D_local": [1, 0, 0, 0, 0, 0, 0, 0]})
        with self.assertRaises(NuisanceConvergenceError):
            drlpdid._select_crossfit_candidate(
                train, unit="cluster", time="year", controls=[], candidates={"mean": MeanClassifier()},
                n_folds=2, seed=91, role="propensity",
            )

    def test_pooled_inner_propensity_scores_validation_rows_from_unseen_years(self):
        train = pd.DataFrame(
            [(cluster, year, treated) for cluster in range(12) for year in (1, 2) for treated in (0, 1)]
            + [(0, 3, 0), (0, 3, 1)],
            columns=["cluster", "year", "D_local"],
        )
        options = dict(
            unit="cluster", time="year", controls=[], candidates={"mean": MeanClassifier()},
            n_folds=2, seed=71, role="propensity",
        )
        _, fixed_effects = drlpdid._select_crossfit_candidate(train, add_time_fe=True, **options)
        _, pooled = drlpdid._select_crossfit_candidate(train, add_time_fe=False, **options)

        self.assertEqual(fixed_effects["fold_assignment"], pooled["fold_assignment"])
        self.assertEqual(fixed_effects["available_validation_rows"], len(train))
        self.assertEqual(pooled["available_validation_rows"], len(train))
        self.assertEqual(fixed_effects["scored_rows"], len(train) - 2)
        self.assertEqual(pooled["scored_rows"], len(train))

    def test_inner_outcome_validation_counts_only_controls_in_supported_years(self):
        train = pd.DataFrame(
            [(cluster, year, treated, 100.0 if treated else 0.0)
             for cluster in range(12) for year in (1, 2) for treated in (0, 1)]
            + [(0, 3, 0, 500.0)],
            columns=["cluster", "year", "D_local", "outcome_local"],
        )
        _, audit = drlpdid._select_crossfit_candidate(
            train, unit="cluster", time="year", controls=[],
            candidates={"zero": FixedRegressor(0.0), "large": FixedRegressor(100.0)},
            n_folds=2, seed=71, role="outcome",
        )
        self.assertEqual(audit["available_validation_rows"], 25)
        self.assertEqual(audit["scored_rows"], 24)
        self.assertEqual(audit["losses"]["zero"], 0.0)
        self.assertEqual(audit["selected"], "zero")

    def test_tuned_outcome_fails_without_same_year_training_controls(self):
        local = pd.DataFrame(
            [(cluster, year, treated, 0.0, cluster % 3)
             for cluster in range(12) for year in (1, 2) for treated in (0, 1)]
            + [(0, 3, 0, 0.0, 0), (0, 3, 1, 0.0, 0), (1, 3, 1, 0.0, 1)],
            columns=["cluster", "year", "D_local", "outcome_local", "fold"],
        )
        with self.assertRaisesRegex(NuisanceConvergenceError, "controls in the same training calendar year"):
            _compute_dr_crossfit(
                local, "cluster", "year", [], [], fold_column="fold", n_folds=3,
                ps_learner=MeanClassifier(), or_learner=None, or_candidates={"mean": MeanRegressor()},
                inner_cv_folds=2, inner_cv_seed=71, pscore_trim=None, compute_influence=True,
            )

    def test_nested_cv_rejects_paired_cluster_bootstrap(self):
        with self.assertRaisesRegex(ValueError, "copies of a resampled source cluster"):
            DRLPDID(estimation_method="dr-crossfit", ps_learner=MeanClassifier(),
                    or_candidates={"mean": MeanRegressor()}, cross_fit_seed=71,
                    inference="cluster_bootstrap")

    def test_public_nested_cv_handles_sustained_reentries(self):
        paths = (
            (0, 0, 1, 1, 0, 0, 1, 1, 0),
            (0, 0, 0, 1, 1, 0, 0, 0, 0),
            (0, 0, 0, 0, 0, 0, 0, 0, 0),
        )
        data = pd.DataFrame(
            [(3 * state + j, state, time, d, 0.2 * state + 0.3 * time + d)
             for state in range(12) for j, path in enumerate(paths) for time, d in enumerate(path)],
            columns=["id", "state", "time", "d", "y"],
        )
        result = DRLPDID(
            estimation_method="dr-crossfit", design="switching", stabilization_window=1,
            switch_in="sustained", control_window="horizon", control_pool="untreated_only",
            horizons=(-1, 1), cluster="state", cross_fit_folds=3, cross_fit_seed=419,
            ps_learner=MeanClassifier(), or_candidates={"mean": MeanRegressor()}, inner_cv_folds=2,
            inference="cluster",
        ).fit(data, outcome="y", unit="id", time="time", treatment="d")
        estimated = result.event_study.query("horizon_status == 'estimated'")
        self.assertEqual(estimated["horizon"].tolist(), [0, 1])
        self.assertTrue(np.isfinite(estimated[["estimate", "se"]]).all().all())
        self.assertGreater(estimated["n_event_rows"].min(), 24)
        for diagnostics in result.metadata["nuisance_diagnostics"].values():
            roles = diagnostics["cross_fit_inner_cv_by_fold"]
            self.assertEqual(roles["propensity"], {})
            self.assertEqual(len(roles["outcome"]), 3)


if __name__ == "__main__":
    unittest.main()
