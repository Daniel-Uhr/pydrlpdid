import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from pydrlpdid import DRLPDID
from pydrlpdid.drlpdid import _compute_dr_crossfit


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


if __name__ == "__main__":
    unittest.main()
