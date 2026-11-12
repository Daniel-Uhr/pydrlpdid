"""Independent oracle for Li--Matsushita exact CBPS-DiD.

The oracle below does not call any pydrlpdid nuisance or inference helper.  It
solves the published logit-odds balance equations and evaluates their analytic
stacked sandwich directly.  With a single local comparison per physical unit,
the i.i.d. and unit-cluster sandwiches coincide.
"""

import unittest

import numpy as np
import pandas as pd
from scipy import optimize

from pydrlpdid import DRLPDID


def two_period_panel(seed: int = 250802097, n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    propensity = 1.0 / (1.0 + np.exp(-(-0.35 + 0.65 * x)))
    d = rng.binomial(1, propensity)
    # The first-period level cancels from the local change.  The untreated
    # change is linear in x so that it is nested in the balancing basis.
    y0 = rng.normal(size=n)
    delta_y = 0.4 + 0.8 * x + 1.25 * d + rng.normal(scale=0.9, size=n)
    rows = []
    for i in range(n):
        first_treat = 2 if d[i] else 0
        rows.append((i, 1, first_treat, x[i], y0[i]))
        rows.append((i, 2, first_treat, x[i], y0[i] + delta_y[i]))
    return pd.DataFrame(rows, columns=["id", "time", "g", "x", "y"])


def published_cbps_oracle(data: pd.DataFrame) -> tuple[float, float, np.ndarray]:
    wide = data.pivot(index="id", columns="time", values="y")
    units = data.drop_duplicates("id").set_index("id")
    y = (wide[2] - wide[1]).to_numpy(dtype=float)
    d = units.loc[wide.index, "g"].eq(2).to_numpy(dtype=float)
    x = units.loc[wide.index, "x"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(x)), x])

    def balance(beta: np.ndarray) -> np.ndarray:
        odds = np.exp(np.clip(design @ beta, -40.0, 40.0))
        return np.mean(
            design * (d - (1.0 - d) * odds)[:, None], axis=0
        )

    solution = optimize.root(balance, np.zeros(design.shape[1]))
    if not solution.success:
        raise AssertionError(solution.message)
    beta = np.asarray(solution.x, dtype=float)
    odds = np.exp(design @ beta)
    mu1 = float(np.mean(y[d == 1.0]))
    control_weight = (1.0 - d) * odds
    mu0 = float(np.sum(control_weight * y) / np.sum(control_weight))
    tau = mu1 - mu0

    # Analytic stacked sandwich for the published CBPS moments ordered as
    # (beta, mu1, mu0).  This is independent of pydrlpdid's numerical-Jacobian
    # implementation.
    m_beta = design * (d - control_weight)[:, None]
    m_mu1 = d * (y - mu1)
    m_mu0 = control_weight * (y - mu0)
    moments = np.column_stack([m_beta, m_mu1, m_mu0])

    p = design.shape[1]
    jacobian = np.zeros((p + 2, p + 2), dtype=float)
    jacobian[:p, :p] = -np.mean(
        control_weight[:, None, None]
        * design[:, :, None]
        * design[:, None, :],
        axis=0,
    )
    jacobian[p, p] = -np.mean(d)
    jacobian[p + 1, :p] = np.mean(
        (control_weight * (y - mu0))[:, None] * design, axis=0
    )
    jacobian[p + 1, p + 1] = -np.mean(control_weight)

    target_gradient = np.zeros(p + 2, dtype=float)
    target_gradient[p] = 1.0
    target_gradient[p + 1] = -1.0
    influence = -(
        moments @ np.linalg.inv(jacobian).T @ target_gradient
    ) / len(y)
    se = float(np.sqrt(np.sum(influence**2)))
    return tau, se, beta


class LiMatsushitaOracleTests(unittest.TestCase):
    def test_exact_ipt_and_dript_match_published_cbps_oracle(self):
        data = two_period_panel()
        oracle_tau, oracle_se, _ = published_cbps_oracle(data)
        fit_args = dict(
            data=data,
            outcome="y",
            unit="id",
            time="time",
            first_treat="g",
            covariates=["x"],
        )
        results = []
        for method in ("ipt", "dr-ipt"):
            result = DRLPDID(
                estimation_method=method,
                horizons=(-1, 0),
                inference="cluster",
                small_sample_correction="none",
                or_slope_structure="common",
            ).fit(**fit_args)
            row = result.event_study.set_index("horizon").loc[0]
            results.append(row)
            self.assertAlmostEqual(float(row["estimate"]), oracle_tau, places=9)
            self.assertAlmostEqual(float(row["se"]), oracle_se, places=7)

        self.assertAlmostEqual(
            float(results[0]["estimate"]), float(results[1]["estimate"]),
            places=10,
        )
        self.assertAlmostEqual(
            float(results[0]["se"]), float(results[1]["se"]), places=7
        )


if __name__ == "__main__":
    unittest.main()
