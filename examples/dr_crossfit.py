"""Controlled cross-fitted DR-LP-DiD example.

Install the optional learners first with ``pip install .[crossfit]`` when
running from a clone of the repository.
"""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingRegressor

from pydrlpdid import DRLPDID


def fit_cross_fitted_drlpdid(df):
    return DRLPDID(
        estimation_method="dr-crossfit",
        pre_window=5,
        post_window=10,
        control_group="clean",
        cluster="state",
        cross_fit_folds=5,
        cross_fit_seed=2026,
        ps_learner=HistGradientBoostingClassifier(max_iter=100),
        or_learner=HistGradientBoostingRegressor(max_iter=100),
        pscore_trim=0.01,
        inference="multiplier",
        bootstrap_weights="webb",
        n_bootstrap=999,
        seed=2027,
    ).fit(
        df,
        outcome="y",
        unit="county",
        time="year",
        treatment="treated",
        covariates=["x1", "x2"],
    )
