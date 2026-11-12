import numpy as np
import pytest


sklearn = pytest.importorskip("sklearn")

from pydrlpdid.learners import NaturalSplineRidge, make_ridge_logit


def test_natural_spline_ridge_keeps_binary_columns_linear():
    x = np.linspace(-2.0, 2.0, 80)
    X = np.column_stack(
        [np.ones_like(x), (np.arange(len(x)) % 2).astype(float), x]
    )
    y = x ** 2 + 0.25 * X[:, 1]
    learner = NaturalSplineRidge(spline_df=4, alpha=1.0).fit(X, y)
    prediction = learner.predict(X[:7])
    assert learner.linear_columns_ == (0, 1)
    assert learner.spline_columns_ == (2,)
    assert prediction.shape == (7,)
    assert np.isfinite(prediction).all()


def test_reference_propensity_is_an_unweighted_probability_learner():
    x = np.linspace(-2.0, 2.0, 80)
    X = np.column_stack([np.ones_like(x), x])
    d = (x + 0.2 * np.sin(3.0 * x) > 0.0).astype(int)
    learner = make_ridge_logit(seed=11, C=1.0).fit(X, d)
    probabilities = learner.predict_proba(X)
    assert probabilities.shape == (80, 2)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
