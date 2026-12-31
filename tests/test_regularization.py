import math
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from credit_risk.models.regularization import HAS_ALPHA, inverse_strength, logistic_regression


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3))
    y = (x @ [1.5, -0.5, 0.2] + rng.logistic(size=500) > 0).astype(int)
    return x, y


@pytest.mark.parametrize("c", [0.1, 1.0, 4.0, math.inf])
def test_strength_round_trips_through_the_installed_scikit_learn(c: float) -> None:
    assert inverse_strength(logistic_regression(c)) == c


@pytest.mark.parametrize("c", [0.0, -1.0, math.nan])
def test_non_positive_strength_is_rejected(c: float) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        logistic_regression(c)


@pytest.mark.parametrize("c", [0.25, 1.0, math.inf])
def test_fits_without_deprecation_warnings(c: float) -> None:
    x, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        logistic_regression(c, max_iter=2000).fit(x, y)


@pytest.mark.skipif(not HAS_ALPHA, reason="scikit-learn < 1.10 has only C")
@pytest.mark.parametrize("c", [0.25, 1.0, math.inf])
def test_alpha_reproduces_the_deprecated_c_exactly(c: float) -> None:
    # Published artifacts were fitted with C; switching to alpha must not move a PD.
    x, y = _data()
    new = logistic_regression(c, max_iter=2000).fit(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        old = LogisticRegression(C=c, max_iter=2000).fit(x, y)
    np.testing.assert_array_equal(new.coef_, old.coef_)
    np.testing.assert_array_equal(new.predict_proba(x), old.predict_proba(x))
