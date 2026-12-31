"""Logistic-regression strength across the scikit-learn `C` -> `alpha` change.

scikit-learn 1.10 deprecated `LogisticRegression(C=...)` for `alpha`, removed in
1.14, with `alpha = 1 / C` defining the same objective (`alpha = 0` is
unpenalised, as `C = inf` was). The pinned runtime (`constraints.txt`) is 1.9.1,
which has no `alpha`, while CI's unpinned job tests the latest release, so the
pipeline has to build and describe the model under both.

The rest of the code keeps speaking `C`: it is what the manifest records
(`regularization_c`) and what published artifacts already contain, and the
conversion is exact for the strengths used here.
"""

from __future__ import annotations

import math
from typing import Any, Final

from sklearn.linear_model import LogisticRegression

HAS_ALPHA: Final[bool] = "alpha" in LogisticRegression().get_params()


def logistic_regression(c: float, **params: Any) -> LogisticRegression:
    """An unfitted `LogisticRegression` with inverse strength `c` (`inf` = unpenalised)."""
    if not c > 0:
        raise ValueError(f"inverse regularisation strength must be positive, got {c}")
    if HAS_ALPHA:
        return LogisticRegression(alpha=0.0 if math.isinf(c) else 1 / c, **params)
    return LogisticRegression(C=c, **params)


def inverse_strength(model: LogisticRegression) -> float:
    """The `C` a model was built with, whichever parameter it was given."""
    c = getattr(model, "C", "deprecated")  # gone entirely from 1.14
    if c == "deprecated":
        alpha = float(model.alpha)
        return math.inf if alpha == 0 else 1 / alpha
    return float(c)
