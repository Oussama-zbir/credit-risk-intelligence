"""Is one model's lead on the test window larger than test-sample noise?

Two models scored on the same loans are compared with a **paired bootstrap**:
each replicate redraws the test loans with replacement, scores *both* models
on the same redraw, and keeps the difference. Pairing matters: both models
find the same loans easy or hard, so their metric errors are strongly
correlated, and the spread of the difference is far smaller than two separate
intervals would suggest. Overlapping per-model intervals are therefore not
evidence of a tie.

The interval is the percentile interval of the replicate differences. It
answers one question only — would this lead survive a different draw of
loans from the same window? It does not cover the variance of fitting the
models, nor the change from one window to the next, which is usually larger
(the booster lost 0.08 AUC between its training and test windows). Loans are
resampled independently, so shared shocks within an issue month are ignored.

A replicate is a vector of integer weights (how many times each loan was
drawn). Brier score and log loss are weighted means of per-loan losses. AUC is
computed from the weights without re-sorting: each model's scores are sorted
once, and a replicate only re-aggregates weighted defaulters and non-defaulters
per distinct score, so thousands of replicates over 100k+ loans stay cheap.
Ties count one half, as in `roc_auc_score`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from credit_risk.models.metrics import MetricError, _checked

type FloatArray = npt.NDArray[np.float64]

REPLICATES = 2_000
CONFIDENCE = 0.95
# Same clipping as sklearn's log_loss, so a PD of exactly 0 or 1 stays finite.
_EPS = float(np.finfo(np.float64).eps)


@dataclass(frozen=True, slots=True)
class Difference:
    """Metric of model `a` minus metric of model `b` on the same loans."""

    metric: str
    higher_is_better: bool
    a: float
    b: float
    low: float
    high: float

    @property
    def estimate(self) -> float:
        return self.a - self.b

    @property
    def verdict(self) -> str:
        """Which model the interval favours, or `no clear difference` if it spans 0."""
        if self.low <= 0 <= self.high:
            return "no clear difference"
        a_larger = self.low > 0
        return "a better" if a_larger == self.higher_is_better else "b better"


class _WeightedAUC:
    """AUC of fixed scores under any integer weighting of the loans."""

    def __init__(self, y: npt.NDArray[np.int8], p: FloatArray) -> None:
        distinct, self._group = np.unique(p, return_inverse=True)
        self._groups = distinct.size
        self._default = y.astype(np.float64)

    def __call__(self, weights: FloatArray) -> float:
        bad = np.bincount(self._group, weights * self._default, minlength=self._groups)
        good = np.bincount(self._group, weights * (1 - self._default), minlength=self._groups)
        # Goods scored strictly below each group, in increasing order of score.
        below = np.cumsum(good) - good
        pairs = bad.sum() * good.sum()
        if pairs == 0:
            return float("nan")
        return float((bad * (below + good / 2)).sum() / pairs)


def _losses(y: npt.NDArray[np.int8], p: FloatArray) -> tuple[FloatArray, FloatArray]:
    clipped = np.clip(p, _EPS, 1 - _EPS)
    brier = (p - y) ** 2
    log_loss = -(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
    return brier, log_loss


def paired_bootstrap(
    y_true: npt.ArrayLike,
    pd_a: npt.ArrayLike,
    pd_b: npt.ArrayLike,
    *,
    replicates: int = REPLICATES,
    confidence: float = CONFIDENCE,
    seed: int = 0,
) -> tuple[Difference, ...]:
    """AUC, Brier and log-loss differences (a - b) with paired percentile intervals."""
    y, a = _checked(y_true, pd_a)
    _, b = _checked(y_true, pd_b)
    if a.shape != b.shape:
        raise MetricError(f"the two models scored {a.size} and {b.size} loans")
    if replicates < 100:
        raise MetricError(f"{replicates} replicates are too few for a percentile interval")
    if not 0 < confidence < 1:
        raise MetricError(f"confidence must be in (0, 1), got {confidence}")

    auc_a, auc_b = _WeightedAUC(y, a), _WeightedAUC(y, b)
    brier_a, log_a = _losses(y, a)
    brier_b, log_b = _losses(y, b)
    brier_diff, log_diff = brier_a - brier_b, log_a - log_b

    rng = np.random.default_rng(seed)
    loans = y.size
    draws = np.empty((3, replicates))
    for r in range(replicates):
        weights = np.bincount(rng.integers(0, loans, loans), minlength=loans).astype(np.float64)
        draws[0, r] = auc_a(weights) - auc_b(weights)
        draws[1, r] = weights @ brier_diff / loans
        draws[2, r] = weights @ log_diff / loans

    everyone = np.ones(loans)
    # A redraw with a single class has no AUC. Dropping such redraws would bias
    # the interval towards samples rich in defaults, so any one is an error.
    if not np.isfinite(draws[0]).all():
        raise MetricError("a redraw held a single class: too few defaults for an AUC interval")
    tail = 100 * (1 - confidence) / 2
    rows = (
        ("AUC", True, auc_a(everyone), auc_b(everyone), draws[0]),
        ("Brier", False, float(brier_a.mean()), float(brier_b.mean()), draws[1]),
        ("log loss", False, float(log_a.mean()), float(log_b.mean()), draws[2]),
    )
    return tuple(
        Difference(
            metric=metric,
            higher_is_better=higher,
            a=value_a,
            b=value_b,
            low=float(np.percentile(spread, tail)),
            high=float(np.percentile(spread, 100 - tail)),
        )
        for metric, higher, value_a, value_b, spread in rows
    )
