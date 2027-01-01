import numpy as np
import numpy.typing as npt
import pytest
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from credit_risk.models.compare import Difference, _WeightedAUC, paired_bootstrap
from credit_risk.models.metrics import MetricError

type FloatArray = npt.NDArray[np.float64]


def _loans(n: int, *, seed: int = 0) -> tuple[npt.NDArray[np.int8], FloatArray]:
    """Labels drawn from a known PD, so that PD is a well-calibrated model."""
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n)
    pd_true = 1 / (1 + np.exp(-(risk - 1.7)))
    return (rng.random(n) < pd_true).astype(np.int8), pd_true


def _noisy(pd_true: FloatArray, scale: float, *, seed: int) -> FloatArray:
    """A weaker model: the true log-odds plus noise."""
    rng = np.random.default_rng(seed)
    logit = np.log(pd_true / (1 - pd_true)) + rng.normal(scale=scale, size=pd_true.size)
    return 1 / (1 + np.exp(-logit))


def test_weighted_auc_equals_sklearn_on_the_redrawn_loans() -> None:
    y, p = _loans(3_000)
    p = np.round(p, 2)  # many ties, which must count one half
    rng = np.random.default_rng(1)
    for _ in range(5):
        drawn = rng.integers(0, y.size, y.size)
        weights = np.bincount(drawn, minlength=y.size).astype(np.float64)
        assert _WeightedAUC(y, p)(weights) == pytest.approx(roc_auc_score(y[drawn], p[drawn]))


def test_point_estimates_match_sklearn() -> None:
    y, a = _loans(4_000)
    b = _noisy(a, 1.0, seed=2)
    auc, brier, loss = paired_bootstrap(y, a, b, replicates=200)
    assert (auc.a, auc.b) == pytest.approx((roc_auc_score(y, a), roc_auc_score(y, b)))
    assert (brier.a, brier.b) == pytest.approx((brier_score_loss(y, a), brier_score_loss(y, b)))
    assert (loss.a, loss.b) == pytest.approx((log_loss(y, a), log_loss(y, b)))
    assert auc.low <= auc.estimate <= auc.high


def test_a_clearly_better_model_is_favoured_on_every_metric() -> None:
    y, a = _loans(20_000)
    b = _noisy(a, 1.5, seed=3)
    for d in paired_bootstrap(y, a, b, replicates=300):
        assert d.verdict == "a better", d
    for d in paired_bootstrap(y, b, a, replicates=300):
        assert d.verdict == "b better", d


def test_pairing_resolves_a_gap_that_separate_intervals_would_call_a_tie() -> None:
    # Two models sharing most of their errors: a small, consistent AUC lead.
    y, truth = _loans(20_000, seed=4)
    shared = _noisy(truth, 1.0, seed=5)
    a, b = _noisy(shared, 0.2, seed=6), _noisy(shared, 0.5, seed=7)
    auc = paired_bootstrap(y, a, b, replicates=500)[0]
    assert auc.verdict == "a better"

    # Each model's own 95% interval is far wider than the gap, so they overlap.
    rng = np.random.default_rng(8)
    draws = [rng.integers(0, y.size, y.size) for _ in range(300)]
    own_a = np.percentile([roc_auc_score(y[d], a[d]) for d in draws], [2.5, 97.5])
    own_b = np.percentile([roc_auc_score(y[d], b[d]) for d in draws], [2.5, 97.5])
    assert own_a[0] < own_b[1]
    assert auc.high - auc.low < (own_a[1] - own_a[0]) / 2


def test_the_same_model_twice_is_no_clear_difference_and_reproducible() -> None:
    y, a = _loans(5_000)
    first = paired_bootstrap(y, a, a.copy(), replicates=200, seed=9)
    assert all(d.estimate == 0 and d.verdict == "no clear difference" for d in first)
    b = _noisy(a, 0.3, seed=10)
    assert paired_bootstrap(y, a, b, replicates=200, seed=9) == paired_bootstrap(
        y, a, b, replicates=200, seed=9
    )


def test_two_equally_good_models_are_usually_a_tie() -> None:
    y, truth = _loans(10_000, seed=11)
    ties = sum(
        paired_bootstrap(
            y, _noisy(truth, 0.8, seed=2 * k), _noisy(truth, 0.8, seed=2 * k + 1), replicates=200
        )[0].verdict
        == "no clear difference"
        for k in range(10)
    )
    assert ties >= 8  # nominal 95% coverage; allow for chance


def test_pd_of_exactly_zero_or_one_keeps_log_loss_finite() -> None:
    y = np.array([0, 1] * 100, dtype=np.int8)
    confident = y.astype(np.float64)  # PD 0 for every good, 1 for every bad
    wrong = 1 - confident
    loss = paired_bootstrap(y, confident, wrong, replicates=100)[2]
    assert np.isfinite([loss.a, loss.b, loss.low, loss.high]).all()
    assert loss.verdict == "a better"


@pytest.mark.parametrize(
    ("y", "a", "b", "kwargs", "message"),
    [
        ([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], [0.1, 0.9, 0.2], {}, "equal-length"),
        ([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], [0.1, 0.9, 0.2, 1.8], {}, "probabilities"),
        ([0, 0, 0, 0], [0.1, 0.9, 0.2, 0.8], [0.1, 0.9, 0.2, 0.8], {}, "single class"),
        ([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], [0.2, 0.8, 0.1, 0.9], {"replicates": 10}, "few"),
        ([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], [0.2, 0.8, 0.1, 0.9], {"confidence": 1.0}, "conf"),
    ],
)
def test_rejects_inputs_without_a_meaningful_interval(
    y: list[int], a: list[float], b: list[float], kwargs: dict[str, float], message: str
) -> None:
    with pytest.raises(MetricError, match=message):
        paired_bootstrap(y, a, b, **kwargs)  # type: ignore[arg-type]


def test_too_few_defaults_for_an_auc_interval_is_an_error() -> None:
    y = np.zeros(2_000, dtype=np.int8)
    y[0] = 1  # most redraws miss the only default
    p = np.linspace(0.01, 0.5, y.size)
    with pytest.raises(MetricError, match="single class"):
        paired_bootstrap(y, p, p[::-1].copy(), replicates=200)


@pytest.mark.parametrize(
    ("higher", "low", "high", "verdict"),
    [
        (True, 0.01, 0.02, "a better"),
        (True, -0.02, -0.01, "b better"),
        (False, 0.01, 0.02, "b better"),
        (False, -0.02, -0.01, "a better"),
        (False, -0.01, 0.01, "no clear difference"),
    ],
)
def test_verdict_respects_the_metric_direction(
    higher: bool, low: float, high: float, verdict: str
) -> None:
    assert Difference("m", higher, 0.5, 0.5, low, high).verdict == verdict
