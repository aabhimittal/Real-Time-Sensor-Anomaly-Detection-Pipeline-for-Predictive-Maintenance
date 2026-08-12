"""Edge-case tests for the data-integrity guard.

Every case here corresponds to a way real telemetry arrives broken, and to a way
the un-guarded pipeline was demonstrably corrupted by it.
"""

from __future__ import annotations

import math

from pipeline.detection import EwmaDetector, RollingStats, ZScoreDetector
from pipeline.integrity import (
    IntegrityGuard,
    IntegrityPolicy,
    RejectReason,
)
from pipeline.schemas import SensorReading, SensorType


def R(value, t=1000, st=SensorType.VIBRATION, asset="a1"):
    return SensorReading(asset_id=asset, sensor_type=st, value=value, event_time_ms=t)


# ---------------------------------------------------------------------------
# Non-finite values: the permanent-poisoning bug
# ---------------------------------------------------------------------------
def test_rolling_stats_refuses_nan_and_stays_usable():
    """A NaN folded into the running sums can never be evicted - the baseline
    would stay NaN forever and that sensor would silently never alert again."""
    s = RollingStats(window=10)
    for _ in range(5):
        s.update(2.5)
    assert s.update(float("nan")) is False
    assert s.update(float("inf")) is False
    assert s.update(float("-inf")) is False
    for _ in range(10):
        s.update(2.5)
    assert math.isfinite(s.mean)
    assert math.isclose(s.mean, 2.5, rel_tol=1e-9)
    assert math.isfinite(s.std)


def test_rolling_stats_resync_eliminates_drift():
    """Incremental sums drift over a long-running job; the periodic exact resync
    must keep the rolling mean equal to a from-scratch computation."""
    import random

    rng = random.Random(0)
    s = RollingStats(window=50)
    values = [rng.gauss(1e6, 5) for _ in range(5000)]  # large magnitudes worsen drift
    for v in values:
        s.update(v)
    exact = sum(values[-50:]) / 50
    assert abs(s.mean - exact) < 1e-6


def test_ewma_detector_refuses_non_finite():
    """EWMA has no window to evict from, so contamination is irreversible."""
    det = EwmaDetector()
    assert det.observe(R(float("nan"))) is None
    assert det._n == {}  # state untouched
    for i in range(60):
        det.observe(R(2.5, t=i))
    assert all(math.isfinite(v) for v in det._mean.values())


def test_zscore_survives_a_poisoned_reading_and_still_detects():
    """End-to-end: a garbage packet must not blind the detector permanently."""
    import random

    rng = random.Random(1)
    det = ZScoreDetector(window=50, threshold=4.0)
    guard = IntegrityGuard()
    for i in range(100):
        r = R(2.5 + rng.gauss(0, 0.1), t=i)
        if guard.check(r)[0]:
            det.observe(r)
    bad = R(float("nan"), t=101)
    if guard.check(bad)[0]:  # must be rejected
        det.observe(bad)
    for i in range(102, 160):
        r = R(2.5 + rng.gauss(0, 0.1), t=i)
        if guard.check(r)[0]:
            det.observe(r)
    hit = det.observe(R(10.0, t=200))
    assert hit is not None, "detector must still be able to fire after bad data"


def test_guard_rejects_non_finite():
    g = IntegrityGuard()
    for bad in (float("nan"), float("inf"), float("-inf")):
        ok, reason = g.check(R(bad))
        assert not ok and reason is RejectReason.NON_FINITE


# ---------------------------------------------------------------------------
# Duplicates: Kafka is at-least-once
# ---------------------------------------------------------------------------
def test_guard_suppresses_duplicate_redelivery():
    g = IntegrityGuard()
    r = R(2.5, t=1000)
    assert g.check(r)[0] is True
    ok, reason = g.check(r)
    assert not ok and reason is RejectReason.DUPLICATE
    assert g.stats.accepted == 1


def test_distinct_values_at_same_timestamp_are_not_duplicates():
    """High-rate sensors legitimately emit more than one sample per millisecond;
    dropping those as duplicates would discard real data."""
    g = IntegrityGuard()
    assert g.check(R(2.5, t=1000))[0] is True
    assert g.check(R(2.7, t=1000))[0] is True


def test_dedup_memory_is_bounded():
    g = IntegrityGuard(policy=IntegrityPolicy(dedup_capacity=100))
    for i in range(500):
        g.check(R(float(i), t=1000 + i))
    assert len(g._seen) <= 100


# ---------------------------------------------------------------------------
# Clock skew
# ---------------------------------------------------------------------------
def test_guard_rejects_future_timestamps():
    """A sensor with a wrong RTC would otherwise drag the watermark forward and
    make every subsequent correct reading look impossibly late."""
    g = IntegrityGuard()
    g.check(R(2.5, t=1_000_000))
    ok, reason = g.check(R(2.5, t=1_000_000 + 365 * 86_400_000))
    assert not ok and reason is RejectReason.FUTURE_SKEW


def test_guard_rejects_absurdly_old_timestamps():
    g = IntegrityGuard()
    g.check(R(2.5, t=30 * 86_400_000))
    ok, reason = g.check(R(2.5, t=1000))
    assert not ok and reason is RejectReason.STALE_SKEW


def test_small_forward_jitter_is_accepted():
    """Sensors are allowed to be slightly ahead; only a broken clock is refused."""
    g = IntegrityGuard()
    g.check(R(2.5, t=1_000_000))
    assert g.check(R(2.6, t=1_000_000 + 30_000))[0] is True


# ---------------------------------------------------------------------------
# Late data
# ---------------------------------------------------------------------------
def test_late_data_within_budget_is_accepted_and_measured():
    g = IntegrityGuard(policy=IntegrityPolicy(allowed_lateness_ms=60_000))
    g.check(R(2.5, t=500_000))
    assert g.check(R(2.6, t=470_000))[0] is True
    assert g.stats.max_accepted_lateness_ms == 30_000


def test_data_later_than_budget_is_dropped_not_misattributed():
    """Silently folding a too-late reading into whatever window is currently open
    attributes one interval's measurements to another."""
    g = IntegrityGuard(policy=IntegrityPolicy(allowed_lateness_ms=60_000))
    g.check(R(2.5, t=500_000))
    ok, reason = g.check(R(2.6, t=400_000))
    assert not ok and reason is RejectReason.TOO_LATE


# ---------------------------------------------------------------------------
# Physically impossible values
# ---------------------------------------------------------------------------
def test_guard_rejects_below_absolute_zero():
    g = IntegrityGuard()
    ok, reason = g.check(R(-300.0, st=SensorType.TEMPERATURE))
    assert not ok and reason is RejectReason.OUT_OF_RANGE


def test_guard_rejects_negative_pressure_and_vibration():
    g = IntegrityGuard()
    assert g.check(R(-1.0, st=SensorType.PRESSURE))[1] is RejectReason.OUT_OF_RANGE
    assert g.check(R(-1.0, st=SensorType.VIBRATION))[1] is RejectReason.OUT_OF_RANGE


def test_extreme_but_possible_value_is_kept():
    """A genuinely catastrophic reading must reach the detectors - the guard
    filters broken *sensors*, not broken *machines*."""
    g = IntegrityGuard()
    assert g.check(R(45.0, st=SensorType.VIBRATION))[0] is True


# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------
def test_stats_account_for_every_rejection():
    g = IntegrityGuard()
    g.check(R(2.5, t=1000))
    g.check(R(float("nan"), t=1001))
    g.check(R(2.5, t=1000))
    assert g.stats.total_seen == 3
    assert g.stats.accepted == 1
    assert g.stats.total_rejected == 2
    d = g.stats.to_dict()
    assert d["rejected"]["non_finite"] == 1
    assert d["rejected"]["duplicate"] == 1
    assert 0 < d["reject_rate"] <= 1


def test_filter_returns_only_clean_readings():
    g = IntegrityGuard()
    readings = [R(2.5, t=1000), R(float("nan"), t=1001), R(2.6, t=1002)]
    assert len(g.filter(readings)) == 2
