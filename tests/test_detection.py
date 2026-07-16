"""Tests for the detection algorithms and CEP correlation."""

from __future__ import annotations

import math

from pipeline.detection import (
    EwmaDetector,
    RollingStats,
    ZScoreDetector,
    correlate,
)
from pipeline.schemas import Anomaly, AnomalySeverity, SensorReading, SensorType


def _reading(value, t=0, sensor=SensorType.VIBRATION, asset="asset-001"):
    return SensorReading(asset_id=asset, sensor_type=sensor, value=value, event_time_ms=t)


# ---------------------------------------------------------------------------
# RollingStats
# ---------------------------------------------------------------------------
def test_rolling_stats_matches_numpy_reference():
    stats = RollingStats(window=100)
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    for v in values:
        stats.update(v)
    assert math.isclose(stats.mean, 3.0)
    # sample std of [1..5] == sqrt(2.5)
    assert math.isclose(stats.std, math.sqrt(2.5), rel_tol=1e-9)


def test_rolling_stats_evicts_old_values():
    stats = RollingStats(window=3)
    for v in [10.0, 10.0, 10.0]:
        stats.update(v)
    assert math.isclose(stats.mean, 10.0)
    # Push in three very different values; the old ones must be evicted.
    for v in [0.0, 0.0, 0.0]:
        stats.update(v)
    assert math.isclose(stats.mean, 0.0)
    assert stats.count == 3


# ---------------------------------------------------------------------------
# ZScoreDetector
# ---------------------------------------------------------------------------
def test_zscore_detector_ignores_normal_data():
    det = ZScoreDetector(window=50, threshold=4.0)
    fired = [det.observe(_reading(2.5 + 0.01 * (i % 5 - 2), t=i)) for i in range(200)]
    assert all(a is None for a in fired)


def test_zscore_detector_flags_spike():
    det = ZScoreDetector(window=50, threshold=4.0)
    for i in range(100):
        assert det.observe(_reading(2.5, t=i)) is None  # zero variance -> never fires
    # introduce small noise so std > 0
    det2 = ZScoreDetector(window=50, threshold=4.0)
    import random

    rng = random.Random(1)
    for i in range(100):
        det2.observe(_reading(2.5 + rng.gauss(0, 0.1), t=i))
    hit = det2.observe(_reading(10.0, t=101))  # massive spike
    assert hit is not None
    assert hit.z_score > 4.0
    assert hit.detector == "zscore"


def test_zscore_warmup_suppresses_early_fires():
    det = ZScoreDetector(window=100, threshold=3.0)
    # First reading can never fire (no baseline yet).
    assert det.observe(_reading(1000.0, t=0)) is None


# ---------------------------------------------------------------------------
# EwmaDetector
# ---------------------------------------------------------------------------
def test_ewma_detector_flags_regime_change():
    det = EwmaDetector(alpha=0.05, threshold=4.0, warmup=30)
    import random

    rng = random.Random(2)
    out = None
    for i in range(60):
        det.observe(_reading(65.0 + rng.gauss(0, 0.5), t=i, sensor=SensorType.TEMPERATURE))
    # sudden jump
    for i in range(60, 65):
        out = det.observe(_reading(85.0, t=i, sensor=SensorType.TEMPERATURE)) or out
    assert out is not None
    assert out.detector == "ewma"


# ---------------------------------------------------------------------------
# CEP correlation
# ---------------------------------------------------------------------------
def _anom(sensor, t, asset="asset-001", z=6.0):
    return Anomaly(
        asset_id=asset,
        sensor_type=sensor,
        value=99.0,
        baseline_mean=1.0,
        baseline_std=1.0,
        z_score=z,
        event_time_ms=t,
        detector="zscore",
    )


def test_correlate_detects_bearing_wear():
    anomalies = [
        _anom(SensorType.VIBRATION, 1000),
        _anom(SensorType.TEMPERATURE, 5000),
    ]
    results = correlate(anomalies, window_ms=60_000)
    names = {r.signature for r in results}
    assert "bearing_wear" in names
    bw = next(r for r in results if r.signature == "bearing_wear")
    assert bw.severity is AnomalySeverity.CRITICAL


def test_correlate_ignores_single_sensor():
    anomalies = [_anom(SensorType.VIBRATION, 1000)]
    assert correlate(anomalies) == []


def test_correlate_respects_time_window():
    anomalies = [
        _anom(SensorType.VIBRATION, 0),
        _anom(SensorType.TEMPERATURE, 120_000),  # 2 min apart
    ]
    assert correlate(anomalies, window_ms=60_000) == []


def test_correlate_separates_assets():
    anomalies = [
        _anom(SensorType.VIBRATION, 1000, asset="asset-001"),
        _anom(SensorType.TEMPERATURE, 2000, asset="asset-002"),
    ]
    # Different assets -> no single asset has both sensors -> no correlation.
    assert correlate(anomalies) == []
