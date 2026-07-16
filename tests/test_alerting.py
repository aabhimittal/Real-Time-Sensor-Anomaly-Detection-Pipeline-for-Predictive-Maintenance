"""Tests for the alerting policy layer."""

from __future__ import annotations

from pipeline.alerting import AlertGenerator, AlertPolicy
from pipeline.schemas import Anomaly, AnomalySeverity, SensorType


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


def test_correlated_fault_alerts_immediately():
    gen = AlertGenerator()
    alerts = gen.process([_anom(SensorType.VIBRATION, 1000), _anom(SensorType.TEMPERATURE, 2000)])
    assert len(alerts) == 1
    assert alerts[0].severity is AnomalySeverity.CRITICAL
    assert "vibration" in alerts[0].contributing_sensors


def test_single_sensor_requires_persistence():
    gen = AlertGenerator(AlertPolicy(persist_count=3, cooldown_ms=0))
    # First two single-sensor anomalies must NOT alert.
    assert gen.process([_anom(SensorType.PRESSURE, 1000)]) == []
    assert gen.process([_anom(SensorType.PRESSURE, 2000)]) == []
    # Third one crosses the persistence threshold.
    alerts = gen.process([_anom(SensorType.PRESSURE, 3000)])
    assert len(alerts) == 1
    assert alerts[0].contributing_sensors == ["pressure"]


def test_cooldown_suppresses_duplicate_alerts():
    gen = AlertGenerator(AlertPolicy(cooldown_ms=300_000))
    first = gen.process([_anom(SensorType.VIBRATION, 1000), _anom(SensorType.TEMPERATURE, 2000)])
    assert len(first) == 1
    # Same fault 1s later -> suppressed by cool-down.
    second = gen.process([_anom(SensorType.VIBRATION, 3000), _anom(SensorType.TEMPERATURE, 4000)])
    assert second == []


def test_cooldown_expires():
    gen = AlertGenerator(AlertPolicy(cooldown_ms=1000))
    gen.process([_anom(SensorType.VIBRATION, 0), _anom(SensorType.TEMPERATURE, 0)])
    # Far in the future -> cool-down has expired, alert fires again.
    later = gen.process(
        [_anom(SensorType.VIBRATION, 10_000), _anom(SensorType.TEMPERATURE, 10_000)]
    )
    assert len(later) == 1


def test_correlated_suppresses_single_sensor_for_same_asset():
    gen = AlertGenerator(AlertPolicy(persist_count=1, cooldown_ms=0))
    alerts = gen.process([_anom(SensorType.VIBRATION, 1000), _anom(SensorType.TEMPERATURE, 2000)])
    # Only the correlated alert, not extra single-sensor alerts for same asset.
    assert len(alerts) == 1
    assert len(alerts[0].contributing_sensors) == 2


def test_severity_scales_with_zscore():
    gen = AlertGenerator(AlertPolicy(persist_count=1, cooldown_ms=0))
    alerts = gen.process([_anom(SensorType.PRESSURE, 1000, z=9.0)])
    assert alerts[0].severity is AnomalySeverity.CRITICAL


def test_decay_resets_persistence():
    gen = AlertGenerator(AlertPolicy(persist_count=3, cooldown_ms=0))
    gen.process([_anom(SensorType.PRESSURE, 1000)])
    gen.process([_anom(SensorType.PRESSURE, 2000)])
    # Stream recovered: decay clears the counter.
    gen.decay(seen_keys=[])
    # Now a single anomaly should not immediately alert (counter was reset).
    assert gen.process([_anom(SensorType.PRESSURE, 3000)]) == []
