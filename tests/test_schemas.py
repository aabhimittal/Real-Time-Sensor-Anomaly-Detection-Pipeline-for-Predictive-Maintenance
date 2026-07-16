"""Round-trip and contract tests for the shared wire schemas."""

from __future__ import annotations

from pipeline.schemas import (
    Anomaly,
    AnomalySeverity,
    MaintenanceAlert,
    SensorReading,
    SensorType,
)


def test_sensor_reading_roundtrip():
    r = SensorReading(
        asset_id="asset-001",
        sensor_type=SensorType.VIBRATION,
        value=2.7,
        event_time_ms=1_700_000_000_000,
        site="site-a",
    )
    back = SensorReading.from_json(r.to_json())
    assert back == r
    assert back.unit == "mm/s"  # derived default filled in
    assert back.kafka_key == "asset-001"


def test_sensor_type_topic_mapping():
    assert SensorType.TEMPERATURE.topic == "sensor.temperature"
    assert SensorType.PRESSURE.unit == "kPa"


def test_anomaly_roundtrip():
    a = Anomaly(
        asset_id="asset-001",
        sensor_type=SensorType.TEMPERATURE,
        value=90.0,
        baseline_mean=65.0,
        baseline_std=1.0,
        z_score=25.0,
        event_time_ms=1_700_000_000_000,
        detector="zscore",
    )
    assert Anomaly.from_json(a.to_json()) == a


def test_maintenance_alert_roundtrip():
    m = MaintenanceAlert(
        asset_id="asset-001",
        severity=AnomalySeverity.CRITICAL,
        reason="bearing wear",
        contributing_sensors=["vibration", "temperature"],
        event_time_ms=1_700_000_000_000,
        recommended_action="inspect",
        dedup_key="asset-001:bearing_wear",
    )
    back = MaintenanceAlert.from_json(m.to_json())
    assert back == m
    assert back.severity is AnomalySeverity.CRITICAL


def test_severity_ordering():
    assert AnomalySeverity.CRITICAL.rank > AnomalySeverity.WARNING.rank
    assert AnomalySeverity.WARNING.rank > AnomalySeverity.INFO.rank
