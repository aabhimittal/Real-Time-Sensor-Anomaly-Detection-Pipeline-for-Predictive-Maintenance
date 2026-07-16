"""Tests for the Spark batch-job reference implementations and Flink run_local.

These exercise the framework-agnostic logic (no Spark/Flink runtime needed),
which is exactly the logic that runs inside the real jobs.
"""

from __future__ import annotations

from flink_jobs.anomaly_job import run_local
from pipeline.schemas import SensorType
from pipeline.sensors import Asset
from spark_jobs.backfill import replay
from spark_jobs.data_quality_audit import audit, audit_series
from spark_jobs.nightly_retrain import compute_baseline, compute_baselines


# ---------------------------------------------------------------------------
# nightly_retrain
# ---------------------------------------------------------------------------
def test_compute_baseline_is_robust_to_outliers():
    # Mostly ~65 with a few large fault excursions; median must ignore them.
    values = [65.0] * 100 + [200.0] * 5
    b = compute_baseline("asset-001", "temperature", values)
    assert abs(b.median - 65.0) < 0.5
    assert b.n == 105
    assert b.p99 >= b.median


def test_compute_baselines_groups_by_asset_and_sensor():
    rows = [
        {"asset_id": "a1", "sensor_type": "vibration", "value": 2.5},
        {"asset_id": "a1", "sensor_type": "vibration", "value": 2.7},
        {"asset_id": "a1", "sensor_type": "temperature", "value": 65.0},
        {"asset_id": "a2", "sensor_type": "vibration", "value": 3.0},
    ]
    baselines = compute_baselines(rows)
    keys = {(b.asset_id, b.sensor_type) for b in baselines}
    assert keys == {("a1", "vibration"), ("a1", "temperature"), ("a2", "vibration")}


# ---------------------------------------------------------------------------
# data_quality_audit
# ---------------------------------------------------------------------------
def test_audit_flags_stuck_sensor():
    f = audit_series("a1", "pressure", [300.0] * 100)
    assert "stuck_sensor" in f.issues
    assert not f.ok


def test_audit_flags_calibration_drift():
    f = audit_series("a1", "temperature", [70.0] * 50, prior_median=65.0)
    assert any("calibration_drift" in i for i in f.issues)


def test_audit_flags_range_violation():
    f = audit_series("a1", "temperature", [65.0, 65.0, 500.0])  # 500C impossible
    assert "range_violation" in f.issues
    assert f.out_of_range == 1


def test_audit_healthy_series_is_ok():
    import random

    rng = random.Random(0)
    vals = [65.0 + rng.gauss(0, 0.8) for _ in range(200)]
    f = audit_series("a1", "temperature", vals, prior_median=65.0)
    assert f.ok


def test_audit_groups_rows():
    rows = [{"asset_id": "a1", "sensor_type": "vibration", "value": 2.5} for _ in range(20)]
    findings = audit(rows)
    assert len(findings) == 1
    assert findings[0].n == 20


# ---------------------------------------------------------------------------
# flink run_local + backfill parity
# ---------------------------------------------------------------------------
def test_run_local_detects_injected_fault():
    asset = Asset("asset-000").seed(11)
    asset.inject_fault("bearing_wear", start_ms=0, ramp_ms=0)
    readings = []
    for t in range(0, 30_000, 100):
        for st in (SensorType.VIBRATION, SensorType.TEMPERATURE):
            readings.append(asset.sample(st, t))
    anoms, alerts = run_local(readings)
    assert anoms, "expected anomalies from a full-severity fault"
    assert alerts, "expected at least one maintenance alert"


def test_backfill_replay_matches_live_logic():
    """Backfill must produce the same alerts as the live runner for the same
    input - that parity is the entire point of sharing the detection library."""
    asset = Asset("asset-000").seed(11)
    asset.inject_fault("bearing_wear", start_ms=0, ramp_ms=0)
    rows = []
    for t in range(0, 20_000, 100):
        for st in (SensorType.VIBRATION, SensorType.TEMPERATURE):
            rows.append(asset.sample(st, t).to_dict())

    _anoms, live_alerts = run_local(
        [
            __import__("pipeline.schemas", fromlist=["SensorReading"]).SensorReading.from_dict(r)
            for r in rows
        ]
    )
    backfill_alerts = replay(rows)
    assert [a.to_dict() for a in backfill_alerts] == [a.to_dict() for a in live_alerts]
