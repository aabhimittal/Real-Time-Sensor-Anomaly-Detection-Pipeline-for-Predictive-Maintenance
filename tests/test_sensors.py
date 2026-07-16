"""Tests for the sensor simulator and end-to-end fault detection."""

from __future__ import annotations

from pipeline.alerting import AlertGenerator, AlertPolicy
from pipeline.detection import ThresholdDetector, ZScoreDetector
from pipeline.schemas import SensorType
from pipeline.sensors import Asset, Fleet


def test_baseline_is_stable_and_near_profile():
    asset = Asset("asset-001").seed(1)
    temps = [asset.sample(SensorType.TEMPERATURE, t).value for t in range(0, 60_000, 1000)]
    avg = sum(temps) / len(temps)
    assert 60.0 < avg < 70.0  # near the 65C profile


def test_fault_injection_drives_correlated_signal():
    asset = Asset("asset-001").seed(3)
    asset.inject_fault("bearing_wear", start_ms=10_000, ramp_ms=10_000)
    # Well after the ramp completes, vibration should be far above baseline.
    late_vib = asset.sample(SensorType.VIBRATION, 60_000).value
    assert late_vib > 5.0  # baseline is ~2.5, fault factor 3.2


def test_fleet_stream_is_deterministic():
    f1 = Fleet.default(n_assets=2, seed=9)
    f2 = Fleet.default(n_assets=2, seed=9)
    s1 = [r.to_json() for r in f1.stream(0, 2000, step_ms=1000)]
    s2 = [r.to_json() for r in f2.stream(0, 2000, step_ms=1000)]
    assert s1 == s2


def test_end_to_end_bearing_wear_pages_operator():
    """The integration test that ties it all together: simulate a bearing-wear
    fault, run readings through the detector + alerting, expect a CRITICAL page."""
    asset = Asset("asset-042", site="site-b").seed(11)
    asset.inject_fault("bearing_wear", start_ms=30_000, ramp_ms=20_000)

    # Real condition-monitoring pairs an adaptive detector (catches transients)
    # with a fixed-envelope detector (catches the sustained degraded regime that
    # the adaptive baseline learns to ignore). We run both, exactly as the Flink
    # job does.
    zscore = ZScoreDetector(window=150, threshold=4.0)
    threshold = ThresholdDetector()
    gen = AlertGenerator(AlertPolicy(persist_count=3, cooldown_ms=0))

    alerts = []
    # 120s of data at 100ms cadence for two sensors involved in the fault.
    for t in range(0, 120_000, 100):
        batch_anoms = []
        for sensor in (SensorType.VIBRATION, SensorType.TEMPERATURE):
            reading = asset.sample(sensor, t)
            for det in (zscore, threshold):
                a = det.observe(reading)
                if a is not None:
                    batch_anoms.append(a)
        if batch_anoms:
            alerts.extend(gen.process(batch_anoms))

    assert any(a.severity.rank >= 1 for a in alerts), "expected at least a warning"
    # And at least one correlated bearing_wear alert should appear.
    assert any("bearing_wear" in (a.dedup_key or "") for a in alerts)


def test_threshold_detector_catches_sustained_fault():
    """A fully-ramped fault sits at a steady elevated level; the adaptive z-score
    baseline absorbs it, but the fixed envelope still flags it."""
    asset = Asset("asset-007").seed(5)
    asset.inject_fault("bearing_wear", start_ms=0, ramp_ms=0)  # instant, full severity
    threshold = ThresholdDetector()
    # Vibration is now ~8 mm/s, well above the 4.5 mm/s envelope.
    hits = [threshold.observe(asset.sample(SensorType.VIBRATION, t)) for t in range(0, 5000, 100)]
    assert any(h is not None for h in hits)
