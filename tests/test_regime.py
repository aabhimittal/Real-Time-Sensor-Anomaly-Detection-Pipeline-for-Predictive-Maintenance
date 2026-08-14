"""Tests for operating-regime detection and alert gating.

The headline behaviour: a machine that is simply switched off must not page
anybody, while a genuine fault on a *running* machine must still get through.
Getting the first without losing the second is the whole difficulty.
"""

from __future__ import annotations

from flink_jobs.anomaly_job import run_local
from pipeline.regime import (
    OperatingRegime,
    RegimeThresholds,
    RegimeTracker,
    classify,
    regime_from_feature_vector,
)
from pipeline.schemas import SensorReading, SensorType
from pipeline.sensors import Asset

WINDOW_MS = 10_000


def _run(asset, duration_ms=300_000, step_ms=200):
    readings = [asset.sample(st, t) for t in range(0, duration_ms, step_ms) for st in SensorType]
    _a, ungated = run_local(readings, gate_by_regime=False)
    _b, gated, proc = run_local(readings, gate_by_regime=True, return_processor=True)
    return ungated, gated, proc


# ---------------------------------------------------------------------------
# Stateless classification
# ---------------------------------------------------------------------------
def test_classify_running_idle_off():
    assert classify(2.5, 300.0) is OperatingRegime.RUNNING
    assert classify(0.02, 1.0) is OperatingRegime.OFF
    assert classify(0.8, 75.0) is OperatingRegime.IDLE
    # Spinning at speed but unloaded is idle, not running.
    assert classify(2.5, 20.0) is OperatingRegime.IDLE


def test_classify_unknown_without_vibration():
    assert classify(None, 300.0) is OperatingRegime.UNKNOWN


def test_unknown_fails_open():
    """Uncertainty must never be a reason to stay silent - a missed real fault is
    far worse than a spurious page."""
    assert OperatingRegime.UNKNOWN.alertable is True
    assert OperatingRegime.RUNNING.alertable is True
    assert OperatingRegime.OFF.alertable is False
    assert OperatingRegime.IDLE.alertable is False
    assert OperatingRegime.STARTUP.alertable is False


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------
def test_first_observation_does_not_trigger_startup_suppression():
    """Discovering an already-running machine is not a startup event; treating it
    as one would blind the pipeline for 30s after every deploy."""
    tr = RegimeTracker()
    tr.observe("a1", 2.5, 300.0, 0)
    assert tr.regime_of("a1", 0) is OperatingRegime.RUNNING
    assert tr.should_alert("a1", 0) is True


def test_hysteresis_prevents_flapping():
    """A machine hovering on a threshold must not toggle state every sample."""
    tr = RegimeTracker(RegimeThresholds(min_dwell_ms=5_000, stop_dwell_ms=5_000))
    tr.observe("a1", 2.5, 300.0, 0)
    # A single dip below threshold should not be accepted.
    assert tr.observe("a1", 0.1, 1.0, 1_000) is None
    assert tr.regime_of("a1", 1_000) is OperatingRegime.RUNNING


def test_transition_accepted_after_dwell():
    tr = RegimeTracker(RegimeThresholds(stop_dwell_ms=2_000))
    tr.observe("a1", 2.5, 300.0, 0)
    tr.observe("a1", 0.1, 1.0, 1_000)
    tr_out = tr.observe("a1", 0.1, 1.0, 4_000)
    assert tr_out is not None
    assert tr_out.previous is OperatingRegime.RUNNING
    assert tr_out.current is OperatingRegime.OFF


def test_startup_settling_suppresses_after_restart():
    """Inrush transients on start are expected, not faults."""
    tr = RegimeTracker(RegimeThresholds(min_dwell_ms=0, startup_settle_ms=30_000))
    tr.observe("a1", 0.02, 1.0, 0)  # starts OFF
    tr.observe("a1", 2.5, 300.0, 10_000)  # candidate RUNNING
    tr.observe("a1", 2.5, 300.0, 10_001)  # accepted
    assert tr.regime_of("a1", 12_000) is OperatingRegime.STARTUP
    assert tr.should_alert("a1", 12_000) is False
    # ...and resumes alerting once settled.
    assert tr.regime_of("a1", 50_000) is OperatingRegime.RUNNING
    assert tr.should_alert("a1", 50_000) is True


def test_suppression_reason_is_always_explainable():
    """An operator who cannot learn why the system stayed quiet stops trusting it."""
    tr = RegimeTracker()
    tr.observe("a1", 0.02, 1.0, 0)
    assert "shut down" in tr.suppression_reason("a1", 0)
    tr2 = RegimeTracker()
    tr2.observe("b1", 2.5, 300.0, 0)
    assert tr2.suppression_reason("b1", 0) is None


def test_utilisation_report():
    tr = RegimeTracker(RegimeThresholds(min_dwell_ms=0, stop_dwell_ms=0))
    ts = []
    ts.append(tr.observe("a1", 2.5, 300.0, 0))
    tr.observe("a1", 0.02, 1.0, 50_000)
    ts.append(tr.observe("a1", 0.02, 1.0, 50_001))
    util = tr.utilisation([t for t in ts if t], end_ms=100_000)
    assert abs(util["running"] - 0.5) < 0.01
    assert abs(util["off"] - 0.5) < 0.01


# ---------------------------------------------------------------------------
# The reason this module exists
# ---------------------------------------------------------------------------
def test_planned_shutdown_raises_no_alerts():
    asset = Asset("a1").seed(5)
    asset.schedule_state("off", 60_000, 240_000)
    ungated, gated, proc = _run(asset, 360_000)
    assert ungated, "un-gated pipeline should be noisy on a shutdown (that's the bug)"
    assert gated == [], f"a switched-off machine must not page anybody, got {gated}"
    # suppressed_count counts readings that were not condition-monitored, since
    # gating happens before the detectors rather than after the alert is built.
    assert proc.suppressed_count > 0


def test_idle_period_raises_no_alerts():
    asset = Asset("c1").seed(9)
    asset.schedule_state("idle", 60_000, 240_000)
    ungated, gated, _p = _run(asset)
    assert ungated
    assert gated == []


def test_real_faults_still_alert_when_running():
    """Gating must not buy quiet by going blind."""
    for kind, seed in (("bearing_wear", 11), ("seal_leak", 3), ("imbalance", 4)):
        asset = Asset(f"{kind}-asset").seed(seed)
        asset.inject_fault(kind, start_ms=30_000, ramp_ms=20_000)
        ungated, gated, _p = _run(asset, 180_000)
        assert gated, f"{kind} on a running machine must still alert"
        assert len(gated) == len(ungated), f"{kind} alerts must not be suppressed"


def test_pressure_only_collapse_is_not_mistaken_for_shutdown():
    """A seal failure drops pressure while the shaft keeps turning. Requiring
    *both* channels to corroborate is what stops that being read as a stop."""
    tr = RegimeTracker()
    r_vib = SensorReading("a1", SensorType.VIBRATION, 2.5, 0)
    r_press = SensorReading("a1", SensorType.PRESSURE, 300.0, 0)
    tr.observe_reading(r_vib)
    tr.observe_reading(r_press)
    assert tr.regime_of("a1", 0) is OperatingRegime.RUNNING
    # Pressure collapses, vibration stays healthy -> not an immediate stop.
    tr.observe_reading(SensorReading("a1", SensorType.PRESSURE, 5.0, 100))
    tr.observe_reading(SensorReading("a1", SensorType.VIBRATION, 2.5, 100))
    assert tr.regime_of("a1", 100) is OperatingRegime.RUNNING


def test_abrupt_stop_is_detected_immediately():
    """Two independent channels collapsing together cannot be noise, so it needs
    no confirmation delay - every second of delay is a spurious page."""
    tr = RegimeTracker()
    tr.observe_reading(SensorReading("a1", SensorType.VIBRATION, 2.5, 0))
    tr.observe_reading(SensorReading("a1", SensorType.PRESSURE, 300.0, 0))
    tr.observe_reading(SensorReading("a1", SensorType.VIBRATION, 0.02, 100))
    tr.observe_reading(SensorReading("a1", SensorType.PRESSURE, 1.0, 100))
    assert tr.regime_of("a1", 100) is OperatingRegime.OFF
    assert tr.should_alert("a1", 100) is False


def test_restart_is_reported_as_a_transition():
    asset = Asset("a1").seed(5)
    asset.schedule_state("off", 60_000, 180_000)
    _u, _g, proc = _run(asset, 300_000)
    kinds = [(t.previous.value, t.current.value) for t in proc.transitions]
    assert ("running", "off") in kinds
    assert any(cur == "running" for _prev, cur in kinds[1:]), "restart must be seen"


def test_regime_from_feature_vector():
    from pipeline.features import window_features

    asset = Asset("a1").seed(5)
    readings = [asset.sample(st, t) for t in range(0, 20_000, 200) for st in SensorType]
    fv = window_features(readings, WINDOW_MS)[0]
    assert regime_from_feature_vector(fv) is OperatingRegime.RUNNING
