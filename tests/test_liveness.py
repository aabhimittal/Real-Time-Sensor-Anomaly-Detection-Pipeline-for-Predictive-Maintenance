"""Tests for dropout / liveness detection.

A dead sensor sends nothing, and a reading-driven pipeline answers nothing with
nothing - so these are the alerts that only a *time-driven* check can raise.
"""

from __future__ import annotations

from pipeline.liveness import LivenessPolicy, LivenessTracker
from pipeline.regime import OperatingRegime
from pipeline.schemas import AnomalySeverity, SensorReading, SensorType


def R(value=2.5, t=0, st=SensorType.VIBRATION, asset="a1", site="site-a"):
    return SensorReading(asset_id=asset, sensor_type=st, value=value, event_time_ms=t, site=site)


def test_live_sensor_raises_nothing():
    tr = LivenessTracker()
    tr.observe(R(t=0))
    assert tr.check(now_ms=1_000) == []


def test_silent_sensor_is_detected():
    tr = LivenessTracker()
    tr.observe(R(t=0))
    stale = tr.check(now_ms=120_000)
    assert len(stale) == 1
    assert stale[0].sensor_type is SensorType.VIBRATION
    assert stale[0].silent_for_ms == 120_000


def test_brief_gap_is_tolerated():
    """Telemetry is bursty; we want to catch a dead sensor, not a slow one."""
    tr = LivenessTracker()
    tr.observe(R(t=0))
    assert tr.check(now_ms=5_000) == []


def test_severity_escalates_with_silence():
    tr = LivenessTracker()
    tr.observe(R(t=0))
    warn = tr.check(now_ms=60_000)
    assert warn[0].severity is AnomalySeverity.WARNING

    tr2 = LivenessTracker()
    tr2.observe(R(t=0))
    crit = tr2.check(now_ms=3_600_000)
    assert crit[0].severity is AnomalySeverity.CRITICAL


def test_dropout_reported_once_per_outage():
    """One page per outage, not one per timer tick."""
    tr = LivenessTracker()
    tr.observe(R(t=0))
    assert len(tr.check(now_ms=120_000)) == 1
    assert tr.check(now_ms=130_000) == []


def test_recovered_sensor_can_go_stale_again():
    tr = LivenessTracker()
    tr.observe(R(t=0))
    assert len(tr.check(now_ms=120_000)) == 1
    tr.observe(R(t=130_000))  # comes back
    assert tr.check(now_ms=131_000) == []
    assert len(tr.check(now_ms=300_000)) == 1  # and dies again


def test_whole_asset_silence_is_one_alert_not_three():
    """If every sensor stops at once the cause is upstream of the sensors; three
    identical pages help nobody find the gateway that died."""
    tr = LivenessTracker()
    for st in SensorType:
        tr.observe(R(t=0, st=st))
    alerts = tr.alerts(now_ms=600_000)
    assert len(alerts) == 1
    assert alerts[0].dedup_key == "a1:dropout:all"
    assert "stopped reporting entirely" in alerts[0].reason
    assert "gateway" in alerts[0].recommended_action
    assert len(alerts[0].contributing_sensors) == len(SensorType)


def test_single_sensor_dropout_names_that_sensor():
    tr = LivenessTracker()
    for st in SensorType:
        tr.observe(R(t=0, st=st))
    # Two sensors keep reporting right up to now; one died long ago.
    tr.observe(R(t=599_000, st=SensorType.TEMPERATURE))
    tr.observe(R(t=599_000, st=SensorType.PRESSURE))
    alerts = tr.alerts(now_ms=600_000)
    assert len(alerts) == 1
    assert alerts[0].contributing_sensors == ["vibration"]
    assert "dropout" in alerts[0].dedup_key


def test_planned_downtime_is_not_a_dropout():
    """An asset that is legitimately off reports less or not at all; paging for
    that would recreate the very false-positive class regime gating removed."""
    tr = LivenessTracker()
    for st in SensorType:
        tr.observe(R(t=0, st=st))
    quiet = tr.alerts(now_ms=600_000, regime_of=lambda _a: OperatingRegime.OFF)
    assert quiet == []
    # Same silence while running *is* a fault.
    tr2 = LivenessTracker()
    for st in SensorType:
        tr2.observe(R(t=0, st=st))
    loud = tr2.alerts(now_ms=600_000, regime_of=lambda _a: OperatingRegime.RUNNING)
    assert len(loud) == 1


def test_out_of_order_readings_do_not_wind_heartbeat_backwards():
    tr = LivenessTracker()
    tr.observe(R(t=100_000))
    tr.observe(R(t=50_000))  # late arrival
    assert tr._last_seen[("a1", SensorType.VIBRATION)] == 100_000


def test_multiple_assets_tracked_independently():
    tr = LivenessTracker()
    tr.observe(R(t=0, asset="a1"))
    tr.observe(R(t=0, asset="a2"))
    tr.observe(R(t=599_000, asset="a2"))  # a2 is healthy, a1 died at t=0
    stale = tr.check(now_ms=600_000)
    assert [s.asset_id for s in stale] == ["a1"]


def test_min_silence_floor_prevents_high_rate_false_alarms():
    """A 100 Hz sensor missing a handful of 10 ms samples is noise, not an outage;
    without an absolute floor the multiple-based threshold would be ~1 second."""
    tr = LivenessTracker(LivenessPolicy(min_silence_ms=30_000))
    tr.observe(R(t=0, st=SensorType.VIBRATION))
    assert tr.check(now_ms=5_000) == []
