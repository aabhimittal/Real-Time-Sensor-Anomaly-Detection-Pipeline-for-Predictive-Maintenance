"""End-to-end industrial edge cases, exercised through the real processor.

The unit tests cover each guard in isolation. These drive whole scenarios through
``AnomalyProcessor`` the way the Flink job does, because the failure modes that
actually bite in production are interactions - a guard that works alone but is
bypassed by the stage in front of it, or a suppression rule that quietly swallows
the one alert that mattered.
"""

from __future__ import annotations

import random

from flink_jobs.anomaly_job import AnomalyProcessor, run_local
from pipeline.fleet import FleetCorrelator, alert_from_event
from pipeline.regime import OperatingRegime
from pipeline.schemas import SensorReading, SensorType
from pipeline.sensors import Asset, Fleet


def _stream(asset, duration_ms, step_ms=200):
    return [asset.sample(st, t) for t in range(0, duration_ms, step_ms) for st in SensorType]


# ---------------------------------------------------------------------------
# Dirty input must not disable the pipeline
# ---------------------------------------------------------------------------
def test_garbage_injected_mid_stream_does_not_blind_the_detectors():
    """The end-to-end version of the NaN-poisoning bug: after a burst of garbage
    the pipeline must still catch a genuine fault."""
    asset = Asset("a1").seed(11)
    asset.inject_fault("bearing_wear", start_ms=60_000, ramp_ms=20_000)
    readings = _stream(asset, 180_000)

    # Splice in the kinds of garbage a flaky ADC and an at-least-once broker emit.
    dirty: list[SensorReading] = []
    for i, r in enumerate(readings):
        dirty.append(r)
        if i % 50 == 0:
            dirty.append(SensorReading(r.asset_id, r.sensor_type, float("nan"), r.event_time_ms))
            dirty.append(SensorReading(r.asset_id, r.sensor_type, float("inf"), r.event_time_ms))
            dirty.append(r)  # duplicate redelivery

    _anoms, alerts, proc = run_local(dirty, return_processor=True)
    assert proc.integrity.stats.total_rejected > 0
    assert proc.integrity.stats.rejected.get("non_finite", 0) > 0
    assert proc.integrity.stats.rejected.get("duplicate", 0) > 0
    assert alerts, "a real fault must still be detected through the noise"


def test_clock_skewed_sensor_does_not_derail_windowing():
    """One device with a dead RTC stamping readings a year ahead must not drag the
    watermark forward and starve every correctly-stamped window."""
    asset = Asset("a1").seed(11)
    asset.inject_fault("bearing_wear", start_ms=60_000, ramp_ms=20_000)
    readings = _stream(asset, 180_000)

    year_ms = 365 * 86_400_000
    dirty = list(readings)
    dirty.insert(
        100,
        SensorReading("a1", SensorType.VIBRATION, 2.5, readings[100].event_time_ms + year_ms),
    )
    _anoms, alerts, proc = run_local(dirty, return_processor=True)
    assert proc.integrity.stats.rejected.get("future_skew", 0) == 1
    assert alerts, "normal processing must continue after a skewed reading"


def test_out_of_order_delivery_is_bounded_not_silently_misattributed():
    asset = Asset("a1").seed(7)
    readings = _stream(asset, 120_000)
    rng = random.Random(4)
    shuffled = list(readings)
    # Local reordering, as a real network produces.
    for i in range(0, len(shuffled) - 10, 10):
        window = shuffled[i : i + 10]
        rng.shuffle(window)
        shuffled[i : i + 10] = window
    _anoms, _alerts, proc = run_local(shuffled, return_processor=True)
    stats = proc.integrity.stats
    assert stats.accepted > 0
    # Anything dropped must be explicitly counted, never silently absorbed.
    assert stats.total_seen == stats.accepted + stats.total_rejected


def test_saturated_sensor_pinned_at_rail_is_still_processed():
    """A transducer pinned at its electrical rail reports a constant extreme value.
    It is physically possible, so it must reach the detectors rather than be
    filtered as garbage - a pinned sensor is a finding, not noise."""
    readings = [SensorReading("a1", SensorType.VIBRATION, 48.0, t) for t in range(0, 60_000, 200)]
    _anoms, _alerts, proc = run_local(readings, return_processor=True)
    assert proc.integrity.stats.rejected.get("out_of_range", 0) == 0
    assert proc.integrity.stats.accepted == len(readings)


# ---------------------------------------------------------------------------
# Operating states
# ---------------------------------------------------------------------------
def test_full_day_cycle_shutdown_restart_produces_no_spurious_pages():
    """An overnight stop and a morning start is the single most common source of
    false alerts in a real deployment."""
    asset = Asset("a1").seed(5)
    asset.schedule_state("off", 120_000, 300_000)
    readings = _stream(asset, 420_000)

    _a, ungated = run_local(readings, gate_by_regime=False)
    _b, gated, proc = run_local(readings, return_processor=True)
    assert ungated, "the un-gated pipeline is noisy here - that is the bug"
    assert gated == []
    kinds = [(t.previous.value, t.current.value) for t in proc.transitions]
    assert ("running", "off") in kinds


def test_rapid_cycling_does_not_flap_the_state_machine():
    """A machine started and stopped repeatedly must not emit a transition per
    sample, and must not re-arm a startup window on every jitter."""
    asset = Asset("a1").seed(5)
    for i in range(4):
        start = 60_000 + i * 60_000
        asset.schedule_state("off", start, start + 30_000)
    readings = _stream(asset, 360_000)
    _a, alerts, proc = run_local(readings, return_processor=True)
    # 4 stop/start pairs -> at most a handful of transitions, not hundreds.
    assert len(proc.transitions) < 20
    assert alerts == []


def test_fault_that_begins_during_startup_is_caught_once_settled():
    """Startup suppression must be a delay, not a permanent blind spot."""
    asset = Asset("a1").seed(11)
    asset.schedule_state("off", 0, 60_000)
    asset.inject_fault("bearing_wear", start_ms=60_000, ramp_ms=20_000)
    readings = _stream(asset, 300_000)
    _a, alerts, proc = run_local(readings, return_processor=True)
    assert proc.regime.regime_of("a1", 290_000) is OperatingRegime.RUNNING
    assert alerts, "a fault present through startup must still surface afterwards"


# ---------------------------------------------------------------------------
# Silence
# ---------------------------------------------------------------------------
def test_asset_that_goes_silent_is_reported_by_the_timer():
    """No reading can trigger this alert - only the time-driven check can."""
    asset = Asset("a1").seed(5)
    readings = _stream(asset, 60_000)
    proc = AnomalyProcessor()
    for r in readings:
        proc.on_reading(r)
    assert proc.on_timer(now_ms=61_000) == []  # still fresh
    late = proc.on_timer(now_ms=60_000 + 900_000)  # 15 minutes of silence
    assert len(late) == 1
    assert "stopped reporting entirely" in late[0].reason


def test_silence_from_a_stopped_asset_is_not_a_dropout():
    """Otherwise regime gating removes one false-positive class and dropout
    detection immediately reintroduces it."""
    asset = Asset("a1").seed(5)
    asset.schedule_state("off", 30_000, 600_000)
    proc = AnomalyProcessor()
    for r in _stream(asset, 60_000):
        proc.on_reading(r)
    assert proc.regime.regime_of("a1", 60_000) in (
        OperatingRegime.OFF,
        OperatingRegime.IDLE,
    )
    assert proc.on_timer(now_ms=60_000 + 900_000) == []


# ---------------------------------------------------------------------------
# Prognostics through the processor
# ---------------------------------------------------------------------------
def test_slow_degradation_yields_a_scheduled_work_order():
    """The predictive payoff: a trend that has not yet breached anything should
    still produce a date to schedule against."""
    proc = AnomalyProcessor()
    rng = random.Random(3)
    day = 86_400_000
    # Six days of window aggregates climbing toward the 4.5 mm/s envelope.
    for i in range(72):
        t = int(i * 6 * day / 72)
        value = 2.6 + 0.22 * (t / day) + rng.gauss(0, 0.04)
        proc.degradation.observe("a1", SensorType.VIBRATION, t, value)
    alerts = proc.prognostics()
    assert len(alerts) == 1
    assert "Projected limit breach" in alerts[0].reason
    assert "Schedule maintenance" in alerts[0].recommended_action


def test_no_prognostics_alert_for_a_stable_machine():
    proc = AnomalyProcessor()
    rng = random.Random(3)
    for i in range(72):
        proc.degradation.observe("a1", SensorType.VIBRATION, i * 60_000, 2.5 + rng.gauss(0, 0.05))
    assert proc.prognostics() == []


# ---------------------------------------------------------------------------
# Fleet-wide events
# ---------------------------------------------------------------------------
def test_site_wide_event_becomes_one_alert_not_one_per_machine():
    """A supply sag hits every machine at once. The on-call engineer should get
    one incident naming the site, not N pages naming N healthy machines."""
    fleet = Fleet.default(n_assets=6, seed=7)
    for asset in fleet.assets:
        asset.inject_fault("imbalance", start_ms=30_000, ramp_ms=5_000)

    readings = []
    for t in range(0, 180_000, 200):
        for asset in fleet.assets:
            for st in SensorType:
                readings.append(asset.sample(st, t))
    readings.sort(key=lambda r: r.event_time_ms)

    _anoms, alerts = run_local(readings)
    assert len({a.asset_id for a in alerts}) >= 3, "expected many assets alerting"

    correlator = FleetCorrelator(fleet_sizes={"site-a": 6})
    remaining, events = correlator.correlate(alerts)
    assert events, "simultaneous identical alerts should collapse to one event"
    site_alert = alert_from_event(events[0])
    assert site_alert.asset_id == "SITE:site-a"
    assert len(remaining) < len(alerts)


def test_one_failing_machine_is_not_reported_as_a_site_event():
    """The discrimination that makes the rule safe: a single genuine failure must
    still be dispatched to that machine."""
    fleet = Fleet.default(n_assets=6, seed=7)
    fleet.assets[0].inject_fault("bearing_wear", start_ms=30_000, ramp_ms=10_000)

    readings = []
    for t in range(0, 180_000, 200):
        for asset in fleet.assets:
            for st in SensorType:
                readings.append(asset.sample(st, t))
    readings.sort(key=lambda r: r.event_time_ms)

    _anoms, alerts = run_local(readings)
    correlator = FleetCorrelator(fleet_sizes={"site-a": 6})
    remaining, events = correlator.correlate(alerts)
    assert events == []
    assert remaining == alerts


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------
def test_all_guards_compose_without_losing_a_real_fault():
    """The integration that matters: dirty data, a planned stop, a restart, and a
    genuine fault in one stream. Everything expected must be suppressed and the
    one real problem must survive."""
    asset = Asset("a1").seed(11)
    asset.schedule_state("off", 60_000, 120_000)
    asset.inject_fault("bearing_wear", start_ms=180_000, ramp_ms=20_000)

    # Long enough to clear the post-restart warm-up exclusion and still leave the
    # matured fault plenty of running time to be caught.
    readings = _stream(asset, 900_000)
    dirty: list[SensorReading] = []
    for i, r in enumerate(readings):
        dirty.append(r)
        if i % 97 == 0:
            dirty.append(SensorReading(r.asset_id, r.sensor_type, float("nan"), r.event_time_ms))
            dirty.append(r)

    _anoms, alerts, proc = run_local(dirty, return_processor=True)
    assert proc.integrity.stats.total_rejected > 0
    assert proc.suppressed_count > 0, "shutdown noise should have been suppressed"
    assert alerts, "the genuine bearing fault must still page"
    assert any("vibration" in a.contributing_sensors for a in alerts)
    assert any("bearing_wear" in (a.dedup_key or "") for a in alerts), (
        "the correlated bearing-wear signature should surface once running again"
    )
