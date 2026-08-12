"""Demonstration of the industrial hardening layers - no infrastructure needed.

Runs five scenarios that a naive streaming pipeline gets wrong, and shows what
each guard changes:

1. **Dirty input** - NaN/Inf, duplicate redelivery, clock skew.
2. **Planned shutdown** - the biggest source of false alerts in real deployments.
3. **Sensor dropout** - the alert that only a time-driven check can raise.
4. **Slow degradation** - turning detection into a scheduled work order.
5. **Site-wide event** - one incident instead of one page per machine.

    python -m scripts.demo_industrial
"""

from __future__ import annotations

import random

from flink_jobs.anomaly_job import AnomalyProcessor, run_local
from pipeline.fleet import FleetCorrelator, alert_from_event
from pipeline.prognostics import MS_PER_DAY
from pipeline.schemas import SensorReading, SensorType
from pipeline.sensors import Asset, Fleet

RULE = "=" * 78


def _stream(asset, duration_ms, step_ms=200):
    return [asset.sample(st, t) for t in range(0, duration_ms, step_ms) for st in SensorType]


def scenario_dirty_input() -> None:
    print(RULE)
    print("1. DIRTY INPUT  - NaN/Inf, duplicate redelivery, clock skew")
    print(RULE)
    asset = Asset("asset-000").seed(11)
    asset.inject_fault("bearing_wear", start_ms=60_000, ramp_ms=20_000)
    clean = _stream(asset, 240_000)

    dirty: list[SensorReading] = []
    year_ms = 365 * 86_400_000
    for i, r in enumerate(clean):
        dirty.append(r)
        if i % 50 == 0:
            dirty.append(SensorReading(r.asset_id, r.sensor_type, float("nan"), r.event_time_ms))
            dirty.append(r)  # at-least-once redelivery
        if i == 500:
            dirty.append(SensorReading(r.asset_id, r.sensor_type, 2.5, r.event_time_ms + year_ms))

    _a, alerts, proc = run_local(dirty, return_processor=True)
    s = proc.integrity.stats
    print(f"   fed {s.total_seen:,} records, rejected {s.total_rejected:,} ({s.reject_rate:.1%})")
    for reason, count in sorted(s.rejected.items()):
        print(f"      - {reason:<14} {count:,}")
    print(f"   genuine fault still detected: {'YES' if alerts else 'NO'} ({len(alerts)} alerts)")
    print("   Without the guard a single NaN permanently poisons the rolling")
    print("   baseline and that sensor never alerts again.\n")


def scenario_planned_shutdown() -> None:
    print(RULE)
    print("2. PLANNED SHUTDOWN  - a machine that is simply switched off")
    print(RULE)
    asset = Asset("asset-000").seed(5)
    asset.schedule_state("off", 120_000, 300_000)
    readings = _stream(asset, 420_000)

    _a, ungated = run_local(readings, gate_by_regime=False)
    _b, gated, proc = run_local(readings, return_processor=True)
    print(f"   without regime awareness : {len(ungated)} alerts")
    for al in ungated[:3]:
        print(f"        [{al.severity.value.upper():8}] {al.reason[:62]}")
    print(f"   with regime awareness    : {len(gated)} alerts")
    print(
        "   transitions detected     : "
        + ", ".join(
            f"{t.previous.value}->{t.current.value}@{t.event_time_ms / 1000:.0f}s"
            for t in proc.transitions
        )
    )
    util = proc.regime.utilisation(proc.transitions, 420_000)
    print(f"   utilisation              : {util}")
    print("   The same run also yields the uptime figures an OEE report needs.\n")


def scenario_dropout() -> None:
    print(RULE)
    print("3. SENSOR DROPOUT  - the asset goes silent")
    print(RULE)
    asset = Asset("asset-000").seed(5)
    proc = AnomalyProcessor()
    for r in _stream(asset, 60_000):
        proc.on_reading(r)

    # A short gap is normal - telemetry is bursty and networks hiccup.
    print(f"   10s after last reading  : {len(proc.on_timer(60_000 + 10_000))} alerts")
    late = proc.on_timer(60_000 + 1_800_000)
    print(f"   30 minutes after        : {len(late)} alerts")
    for al in late:
        print(f"        [{al.severity.value.upper()}] {al.reason}")
        print(f"        -> {al.recommended_action[:70]}")
    print("   No reading can trigger this - a dead sensor sends nothing, so only")
    print("   a time-driven check can notice.\n")


def scenario_prognostics() -> None:
    print(RULE)
    print("4. SLOW DEGRADATION  - predicting *when*, not just detecting *that*")
    print(RULE)
    proc = AnomalyProcessor()
    rng = random.Random(3)
    for i in range(72):
        t = int(i * 6 * MS_PER_DAY / 72)
        # Climbing toward the 4.5 mm/s envelope, with the spikes these series
        # always carry.
        value = 2.6 + 0.22 * (t / MS_PER_DAY) + rng.gauss(0, 0.04)
        if i % 11 == 0:
            value += 3.0
        proc.degradation.observe("asset-000", SensorType.VIBRATION, t, value)

    for est in proc.degradation.estimates():
        print(f"   trend      : {est.slope_per_day:+.3f} mm/s per day (quality {est.r_like:.2f})")
        print(f"   current    : {est.current_value:.2f} mm/s   limit: {est.threshold} mm/s")
        print(
            f"   projection : breach in {est.days_to_threshold:.1f} days "
            f"(range {est.earliest_ms / MS_PER_DAY:.1f}-{est.latest_ms / MS_PER_DAY:.1f})"
        )
    for al in proc.prognostics():
        print(f"        [{al.severity.value.upper()}] {al.recommended_action}")
    print("   Nothing has breached anything yet - this is a planning window, which")
    print("   is what makes the maintenance *predictive* rather than reactive.\n")


def scenario_site_event() -> None:
    print(RULE)
    print("5. SITE-WIDE EVENT  - one cause, not N machine failures")
    print(RULE)
    fleet = Fleet.default(n_assets=6, seed=7)
    for asset in fleet.assets:
        asset.inject_fault("imbalance", start_ms=30_000, ramp_ms=5_000)

    readings = []
    for t in range(0, 180_000, 200):
        for asset in fleet.assets:
            for st in SensorType:
                readings.append(asset.sample(st, t))
    readings.sort(key=lambda r: r.event_time_ms)

    _a, alerts = run_local(readings)
    correlator = FleetCorrelator(fleet_sizes={"site-a": 6})
    remaining, events = correlator.correlate(alerts)

    print(
        f"   per-asset alerts raised : {len(alerts)} "
        f"across {len({a.asset_id for a in alerts})} machines"
    )
    print(f"   after correlation       : {len(remaining)} per-asset + {len(events)} site-level")
    for ev in events:
        al = alert_from_event(ev)
        print(f"        [{al.severity.value.upper()}] {al.reason[:100]}")
        print(f"        -> {al.recommended_action[:100]}")
    print()


def main() -> int:
    print("\nIndustrial hardening demo - every scenario below breaks a naive pipeline.\n")
    scenario_dirty_input()
    scenario_planned_shutdown()
    scenario_dropout()
    scenario_prognostics()
    scenario_site_event()
    print(RULE)
    print("All five failure modes are covered by tests in tests/test_industrial_edge_cases.py")
    print(RULE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
