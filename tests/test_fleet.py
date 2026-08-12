"""Tests for fleet-level common-cause correlation.

The behaviour under test: forty simultaneous identical alerts naming forty
machines should become one alert naming the site, because that is what actually
happened.
"""

from __future__ import annotations

from pipeline.fleet import (
    FleetCorrelator,
    FleetPolicy,
    alert_from_event,
)
from pipeline.schemas import AnomalySeverity, MaintenanceAlert


def A(
    asset,
    t=1000,
    site="site-a",
    sensors=("vibration", "temperature"),
    severity=AnomalySeverity.WARNING,
    kind="bearing_wear",
):
    return MaintenanceAlert(
        asset_id=asset,
        severity=severity,
        reason="test",
        contributing_sensors=list(sensors),
        event_time_ms=t,
        recommended_action="test",
        site=site,
        dedup_key=f"{asset}:{kind}",
    )


def test_single_asset_alert_passes_through_untouched():
    c = FleetCorrelator()
    alerts = [A("a1")]
    remaining, events = c.correlate(alerts)
    assert remaining == alerts
    assert events == []


def test_two_assets_is_a_coincidence_not_a_pattern():
    c = FleetCorrelator(fleet_sizes={"site-a": 10})
    remaining, events = c.correlate([A("a1"), A("a2")])
    assert len(remaining) == 2
    assert events == []


def test_simultaneous_identical_alerts_collapse_to_one_event():
    """Independent mechanical failures do not begin within the same minute with
    the same signature; that pattern means one shared cause."""
    c = FleetCorrelator(fleet_sizes={"site-a": 6})
    alerts = [A(f"a{i}", t=1000 + i * 100) for i in range(6)]
    remaining, events = c.correlate(alerts)
    assert remaining == [], "individual pages must be suppressed"
    assert len(events) == 1
    assert len(events[0].asset_ids) == 6
    assert events[0].affected_fraction == 1.0


def test_different_signatures_are_not_merged():
    """Merging genuinely different problems would produce one misleading alert."""
    c = FleetCorrelator(fleet_sizes={"site-a": 6})
    alerts = [A(f"a{i}", kind="bearing_wear") for i in range(3)] + [
        A(f"b{i}", kind="seal_leak", sensors=("pressure", "temperature")) for i in range(3)
    ]
    _remaining, events = c.correlate(alerts)
    sigs = {e.signature for e in events}
    assert len(sigs) == 2


def test_alerts_far_apart_in_time_are_not_correlated():
    c = FleetCorrelator(fleet_sizes={"site-a": 6}, policy=FleetPolicy(window_ms=60_000))
    alerts = [A(f"a{i}", t=i * 600_000) for i in range(6)]
    remaining, events = c.correlate(alerts)
    assert events == []
    assert len(remaining) == 6


def test_different_sites_are_not_correlated():
    c = FleetCorrelator(fleet_sizes={"site-a": 3, "site-b": 3})
    alerts = [A(f"a{i}", site="site-a") for i in range(2)] + [
        A(f"b{i}", site="site-b") for i in range(2)
    ]
    _remaining, events = c.correlate(alerts)
    assert events == []


def test_fraction_threshold_scales_to_large_fleets():
    """Three alerts out of 500 assets is not a site-wide event."""
    c = FleetCorrelator(fleet_sizes={"site-a": 500}, policy=FleetPolicy(min_fraction=0.5))
    remaining, events = c.correlate([A(f"a{i}") for i in range(4)])
    assert events == []
    assert len(remaining) == 4


def test_majority_of_a_large_fleet_does_correlate():
    c = FleetCorrelator(fleet_sizes={"site-a": 10}, policy=FleetPolicy(min_fraction=0.5))
    _remaining, events = c.correlate([A(f"a{i}") for i in range(8)])
    assert len(events) == 1
    assert events[0].affected_fraction == 0.8


def test_duplicate_alerts_from_one_asset_do_not_fake_a_fleet_event():
    """Counting alerts rather than distinct assets would let a single chatty
    machine masquerade as a site-wide incident."""
    c = FleetCorrelator(fleet_sizes={"site-a": 10})
    remaining, events = c.correlate([A("a1", t=1000 + i) for i in range(10)])
    assert events == []
    assert len(remaining) == 10


def test_event_alert_points_investigation_upstream():
    c = FleetCorrelator(fleet_sizes={"site-a": 5})
    _r, events = c.correlate([A(f"a{i}") for i in range(5)])
    alert = alert_from_event(events[0])
    assert alert.asset_id == "SITE:site-a"
    assert "Common-cause" in alert.reason
    assert "shared cause" in alert.reason
    assert "supply voltage" in alert.recommended_action
    assert "common_cause" in alert.dedup_key


def test_widespread_event_escalates_to_critical():
    c = FleetCorrelator(fleet_sizes={"site-a": 5})
    _r, events = c.correlate([A(f"a{i}", severity=AnomalySeverity.WARNING) for i in range(5)])
    assert alert_from_event(events[0]).severity is AnomalySeverity.CRITICAL


def test_empty_input():
    assert FleetCorrelator().correlate([]) == ([], [])


def test_event_serializes():
    c = FleetCorrelator(fleet_sizes={"site-a": 4})
    _r, events = c.correlate([A(f"a{i}") for i in range(4)])
    d = events[0].to_dict()
    assert d["site"] == "site-a"
    assert d["fleet_size"] == 4
    assert d["affected_fraction"] == 1.0
