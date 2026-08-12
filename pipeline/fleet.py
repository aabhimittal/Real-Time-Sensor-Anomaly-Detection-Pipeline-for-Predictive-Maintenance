"""Fleet-level correlation: telling one shared cause from many machine faults.

Per-asset detection is, by construction, blind to the fleet. When a site's supply
voltage sags, the chiller fails, ambient temperature spikes, or an upstream pump
station drops pressure, *every* machine on that site deviates at once - and a
per-asset pipeline dutifully raises one page per asset. The on-call engineer gets
forty CRITICAL alerts naming forty different machines, and the one fact that
actually matters - that this is a single site-wide event with a single cause - is
the one fact nowhere in the payload. They then waste the first twenty minutes of an
incident establishing it by hand.

The discriminator is straightforward and rests on a real statistical asymmetry:
independent mechanical failures are rare and uncorrelated, so the probability that
many of them begin within the same minute *and* present the same signature is
negligible. Simultaneity plus a shared signature is therefore overwhelming evidence
of a shared cause, not of many coincident faults.

When that pattern is detected we emit **one** site-level alert that names the
affected assets and points the investigation upstream at shared infrastructure -
and we suppress the individual pages that would otherwise bury it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pipeline.schemas import AnomalySeverity, MaintenanceAlert


@dataclass
class FleetPolicy:
    """When simultaneous alerts should be treated as one common-cause event.

    ``min_assets`` - absolute floor. Two machines misbehaving together is a
    coincidence worth nothing; several is a pattern.

    ``min_fraction`` - relative floor against the known fleet size, so the rule
    scales from a 5-asset cell to a 500-asset plant.

    ``window_ms`` - how close in event time the alerts must fall. Common-cause
    events propagate essentially instantly; genuine independent faults do not
    queue up inside a one-minute window.
    """

    min_assets: int = 3
    min_fraction: float = 0.5
    window_ms: int = 60_000
    # Require the same signature (fault type / sensor set) before collapsing, so
    # genuinely different problems are never merged into one misleading alert.
    require_same_signature: bool = True


def _signature(alert: MaintenanceAlert) -> str:
    """What makes two alerts 'the same kind of problem'.

    Uses the dedup key's suffix (the fault or detector identity) plus the sensor
    set, deliberately excluding the asset id - assets are what we are grouping
    *across*.
    """
    kind = ""
    if alert.dedup_key and ":" in alert.dedup_key:
        kind = alert.dedup_key.split(":", 1)[1]
    return f"{kind}|{'+'.join(sorted(alert.contributing_sensors))}"


@dataclass(frozen=True)
class CommonCauseEvent:
    """A single shared-cause incident inferred from many simultaneous alerts."""

    site: str
    signature: str
    asset_ids: list
    severity: AnomalySeverity
    event_time_ms: int
    fleet_size: int

    @property
    def affected_fraction(self) -> float:
        return len(self.asset_ids) / self.fleet_size if self.fleet_size else 1.0

    def to_dict(self) -> dict:
        return {
            "site": self.site,
            "signature": self.signature,
            "asset_ids": list(self.asset_ids),
            "severity": self.severity.value,
            "event_time_ms": self.event_time_ms,
            "fleet_size": self.fleet_size,
            "affected_fraction": round(self.affected_fraction, 4),
        }


@dataclass
class FleetCorrelator:
    """Collapses simultaneous same-signature alerts into site-level events.

    ``fleet_sizes`` maps site -> number of assets, used for the fractional
    threshold. Sites not listed fall back to the count of assets actually seen,
    which degrades gracefully to the absolute ``min_assets`` rule.
    """

    policy: FleetPolicy = field(default_factory=FleetPolicy)
    fleet_sizes: dict[str, int] = field(default_factory=dict)

    def _fleet_size(self, site: str, observed: int) -> int:
        return max(self.fleet_sizes.get(site, observed), observed)

    def correlate(
        self, alerts: list[MaintenanceAlert]
    ) -> tuple[list[MaintenanceAlert], list[CommonCauseEvent]]:
        """Split a batch of alerts into (alerts_to_emit, common_cause_events).

        Returns the alerts that should still be sent individually, plus any
        inferred site-wide events. Individual alerts that were rolled up into an
        event are removed from the first list - that suppression is the point.
        """
        if not alerts:
            return [], []

        # Group by (site, signature, time bucket). Bucketing by window rather than
        # doing pairwise comparison keeps this linear and matches how a streaming
        # window would present the data.
        groups: dict[tuple, list[MaintenanceAlert]] = {}
        for a in alerts:
            sig = _signature(a) if self.policy.require_same_signature else "*"
            bucket = a.event_time_ms // self.policy.window_ms
            groups.setdefault((a.site, sig, bucket), []).append(a)

        events: list[CommonCauseEvent] = []
        rolled_up: set = set()

        for (site, sig, _bucket), members in sorted(groups.items(), key=lambda kv: str(kv[0])):
            assets = sorted({m.asset_id for m in members})
            if len(assets) < self.policy.min_assets:
                continue
            size = self._fleet_size(site, len(assets))
            if len(assets) / size < self.policy.min_fraction:
                continue

            worst = max(members, key=lambda m: m.severity.rank)
            events.append(
                CommonCauseEvent(
                    site=site,
                    signature=sig,
                    asset_ids=assets,
                    severity=worst.severity,
                    event_time_ms=min(m.event_time_ms for m in members),
                    fleet_size=size,
                )
            )
            for m in members:
                rolled_up.add(id(m))

        remaining = [a for a in alerts if id(a) not in rolled_up]
        return remaining, events


def alert_from_event(event: CommonCauseEvent) -> MaintenanceAlert:
    """Render a common-cause event as the single alert a human should receive."""
    n = len(event.asset_ids)
    shown = ", ".join(event.asset_ids[:5])
    if n > 5:
        shown += f", +{n - 5} more"
    pct = event.affected_fraction * 100
    return MaintenanceAlert(
        asset_id=f"SITE:{event.site}",
        # A site-wide event is at least as urgent as its worst constituent, and
        # never merely informational - many machines are affected at once.
        severity=(
            AnomalySeverity.CRITICAL
            if event.severity is AnomalySeverity.CRITICAL or pct >= 80
            else AnomalySeverity.WARNING
        ),
        reason=(
            f"Common-cause event at {event.site}: {n} of {event.fleet_size} assets "
            f"({pct:.0f}%) raised the same '{event.signature}' signature within "
            f"{60}s. Simultaneous identical deviations across a fleet indicate one "
            f"shared cause, not {n} independent machine faults. Assets: {shown}."
        ),
        contributing_sensors=sorted({s for s in event.signature.split("|")[-1].split("+") if s}),
        event_time_ms=event.event_time_ms,
        recommended_action=(
            "Investigate shared infrastructure first: supply voltage, plant air or "
            "process pressure, cooling/ambient conditions, and the site's telemetry "
            "gateway. Do not dispatch technicians per-asset until the common cause "
            "is ruled out."
        ),
        site=event.site,
        dedup_key=f"SITE:{event.site}:common_cause:{event.signature}",
    )
