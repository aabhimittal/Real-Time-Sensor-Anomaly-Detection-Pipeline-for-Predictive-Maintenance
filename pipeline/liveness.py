"""Liveness tracking: detecting the alerts that *absence* of data should raise.

Every other detector in this pipeline is driven by a reading arriving. That makes
them structurally incapable of noticing the most operationally urgent event of
all: a sensor or an entire asset going **silent**. A dead transducer, a severed
cable, a crashed edge gateway, or a machine that tripped its breaker all produce
exactly the same observable - nothing - and a purely reading-driven pipeline
responds to nothing with nothing, forever. Meanwhile the last thing it saw was
healthy, so the dashboard stays reassuringly green while an asset is completely
unmonitored.

Absence of data is data. This module keeps a heartbeat per ``(asset, sensor)`` and
is driven by *time* rather than by readings: :meth:`LivenessTracker.check` is
called on a timer (a Flink processing-time timer in the streaming job, or a scan
in a batch job) and emits alerts for anything that has gone quiet.

Two subtleties that separate a useful implementation from an annoying one:

* **Expected silence is not a fault.** An asset that is legitimately shut down
  reports at a lower rate or not at all. The tracker takes the asset's operating
  regime into account so a planned outage does not page anybody.
* **Staleness is graded.** A sensor that missed two samples is not the same as one
  that has been dark for an hour, and they should not carry the same severity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pipeline.schemas import AnomalySeverity, MaintenanceAlert, SensorReading, SensorType

# Nominal reporting interval per sensor type (ms), derived from the emission
# cadence in the producer. Staleness is judged in multiples of these so a 100 Hz
# vibration sensor and a 10 Hz temperature sensor are held to fair standards.
EXPECTED_INTERVAL_MS: dict[SensorType, int] = {
    SensorType.VIBRATION: 10,
    SensorType.TEMPERATURE: 100,
    SensorType.PRESSURE: 50,
}


@dataclass
class LivenessPolicy:
    """Tunables for dropout detection.

    ``warning_multiple`` / ``critical_multiple`` are multiples of the sensor's
    expected reporting interval. Generous defaults: telemetry is bursty and
    networks hiccup, so we want to catch a *dead* sensor, not a slow one.

    ``min_silence_ms`` is an absolute floor so a high-rate sensor missing a
    handful of 10 ms samples cannot trip a page - without it, 100x of a 10 ms
    interval is a single second, which is noise.
    """

    warning_multiple: int = 100
    critical_multiple: int = 1000
    min_silence_ms: int = 30_000  # never alert on < 30s of silence
    critical_floor_ms: int = 300_000  # ...or escalate to critical under 5 min
    # Assets in these regimes are expected to be quiet; do not page for silence.
    ignore_when_not_running: bool = True


@dataclass(frozen=True)
class StaleSensor:
    """A ``(asset, sensor)`` stream that has stopped reporting."""

    asset_id: str
    sensor_type: SensorType
    last_seen_ms: int
    silent_for_ms: int
    severity: AnomalySeverity
    site: str = "site-unknown"

    def to_dict(self) -> dict:
        return {
            "asset_id": self.asset_id,
            "sensor_type": self.sensor_type.value,
            "last_seen_ms": self.last_seen_ms,
            "silent_for_ms": self.silent_for_ms,
            "severity": self.severity.value,
            "site": self.site,
        }


@dataclass
class LivenessTracker:
    """Heartbeat tracker. Reading-driven on :meth:`observe`, time-driven on
    :meth:`check`."""

    policy: LivenessPolicy = field(default_factory=LivenessPolicy)
    # (asset_id, sensor_type) -> last event time seen
    _last_seen: dict[tuple, int] = field(default_factory=dict)
    _site: dict[str, str] = field(default_factory=dict)
    # Silence already reported, so we page once per outage rather than per check.
    _reported: set = field(default_factory=set)

    # -- reading-driven ---------------------------------------------------
    def observe(self, reading: SensorReading) -> None:
        """Record a heartbeat. Cheap: one dict write per reading."""
        key = (reading.asset_id, reading.sensor_type)
        prev = self._last_seen.get(key)
        # Guard against out-of-order data winding the heartbeat backwards.
        if prev is None or reading.event_time_ms > prev:
            self._last_seen[key] = reading.event_time_ms
        self._site[reading.asset_id] = reading.site
        # A stream that has come back to life may go stale again later.
        self._reported.discard(key)

    # -- time-driven ------------------------------------------------------
    def _threshold_ms(self, sensor_type: SensorType, multiple: int, floor_ms: int) -> int:
        expected = EXPECTED_INTERVAL_MS.get(sensor_type, 1000)
        return max(expected * multiple, floor_ms)

    def check(
        self,
        now_ms: int,
        regime_of=None,
    ) -> list[StaleSensor]:
        """Find streams that have gone silent as of ``now_ms``.

        ``regime_of`` is an optional callable ``(asset_id) -> OperatingRegime``
        (typically :meth:`RegimeTracker.regime_of`). When supplied, assets that are
        not running are exempt: their silence is expected, not a fault.
        """
        stale: list[StaleSensor] = []
        for (asset_id, sensor_type), last in sorted(
            self._last_seen.items(), key=lambda kv: (kv[0][0], kv[0][1].value)
        ):
            key = (asset_id, sensor_type)
            if key in self._reported:
                continue

            silent = now_ms - last
            if silent < self.policy.min_silence_ms:
                continue

            warn_at = self._threshold_ms(
                sensor_type, self.policy.warning_multiple, self.policy.min_silence_ms
            )
            if silent < warn_at:
                continue

            # Planned downtime is not a dropout.
            if self.policy.ignore_when_not_running and regime_of is not None:
                from pipeline.regime import OperatingRegime

                if regime_of(asset_id) not in (
                    OperatingRegime.RUNNING,
                    OperatingRegime.STARTUP,
                ):
                    continue

            crit_at = self._threshold_ms(
                sensor_type, self.policy.critical_multiple, self.policy.critical_floor_ms
            )
            severity = AnomalySeverity.CRITICAL if silent >= crit_at else AnomalySeverity.WARNING
            stale.append(
                StaleSensor(
                    asset_id=asset_id,
                    sensor_type=sensor_type,
                    last_seen_ms=last,
                    silent_for_ms=silent,
                    severity=severity,
                    site=self._site.get(asset_id, "site-unknown"),
                )
            )
            self._reported.add(key)
        return stale

    def alerts(self, now_ms: int, regime_of=None) -> list[MaintenanceAlert]:
        """Dropouts rendered as maintenance alerts.

        Whole-asset silence is collapsed into a single alert: if every sensor on an
        asset went dark at once the cause is upstream of the sensors (gateway,
        power, network) and three identical pages help nobody.
        """
        stale = self.check(now_ms, regime_of=regime_of)
        if not stale:
            return []

        by_asset: dict[str, list[StaleSensor]] = {}
        for s in stale:
            by_asset.setdefault(s.asset_id, []).append(s)

        out: list[MaintenanceAlert] = []
        for asset_id, items in sorted(by_asset.items()):
            all_sensors = len(items) == len(SensorType)
            worst = max(items, key=lambda s: s.severity.rank)
            longest = max(items, key=lambda s: s.silent_for_ms)
            sensors = sorted(s.sensor_type.value for s in items)

            if all_sensors:
                reason = (
                    f"Asset has stopped reporting entirely: no telemetry from any "
                    f"sensor for {longest.silent_for_ms / 1000:.0f}s."
                )
                action = (
                    "Check edge gateway, network link and power to the asset - "
                    "total telemetry loss usually indicates an upstream failure, "
                    "not three simultaneous sensor faults."
                )
                dedup = f"{asset_id}:dropout:all"
            else:
                reason = (
                    f"Sensor dropout: {', '.join(sensors)} stopped reporting "
                    f"{longest.silent_for_ms / 1000:.0f}s ago while the asset is running."
                )
                action = "Inspect sensor wiring and transducer power; verify the channel."
                dedup = f"{asset_id}:dropout:{'+'.join(sensors)}"

            out.append(
                MaintenanceAlert(
                    asset_id=asset_id,
                    severity=worst.severity,
                    reason=reason,
                    contributing_sensors=sensors,
                    event_time_ms=now_ms,
                    recommended_action=action,
                    site=items[0].site,
                    dedup_key=dedup,
                )
            )
        return out
