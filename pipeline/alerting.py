"""Turn raw anomalies into de-duplicated, actionable maintenance alerts.

The detection layer is deliberately trigger-happy - it flags every statistical
outlier. That is far too noisy to page a human on. This module is the policy
layer that decides *when a human should actually be told*:

1. A multi-sensor correlation (a real fault signature) is always alert-worthy.
2. A single-sensor anomaly only escalates once it *persists* - a lone spike is
   suppressed, a sustained deviation is not.
3. Repeated alerts for the same underlying fault are collapsed via a dedup key
   and a cool-down, so one failing bearing does not generate 10 000 pages.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from pipeline.detection import CorrelationResult, correlate
from pipeline.schemas import Anomaly, AnomalySeverity, MaintenanceAlert


@dataclass
class AlertPolicy:
    """Tunables for the alerting layer.

    ``persist_count`` - how many single-sensor anomalies (for the same asset +
    sensor) must occur before we escalate a lone stream on its own.
    ``cooldown_ms`` - suppression window for identical alerts (same dedup key).
    ``correlation_window_ms`` - how close in event-time multi-sensor anomalies
    must be to count as one fault.
    """

    persist_count: int = 3
    cooldown_ms: int = 300_000  # 5 minutes
    correlation_window_ms: int = 60_000


class AlertGenerator:
    """Stateful alert engine.

    Fed the anomalies from the detection layer, it emits :class:`MaintenanceAlert`
    objects only when policy says a human should care. It is intentionally
    stateful (persistence counters + cool-down memory) because the streaming job
    keeps one instance alive as Flink keyed state.
    """

    def __init__(self, policy: AlertPolicy | None = None) -> None:
        self.policy = policy or AlertPolicy()
        # (asset, sensor_type) -> consecutive single-sensor anomaly count.
        self._persist: dict[tuple, int] = {}
        # dedup_key -> last emitted event_time_ms, for cool-down suppression.
        self._last_emit: dict[str, int] = {}
        # Rolling buffer of recent anomalies for multi-sensor correlation. This
        # mirrors a Flink CEP time-window: vibration may be flagged seconds before
        # temperature, so we must correlate across recent history, not just the
        # anomalies handed to a single process() call.
        # maxlen caps memory if a stream floods anomalies faster than the time
        # trim can evict them; time-based trimming below is the primary bound.
        self._recent: deque[Anomaly] = deque(maxlen=10_000)

    # -- helpers ----------------------------------------------------------
    def _within_cooldown(self, dedup_key: str, event_time_ms: int) -> bool:
        last = self._last_emit.get(dedup_key)
        if last is None:
            return False
        return (event_time_ms - last) < self.policy.cooldown_ms

    def _remember(self, dedup_key: str, event_time_ms: int) -> None:
        self._last_emit[dedup_key] = event_time_ms

    def apply_policy(self, alert: MaintenanceAlert) -> MaintenanceAlert | None:
        """Run a pre-built alert through the shared de-dup / cool-down policy.

        Used for alerts that do not originate from per-sensor anomalies - notably
        the multivariate learned-model alerts - so *every* alert the pipeline emits
        is subject to the same suppression, no matter which detector produced it.
        """
        key = alert.dedup_key or f"{alert.asset_id}:{alert.severity.value}"
        if self._within_cooldown(key, alert.event_time_ms):
            return None
        self._remember(key, alert.event_time_ms)
        return alert

    # -- main entrypoint --------------------------------------------------
    def process(self, anomalies: Iterable[Anomaly]) -> list[MaintenanceAlert]:
        """Evaluate a batch of anomalies and return any alerts that should fire.

        The batch is typically "everything in one Flink window" or "one Spark
        partition". Correlated (multi-sensor) faults take priority; if an asset
        already has a correlated alert we do not also spam single-sensor alerts
        for the same asset in the same batch.
        """
        anomalies = list(anomalies)
        alerts: list[MaintenanceAlert] = []
        assets_with_correlated: set = set()

        # Maintain the rolling correlation window (drop anything older than the
        # window relative to the newest anomaly we have just seen).
        self._recent.extend(anomalies)
        if self._recent:
            newest = max(a.event_time_ms for a in self._recent)
            cutoff = newest - self.policy.correlation_window_ms
            while self._recent and self._recent[0].event_time_ms < cutoff:
                self._recent.popleft()

        # 1) Multi-sensor fault signatures (CEP) over the rolling window.
        for corr in correlate(self._recent, window_ms=self.policy.correlation_window_ms):
            alert = self._alert_from_correlation(corr)
            if alert is not None:
                alerts.append(alert)
                assets_with_correlated.add(corr.asset_id)

        # 2) Persistent single-sensor anomalies (only if not already covered).
        for anomaly in anomalies:
            if anomaly.asset_id in assets_with_correlated:
                continue
            alert = self._maybe_single_sensor_alert(anomaly)
            if alert is not None:
                alerts.append(alert)

        return alerts

    # -- correlated faults ------------------------------------------------
    def _alert_from_correlation(self, corr: CorrelationResult) -> MaintenanceAlert | None:
        dedup_key = f"{corr.asset_id}:{corr.signature}"
        if self._within_cooldown(dedup_key, corr.event_time_ms):
            return None
        self._remember(dedup_key, corr.event_time_ms)
        return MaintenanceAlert(
            asset_id=corr.asset_id,
            severity=corr.severity,
            reason=f"Correlated fault signature '{corr.signature}' detected across "
            f"{', '.join(s.value for s in corr.sensors)}.",
            contributing_sensors=[s.value for s in corr.sensors],
            event_time_ms=corr.event_time_ms,
            recommended_action=corr.action,
            site=corr.site,
            dedup_key=dedup_key,
        )

    # -- single-sensor persistence ----------------------------------------
    def _maybe_single_sensor_alert(self, anomaly: Anomaly) -> MaintenanceAlert | None:
        key = (anomaly.asset_id, anomaly.sensor_type)
        count = self._persist.get(key, 0) + 1
        self._persist[key] = count

        if count < self.policy.persist_count:
            return None

        # Sustained deviation: escalate, then reset the counter so we require a
        # fresh run of anomalies before re-alerting (cool-down also guards this).
        self._persist[key] = 0
        dedup_key = f"{anomaly.asset_id}:{anomaly.sensor_type.value}"
        if self._within_cooldown(dedup_key, anomaly.event_time_ms):
            return None
        self._remember(dedup_key, anomaly.event_time_ms)

        severity = _severity_from_z(anomaly.z_score)
        if anomaly.detector == "threshold":
            reason = (
                f"Sustained anomaly on {anomaly.sensor_type.value}: value "
                f"{anomaly.value:.2f} breached the operating envelope "
                f"(limit {anomaly.baseline_mean:.2f})."
            )
        else:
            reason = (
                f"Sustained anomaly on {anomaly.sensor_type.value}: value "
                f"{anomaly.value:.2f} is {anomaly.z_score:.1f}σ from baseline "
                f"(mean {anomaly.baseline_mean:.2f})."
            )
        return MaintenanceAlert(
            asset_id=anomaly.asset_id,
            severity=severity,
            reason=reason,
            contributing_sensors=[anomaly.sensor_type.value],
            event_time_ms=anomaly.event_time_ms,
            recommended_action=_action_for_sensor(anomaly),
            site=anomaly.site,
            dedup_key=dedup_key,
        )

    def decay(self, seen_keys: Iterable[tuple]) -> None:
        """Reset persistence for streams that were *not* anomalous this batch.

        The streaming job calls this with the keys it processed so that a stream
        which recovers has its counter cleared instead of slowly creeping to the
        persistence threshold over hours.
        """
        seen = set(seen_keys)
        for key in list(self._persist):
            if key not in seen:
                self._persist[key] = 0


def _severity_from_z(z: float) -> AnomalySeverity:
    az = abs(z)
    if az >= 8:
        return AnomalySeverity.CRITICAL
    if az >= 5:
        return AnomalySeverity.WARNING
    return AnomalySeverity.INFO


def _action_for_sensor(anomaly: Anomaly) -> str:
    from pipeline.schemas import SensorType

    return {
        SensorType.VIBRATION: "Inspect rotating components for imbalance or bearing wear.",
        SensorType.TEMPERATURE: "Check cooling/lubrication and thermal load.",
        SensorType.PRESSURE: "Verify seals, valves, and line pressure.",
    }[anomaly.sensor_type]
