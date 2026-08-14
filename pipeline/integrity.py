"""Data-integrity guard: the pipeline's immune system.

Real industrial telemetry is dirty in ways that quietly destroy a naive streaming
pipeline. This module sits in front of the detectors and rejects or accounts for
every reading that would corrupt downstream state. Each guard here exists because
the un-guarded pipeline failed a specific, reproducible way:

* **Non-finite values** (``NaN`` / ``Inf`` from a disconnected ADC or a divide-by-zero
  in firmware). A single NaN permanently poisons a rolling baseline: the running
  sums absorb it, and evicting the value from the window does *not* undo the
  damage, so that sensor's detector is blinded forever. One bad packet, one
  permanently deaf detector.
* **Duplicate deliveries.** Kafka is at-least-once; a consumer restart or a
  producer retry replays records. Replayed readings get folded into baselines a
  second time, biasing the statistics toward whatever was redelivered.
* **Clock skew.** A sensor whose RTC is wrong (dead battery, bad NTP sync) stamps
  readings months into the future. In an event-time system this is catastrophic:
  the watermark jumps forward, every subsequent *correct* reading looks
  arbitrarily late, and windows stop closing sanely.
* **Late data.** Bounded lateness is expected and handled by watermarks, but a
  reading that arrives after its window has closed must be explicitly counted and
  dropped - never silently merged into whatever window happens to be open, which
  attributes one interval's data to another.

The guard is deliberately *observable*: every rejection increments a counter in
:class:`IntegrityStats`. Silent data loss is worse than no data loss, because you
cannot debug what you cannot see.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum

from pipeline.schemas import SensorReading


class RejectReason(str, Enum):
    """Why a reading was refused. Mirrored into metrics and logs."""

    NON_FINITE = "non_finite"  # NaN or +/-Inf
    DUPLICATE = "duplicate"  # already seen (asset, sensor, event_time)
    FUTURE_SKEW = "future_skew"  # timestamped implausibly far ahead
    STALE_SKEW = "stale_skew"  # timestamped implausibly far behind
    TOO_LATE = "too_late"  # arrived after its window closed
    OUT_OF_RANGE = "out_of_range"  # physically impossible for the sensor


@dataclass
class IntegrityStats:
    """Counters for everything the guard rejected. Exposed as job metrics."""

    accepted: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    # Largest observed lateness (ms) among readings we still accepted - useful for
    # tuning WATERMARK_SECONDS against reality instead of guesswork.
    max_accepted_lateness_ms: int = 0

    def _bump(self, reason: RejectReason) -> None:
        self.rejected[reason.value] = self.rejected.get(reason.value, 0) + 1

    @property
    def total_rejected(self) -> int:
        return sum(self.rejected.values())

    @property
    def total_seen(self) -> int:
        return self.accepted + self.total_rejected

    @property
    def reject_rate(self) -> float:
        return self.total_rejected / self.total_seen if self.total_seen else 0.0

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "rejected": dict(self.rejected),
            "total_rejected": self.total_rejected,
            "reject_rate": round(self.reject_rate, 6),
            "max_accepted_lateness_ms": self.max_accepted_lateness_ms,
        }


@dataclass
class IntegrityPolicy:
    """Tunables for the guard.

    ``max_future_skew_ms`` - how far ahead of the current watermark a reading may
    be stamped before we treat its clock as broken. Generous by default (5 min):
    we want to reject a wrong *clock*, not a briefly-ahead sensor.

    ``max_stale_skew_ms`` - how far behind we accept at all (default 7 days).
    Anything older is almost certainly a replayed backlog from a device that sat
    offline with a dead clock.

    ``allowed_lateness_ms`` - the bounded-lateness budget, matching the Flink
    watermark. Readings later than this are counted and dropped rather than being
    attributed to the wrong window.

    ``dedup_capacity`` - bounded memory for duplicate detection. Exact dedup over
    an unbounded stream is impossible; we keep the most recent N keys, which
    catches the redelivery bursts that actually occur in practice.
    """

    max_future_skew_ms: int = 300_000  # 5 minutes
    max_stale_skew_ms: int = 7 * 86_400_000  # 7 days
    allowed_lateness_ms: int = 60_000  # 1 minute
    dedup_capacity: int = 100_000
    enforce_physical_range: bool = True


# Physically-possible ranges. A value outside these is a broken *sensor*, not a
# broken machine, so it must never reach the detectors (it would blow up the
# baseline). Deliberately much wider than the operating envelopes in
# ``detection.ThresholdDetector`` - those describe healthy operation, these
# describe physical possibility.
PHYSICAL_LIMITS: dict[str, tuple[float, float]] = {
    "vibration": (0.0, 1000.0),  # mm/s
    "temperature": (-273.15, 2000.0),  # degC, absolute zero is a hard floor
    "pressure": (0.0, 100_000.0),  # kPa
}


@dataclass
class IntegrityGuard:
    """Stateful validator. Feed it every reading before anything else sees it.

    Usage::

        guard = IntegrityGuard()
        ok, reason = guard.check(reading)
        if ok:
            detector.observe(reading)

    The guard tracks a monotonic high-water mark of event time so it can judge
    lateness and future-skew the way the streaming engine's watermark does,
    without needing the engine.
    """

    policy: IntegrityPolicy = field(default_factory=IntegrityPolicy)
    stats: IntegrityStats = field(default_factory=IntegrityStats)
    # Highest event time seen so far - our stand-in for the watermark.
    _high_water_ms: int = 0
    # Bounded LRU of recently-seen record identities, for duplicate suppression.
    _seen: OrderedDict = field(default_factory=OrderedDict)

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _identity(reading: SensorReading) -> tuple:
        """What makes a reading 'the same reading' on redelivery.

        Value is included deliberately: two genuinely distinct measurements can
        share a millisecond timestamp on a high-rate sensor, and we would rather
        keep a real reading than drop it as a false duplicate.
        """
        return (
            reading.asset_id,
            reading.sensor_type.value,
            reading.event_time_ms,
            reading.value,
        )

    def _remember(self, identity: tuple) -> None:
        self._seen[identity] = None
        self._seen.move_to_end(identity)
        while len(self._seen) > self.policy.dedup_capacity:
            self._seen.popitem(last=False)

    # -- main entrypoint --------------------------------------------------
    def check(self, reading: SensorReading) -> tuple[bool, RejectReason | None]:
        """Validate one reading. Returns ``(accepted, reason_if_rejected)``.

        Order matters: cheap structural checks first, stateful ones last, so a
        malformed reading never mutates guard state.
        """
        value = reading.value

        # 1) Non-finite. Must come first: NaN compares false with everything, so
        #    every downstream comparison would silently pass it through.
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            self.stats._bump(RejectReason.NON_FINITE)
            return False, RejectReason.NON_FINITE

        # 2) Physically impossible value => broken sensor, not a broken machine.
        if self.policy.enforce_physical_range:
            limits = PHYSICAL_LIMITS.get(reading.sensor_type.value)
            if limits is not None and not (limits[0] <= value <= limits[1]):
                self.stats._bump(RejectReason.OUT_OF_RANGE)
                return False, RejectReason.OUT_OF_RANGE

        # 3) Clock skew, judged against the high-water mark. A reading far in the
        #    future would drag the watermark with it and starve every real window.
        t = reading.event_time_ms
        if self._high_water_ms and t > self._high_water_ms + self.policy.max_future_skew_ms:
            self.stats._bump(RejectReason.FUTURE_SKEW)
            return False, RejectReason.FUTURE_SKEW
        if self._high_water_ms and t < self._high_water_ms - self.policy.max_stale_skew_ms:
            self.stats._bump(RejectReason.STALE_SKEW)
            return False, RejectReason.STALE_SKEW

        # 4) Lateness beyond the allowed budget: count it and drop it. Merging it
        #    into the open window would attribute one interval's data to another.
        lateness = self._high_water_ms - t
        if lateness > self.policy.allowed_lateness_ms:
            self.stats._bump(RejectReason.TOO_LATE)
            return False, RejectReason.TOO_LATE

        # 5) Duplicate delivery (Kafka is at-least-once).
        identity = self._identity(reading)
        if identity in self._seen:
            self.stats._bump(RejectReason.DUPLICATE)
            return False, RejectReason.DUPLICATE

        # Accepted: commit state.
        self._remember(identity)
        self._high_water_ms = max(self._high_water_ms, t)
        if lateness > 0:
            self.stats.max_accepted_lateness_ms = max(self.stats.max_accepted_lateness_ms, lateness)
        self.stats.accepted += 1
        return True, None

    def filter(self, readings) -> list[SensorReading]:
        """Convenience: return only the readings that pass the guard."""
        return [r for r in readings if self.check(r)[0]]
