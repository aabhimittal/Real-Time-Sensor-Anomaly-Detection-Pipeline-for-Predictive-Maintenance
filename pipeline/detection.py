"""Anomaly-detection algorithms shared by the streaming and batch layers.

Design goal: the *same* detector code decides what is anomalous whether it runs
inside a Flink sliding window (live) or a Spark backfill (historical). If the two
disagreed, re-processing last month's data would surface "new" anomalies that the
live system never paged on, and operators would lose trust in the pipeline.

Three detectors are provided, from cheap to expensive:

* :class:`ZScoreDetector`  - rolling mean/std, the workhorse. O(1) per point via a
  fixed-size ring buffer; this is what the Flink window computes.
* :class:`EwmaDetector`     - exponentially-weighted control chart; reacts faster to
  drift and needs no window buffer, so it is cheap for high-rate vibration data.
* :class:`ThresholdDetector`- fixed operating-envelope limits (think ISO 10816
  vibration zones). Adaptive detectors *absorb* a slow fault ramp into their
  baseline, so a sustained elevated level looks "normal" again - the fixed limit
  is what catches a machine that has settled into a degraded regime. Running both
  is standard practice in real condition-monitoring systems.
* :func:`correlate`         - a tiny CEP-style rule engine that only fires when
  *multiple* sensors on the same asset misbehave together (e.g. vibration AND
  temperature), which is the signature of a real mechanical fault rather than a
  one-off electrical spike.

None of this imports Flink or Spark - that is the point.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from pipeline.schemas import Anomaly, AnomalySeverity, SensorReading, SensorType


# ---------------------------------------------------------------------------
# Baseline statistics
# ---------------------------------------------------------------------------
@dataclass
class RollingStats:
    """Numerically-stable rolling mean/variance over a fixed-size window.

    Uses a bounded ``deque`` and recomputes variance with a two-pass-free running
    sum of squares. For the window sizes we use (hundreds of points) this is more
    than accurate enough and stays O(1) amortised per update, which matters when
    a single vibration sensor emits 1000 points/second.

    Two robustness properties matter for a job that runs for months:

    * **Non-finite values are refused.** A single ``NaN``/``Inf`` folded into the
      running sums is unrecoverable - evicting it from the deque does not undo the
      contamination, so the baseline would stay poisoned for the life of the job
      and that sensor would never alert again. :mod:`pipeline.integrity` rejects
      these upstream; this is defence in depth, because a permanently-blinded
      detector is a silent failure and silent failures are the dangerous kind.
    * **Periodic exact resync.** Incremental add/subtract accumulates
      floating-point drift over billions of updates. Every ``window`` updates we
      recompute the sums exactly from the retained values, which is O(window)
      amortised to O(1) per update and pins the error back to zero.
    """

    window: int
    _values: deque[float] = None  # type: ignore[assignment]
    _sum: float = 0.0
    _sumsq: float = 0.0
    _since_resync: int = 0

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ValueError("window must be >= 2 for a meaningful std-dev")
        self._values = deque(maxlen=self.window)

    def update(self, x: float) -> bool:
        """Fold a value into the window. Returns False if it was refused."""
        if not math.isfinite(x):
            return False
        if len(self._values) == self.window:
            evicted = self._values[0]  # about to be dropped by the maxlen deque
            self._sum -= evicted
            self._sumsq -= evicted * evicted
        self._values.append(x)
        self._sum += x
        self._sumsq += x * x

        self._since_resync += 1
        if self._since_resync >= self.window:
            self._resync()
        return True

    def _resync(self) -> None:
        """Recompute the running sums exactly, clearing accumulated drift."""
        self._sum = sum(self._values)
        self._sumsq = sum(v * v for v in self._values)
        self._since_resync = 0

    @property
    def count(self) -> int:
        return len(self._values)

    @property
    def mean(self) -> float:
        return self._sum / self.count if self.count else 0.0

    @property
    def std(self) -> float:
        n = self.count
        if n < 2:
            return 0.0
        var = (self._sumsq - (self._sum * self._sum) / n) / (n - 1)
        # Clamp tiny negatives that arise from floating-point cancellation.
        return math.sqrt(var) if var > 0 else 0.0

    @property
    def ready(self) -> bool:
        """A baseline is only trustworthy once the window is reasonably full."""
        return self.count >= max(2, self.window // 2)


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------
class ZScoreDetector:
    """Rolling z-score detector - the primary streaming detector.

    A reading is anomalous when it sits more than ``threshold`` standard
    deviations from the rolling mean. The rolling baseline is maintained *per
    (asset, sensor_type)* so a hot-running motor does not raise the bar for a
    cool one on the same line.

    ``warmup`` protects against the cold-start problem: before we have seen
    enough points the std-dev is meaningless and would fire on noise.
    """

    name = "zscore"

    def __init__(self, window: int = 120, threshold: float = 4.0) -> None:
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self.window = window
        self.threshold = threshold
        self._baselines: dict[tuple, RollingStats] = {}

    def _key(self, reading: SensorReading) -> tuple:
        return (reading.asset_id, reading.sensor_type)

    def baseline_for(self, reading: SensorReading) -> RollingStats:
        return self._baselines.setdefault(self._key(reading), RollingStats(window=self.window))

    def observe(self, reading: SensorReading) -> Anomaly | None:
        """Feed one reading. Returns an :class:`Anomaly` if it is flagged.

        The baseline is updated *before* scoring so a slow drift is gradually
        absorbed, while a sudden spike still stands out against recent history.
        """
        stats = self.baseline_for(reading)
        # Score against the *existing* baseline first, then fold the point in.
        was_ready = stats.ready
        mean, std = stats.mean, stats.std
        stats.update(reading.value)

        if not was_ready or std == 0.0:
            return None

        z = (reading.value - mean) / std
        if abs(z) >= self.threshold:
            return Anomaly(
                asset_id=reading.asset_id,
                sensor_type=reading.sensor_type,
                value=reading.value,
                baseline_mean=mean,
                baseline_std=std,
                z_score=z,
                event_time_ms=reading.event_time_ms,
                detector=self.name,
                site=reading.site,
            )
        return None


class EwmaDetector:
    """Exponentially-weighted moving-average control chart.

    Cheaper than a windowed detector (no buffer) and reacts faster to a genuine
    regime change, at the cost of being slightly more sensitive. We run it
    alongside the z-score detector on the high-rate vibration stream.

    ``alpha`` is the smoothing factor (0<alpha<=1); higher = more reactive.
    """

    name = "ewma"

    def __init__(self, alpha: float = 0.05, threshold: float = 4.0, warmup: int = 50) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.threshold = threshold
        self.warmup = warmup
        self._mean: dict[tuple, float] = {}
        self._var: dict[tuple, float] = {}
        self._n: dict[tuple, int] = {}

    def _key(self, reading: SensorReading) -> tuple:
        return (reading.asset_id, reading.sensor_type)

    def observe(self, reading: SensorReading) -> Anomaly | None:
        # A non-finite value would contaminate the EWMA state irreversibly (unlike
        # a windowed baseline there is nothing to evict), permanently blinding this
        # sensor. Refuse it here as well as in pipeline.integrity.
        if not math.isfinite(reading.value):
            return None

        key = self._key(reading)
        n = self._n.get(key, 0)
        if n == 0:
            self._mean[key] = reading.value
            self._var[key] = 0.0
            self._n[key] = 1
            return None

        mean = self._mean[key]
        var = self._var[key]
        diff = reading.value - mean
        # EWMA of mean and of variance (West's incremental control-chart form).
        new_mean = mean + self.alpha * diff
        new_var = (1 - self.alpha) * (var + self.alpha * diff * diff)
        self._mean[key] = new_mean
        self._var[key] = new_var
        self._n[key] = n + 1

        std = math.sqrt(new_var)
        if n < self.warmup or std == 0.0:
            return None

        z = (reading.value - mean) / std
        if abs(z) >= self.threshold:
            return Anomaly(
                asset_id=reading.asset_id,
                sensor_type=reading.sensor_type,
                value=reading.value,
                baseline_mean=mean,
                baseline_std=std,
                z_score=z,
                event_time_ms=reading.event_time_ms,
                detector=self.name,
                site=reading.site,
            )
        return None


class ThresholdDetector:
    """Fixed operating-envelope detector.

    Flags a reading whenever it leaves the safe operating band for its sensor
    type, independent of any learned baseline. Defaults are loosely modelled on
    ISO 10816 vibration severity zones and typical motor limits; override via the
    ``envelopes`` argument for a specific asset class.

    This is the detector that catches a *sustained* fault: once a machine has
    ramped into a degraded steady state the adaptive baseline stops flagging it,
    but the absolute level still breaches the envelope.
    """

    name = "threshold"

    # (low, high) inclusive-exclusive operating band per sensor type.
    DEFAULT_ENVELOPES = {
        SensorType.VIBRATION: (0.0, 4.5),  # mm/s, >4.5 = ISO "unsatisfactory"
        SensorType.TEMPERATURE: (0.0, 85.0),  # degC
        SensorType.PRESSURE: (250.0, 350.0),  # kPa band
    }

    def __init__(self, envelopes: dict[SensorType, tuple] | None = None) -> None:
        self.envelopes = dict(self.DEFAULT_ENVELOPES)
        if envelopes:
            self.envelopes.update(envelopes)

    def observe(self, reading: SensorReading) -> Anomaly | None:
        band = self.envelopes.get(reading.sensor_type)
        if band is None:
            return None
        low, high = band
        if low <= reading.value <= high:
            return None
        # Distance outside the band, expressed relative to the band width so the
        # downstream severity mapping still sees a comparable "z-like" magnitude.
        width = max(high - low, 1e-9)
        limit = high if reading.value > high else low
        exceedance = (reading.value - limit) / width
        return Anomaly(
            asset_id=reading.asset_id,
            sensor_type=reading.sensor_type,
            value=reading.value,
            baseline_mean=limit,
            baseline_std=width,
            z_score=exceedance * 10.0,  # scale so a full band-width breach reads ~10σ
            event_time_ms=reading.event_time_ms,
            detector=self.name,
            site=reading.site,
        )


# ---------------------------------------------------------------------------
# Complex-event / multi-sensor correlation
# ---------------------------------------------------------------------------
# Fault signatures: a rule fires only when *all* listed sensor types are
# simultaneously anomalous on the same asset within the correlation window.
# This mirrors what Flink CEP does, expressed as plain data so it can be unit
# tested and reused by the batch layer.
FAULT_SIGNATURES = [
    {
        "name": "bearing_wear",
        "sensors": {SensorType.VIBRATION, SensorType.TEMPERATURE},
        "severity": AnomalySeverity.CRITICAL,
        "action": "Schedule bearing inspection within 24h; check lubrication.",
    },
    {
        "name": "seal_leak",
        "sensors": {SensorType.PRESSURE, SensorType.TEMPERATURE},
        "severity": AnomalySeverity.WARNING,
        "action": "Inspect seals and gaskets for leakage at next shift.",
    },
    {
        "name": "imbalance",
        "sensors": {SensorType.VIBRATION, SensorType.PRESSURE},
        "severity": AnomalySeverity.WARNING,
        "action": "Check rotor balance and mounting bolts.",
    },
]


@dataclass
class CorrelationResult:
    asset_id: str
    signature: str
    severity: AnomalySeverity
    sensors: list[SensorType]
    action: str
    event_time_ms: int
    site: str


def correlate(
    anomalies: Iterable[Anomaly],
    window_ms: int = 60_000,
) -> list[CorrelationResult]:
    """CEP-style correlation over a batch of anomalies.

    Groups anomalies by asset, then checks each fault signature: if every sensor
    the signature requires produced an anomaly within ``window_ms`` of the
    others, we emit a :class:`CorrelationResult`. A single misbehaving sensor
    never matches a multi-sensor signature, which is exactly how we suppress the
    noise from isolated spikes.
    """
    by_asset: dict[str, list[Anomaly]] = {}
    for a in anomalies:
        by_asset.setdefault(a.asset_id, []).append(a)

    results: list[CorrelationResult] = []
    for asset_id, items in by_asset.items():
        items.sort(key=lambda a: a.event_time_ms)
        present = {a.sensor_type for a in items}
        for sig in FAULT_SIGNATURES:
            if not sig["sensors"].issubset(present):
                continue
            # Confirm the required sensors overlap within the correlation window.
            relevant = [a for a in items if a.sensor_type in sig["sensors"]]
            span = relevant[-1].event_time_ms - relevant[0].event_time_ms
            if span > window_ms:
                continue
            results.append(
                CorrelationResult(
                    asset_id=asset_id,
                    signature=sig["name"],
                    severity=sig["severity"],
                    sensors=sorted(sig["sensors"], key=lambda s: s.value),
                    action=sig["action"],
                    event_time_ms=relevant[-1].event_time_ms,
                    site=relevant[-1].site,
                )
            )
    return results
