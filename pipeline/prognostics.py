"""Prognostics: estimating *when* a machine will need attention, not just *that*.

Everything else in this repository is diagnostics - it answers "is something wrong
right now?". That is necessary but it is not what makes maintenance *predictive*.
A maintenance planner cannot act on "vibration is elevated"; they can act on
"vibration will breach its limit in about four days, so put this on Thursday's
schedule while the line is already down". Turning an alert into a date is what
converts condition monitoring from an alarm system into a planning input, and it
is the difference between unplanned downtime and a scheduled work order.

The estimator here fits a degradation trend to a per-asset signal and extrapolates
it to the operating envelope, producing a **time to threshold** with an explicit
confidence band.

Design choices that matter:

* **Theil-Sen slope, not least squares.** Degradation series are contaminated with
  exactly the transient spikes the rest of the pipeline is built to notice. A
  single outlier drags an OLS fit hard, which would swing the predicted date by
  days. Theil-Sen (the median of pairwise slopes) has a ~29% breakdown point, so a
  handful of spikes cannot move the estimate much.
* **Refuse to answer when the data does not support one.** A flat or noisy signal
  yields a meaningless intercept with the threshold. We return ``None`` rather
  than a confident-looking number: a fabricated date is worse than no date,
  because somebody will schedule against it.
* **Report a band, not a point.** The slope's uncertainty is propagated into
  optimistic/pessimistic bounds so the output is honest about precision.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from pipeline.detection import ThresholdDetector
from pipeline.schemas import AnomalySeverity, MaintenanceAlert, SensorType

MS_PER_DAY = 86_400_000.0


# ---------------------------------------------------------------------------
# Robust trend estimation
# ---------------------------------------------------------------------------
def theil_sen_slope(times_ms: Sequence[float], values: Sequence[float]) -> tuple[float, float]:
    """Robust slope and intercept: the median of all pairwise slopes.

    Returns ``(slope_per_ms, intercept)``. O(n^2) in the number of points, which is
    fine because we operate on *aggregated* windows (hours of history is a few
    hundred points), never on raw high-rate samples.
    """
    n = len(times_ms)
    if n < 2:
        return 0.0, values[0] if values else 0.0

    slopes: list[float] = []
    # Cap the pair count so a long history cannot blow up quadratically; sampling
    # pairs on a stride keeps the estimator robust while bounding the work.
    stride = max(1, n * n // 20000)
    k = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            k += 1
            if k % stride:
                continue
            dt = times_ms[j] - times_ms[i]
            if dt > 0:
                slopes.append((values[j] - values[i]) / dt)
    if not slopes:
        return 0.0, values[-1]

    slopes.sort()
    slope = _median_sorted(slopes)
    # Robust intercept: median of (y - slope*t), consistent with the slope estimator.
    residuals = sorted(values[i] - slope * times_ms[i] for i in range(n))
    return slope, _median_sorted(residuals)


def _median_sorted(xs: list[float]) -> float:
    m = len(xs)
    if m == 0:
        return 0.0
    mid = m // 2
    return xs[mid] if m % 2 else 0.5 * (xs[mid - 1] + xs[mid])


def _slope_confidence(
    times_ms: Sequence[float], values: Sequence[float], slope: float, intercept: float
) -> tuple[float, float]:
    """A crude but honest slope band from the residual scatter.

    We use the median absolute residual (again robust) converted to a standard-
    error-like quantity over the observed time span. This is not a rigorous
    Theil-Sen confidence interval - it is a defensible width that widens when the
    data is noisy or the history is short, which is the behaviour that matters.
    """
    n = len(times_ms)
    if n < 3:
        return slope, slope
    residuals = [abs(values[i] - (intercept + slope * times_ms[i])) for i in range(n)]
    mad = _median_sorted(sorted(residuals))
    span = max(times_ms) - min(times_ms)
    if span <= 0:
        return slope, slope
    # Robust sigma, then a standard-error-ish scaling by span and sample size.
    sigma = mad * 1.4826
    se = (sigma / span) * (12.0 / max(1, n)) ** 0.5 * 3.0
    return slope - se, slope + se


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RulEstimate:
    """A projected time-to-threshold for one (asset, sensor) degradation signal."""

    asset_id: str
    sensor_type: SensorType
    slope_per_day: float
    current_value: float
    threshold: float
    time_to_threshold_ms: float
    # Optimistic / pessimistic bounds from the slope band (ms). May be infinite.
    earliest_ms: float
    latest_ms: float
    r_like: float  # goodness-of-trend in [0, 1]
    event_time_ms: int
    site: str = "site-unknown"

    @property
    def days_to_threshold(self) -> float:
        return self.time_to_threshold_ms / MS_PER_DAY

    def to_dict(self) -> dict:
        return {
            "asset_id": self.asset_id,
            "sensor_type": self.sensor_type.value,
            "slope_per_day": round(self.slope_per_day, 6),
            "current_value": round(self.current_value, 4),
            "threshold": self.threshold,
            "days_to_threshold": round(self.days_to_threshold, 3),
            "earliest_days": round(self.earliest_ms / MS_PER_DAY, 3),
            "latest_days": round(self.latest_ms / MS_PER_DAY, 3),
            "trend_quality": round(self.r_like, 4),
            "event_time_ms": self.event_time_ms,
            "site": self.site,
        }


@dataclass
class PrognosticsPolicy:
    """When we are willing to publish a prediction at all."""

    min_points: int = 12  # too few points cannot establish a trend
    min_trend_quality: float = 0.30  # below this the "trend" is noise
    # Only warn when the projected breach is inside the planning horizon; a
    # prediction 400 days out is not actionable and would just be noise.
    horizon_ms: float = 30 * MS_PER_DAY
    # Ignore trends so slow they are indistinguishable from drift.
    min_abs_slope_per_day: float = 1e-6


def _trend_quality(
    times_ms: Sequence[float], values: Sequence[float], slope: float, intercept: float
) -> float:
    """How much of the signal's variation the trend explains, in [0, 1].

    This is a **robust** analogue of R^2, built from median absolute deviations
    rather than sums of squares. That consistency is essential and easy to get
    wrong: gating a robust estimator (Theil-Sen) with a squared-error quality
    measure hands the outliers back their veto - a handful of spikes inflate the
    residual sum, the ratio collapses, and the estimator refuses to publish a
    trend it had in fact recovered correctly. Since the whole reason we chose
    Theil-Sen is that these series *are* spike-contaminated, the goodness measure
    has to tolerate the same contamination.
    """
    n = len(values)
    med = _median_sorted(sorted(values))
    spread = _median_sorted(sorted(abs(v - med) for v in values))
    if spread <= 1e-12:
        return 0.0  # perfectly flat: nothing to explain, nothing to extrapolate
    resid = _median_sorted(
        sorted(abs(values[i] - (intercept + slope * times_ms[i])) for i in range(n))
    )
    return max(0.0, min(1.0, 1.0 - resid / spread))


def estimate_rul(
    asset_id: str,
    sensor_type: SensorType,
    times_ms: Sequence[float],
    values: Sequence[float],
    threshold: float | None = None,
    policy: PrognosticsPolicy | None = None,
    site: str = "site-unknown",
) -> RulEstimate | None:
    """Project a degradation signal to its operating limit.

    ``times_ms``/``values`` are an aggregated history (one point per window), not
    raw samples. ``threshold`` defaults to the sensor's operating envelope, so the
    prediction answers "when will this breach the limit the envelope detector
    watches?".

    Returns ``None`` - deliberately - whenever the data cannot support a
    prediction: too few points, no real trend, a trend moving *away* from the
    limit, or a breach outside the planning horizon.
    """
    pol = policy or PrognosticsPolicy()
    if len(times_ms) != len(values):
        raise ValueError("times_ms and values must be the same length")
    if len(values) < pol.min_points:
        return None

    if threshold is None:
        band = ThresholdDetector.DEFAULT_ENVELOPES.get(sensor_type)
        if band is None:
            return None
        threshold = band[1]

    # Work in a local time origin: absolute epoch milliseconds squared overflow
    # the useful precision of the residual arithmetic.
    t0 = times_ms[0]
    rel = [t - t0 for t in times_ms]

    slope, intercept = theil_sen_slope(rel, values)
    quality = _trend_quality(rel, values, slope, intercept)
    if quality < pol.min_trend_quality:
        return None

    slope_per_day = slope * MS_PER_DAY
    if abs(slope_per_day) < pol.min_abs_slope_per_day:
        return None

    current = intercept + slope * rel[-1]
    remaining = threshold - current

    # Trend must be heading toward the limit. A machine improving (or a limit
    # already breached, which is the envelope detector's job, not ours) is not a
    # prognostics case.
    if remaining <= 0 or slope <= 0:
        return None

    ttt = remaining / slope
    if ttt > pol.horizon_ms:
        return None

    lo_slope, hi_slope = _slope_confidence(rel, values, slope, intercept)
    # A faster slope means an earlier breach, hence the crossed assignment.
    earliest = remaining / hi_slope if hi_slope > 0 else float("inf")
    latest = remaining / lo_slope if lo_slope > 0 else float("inf")

    return RulEstimate(
        asset_id=asset_id,
        sensor_type=sensor_type,
        slope_per_day=slope_per_day,
        current_value=current,
        threshold=threshold,
        time_to_threshold_ms=ttt,
        earliest_ms=min(earliest, latest),
        latest_ms=max(earliest, latest),
        r_like=quality,
        event_time_ms=int(times_ms[-1]),
        site=site,
    )


def _severity_from_horizon(days: float) -> AnomalySeverity:
    """Urgency is about lead time, not magnitude: a breach tomorrow is critical
    even if the value is currently fine; one a month out is informational."""
    if days <= 3:
        return AnomalySeverity.CRITICAL
    if days <= 14:
        return AnomalySeverity.WARNING
    return AnomalySeverity.INFO


def alert_from_estimate(est: RulEstimate) -> MaintenanceAlert:
    """Render a projection as a schedulable maintenance alert."""
    days = est.days_to_threshold
    band = ""
    if math.isfinite(est.latest_ms):
        band = f" (range {est.earliest_ms / MS_PER_DAY:.1f}-{est.latest_ms / MS_PER_DAY:.1f} days)"
    return MaintenanceAlert(
        asset_id=est.asset_id,
        severity=_severity_from_horizon(days),
        reason=(
            f"Projected limit breach: {est.sensor_type.value} is trending "
            f"{est.slope_per_day:+.3f} {est.sensor_type.unit}/day and reaches its "
            f"{est.threshold:g} {est.sensor_type.unit} limit in ~{days:.1f} days"
            f"{band}; trend quality {est.r_like:.2f}."
        ),
        contributing_sensors=[est.sensor_type.value],
        event_time_ms=est.event_time_ms,
        recommended_action=(
            f"Schedule maintenance within {max(1, int(days))} day(s), before the "
            f"limit is reached - this is a planning window, not an active fault."
        ),
        site=est.site,
        dedup_key=f"{est.asset_id}:rul:{est.sensor_type.value}",
    )


@dataclass
class DegradationTracker:
    """Accumulates per-(asset, sensor) window aggregates and projects trends.

    Kept separate from the detectors because prognostics operates on a completely
    different timescale: detection reasons about seconds, this reasons about days.
    Feed it one aggregate per window via :meth:`observe`, then call
    :meth:`estimates` periodically (nightly, in the Spark job, or on a long Flink
    timer).
    """

    policy: PrognosticsPolicy = None  # type: ignore[assignment]
    max_history: int = 2000
    _series: dict[tuple, list[tuple[int, float]]] = None  # type: ignore[assignment]
    _site: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.policy = self.policy or PrognosticsPolicy()
        self._series = {}
        self._site = {}

    def observe(
        self,
        asset_id: str,
        sensor_type: SensorType,
        event_time_ms: int,
        value: float,
        site: str = "site-unknown",
    ) -> None:
        key = (asset_id, sensor_type)
        series = self._series.setdefault(key, [])
        series.append((event_time_ms, value))
        if len(series) > self.max_history:
            del series[: len(series) - self.max_history]
        self._site[asset_id] = site

    def estimates(self) -> list[RulEstimate]:
        """Current projections for every tracked signal that supports one."""
        out: list[RulEstimate] = []
        for (asset_id, sensor_type), series in sorted(
            self._series.items(), key=lambda kv: (kv[0][0], kv[0][1].value)
        ):
            if len(series) < self.policy.min_points:
                continue
            series.sort(key=lambda p: p[0])
            times = [p[0] for p in series]
            values = [p[1] for p in series]
            est = estimate_rul(
                asset_id,
                sensor_type,
                times,
                values,
                policy=self.policy,
                site=self._site.get(asset_id, "site-unknown"),
            )
            if est is not None:
                out.append(est)
        return out
