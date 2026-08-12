"""Tests for prognostics: projecting *when* a limit will be reached.

Two properties matter more than raw accuracy here. The estimator must be robust to
the spike contamination these series always carry, and it must **refuse to answer**
when the data cannot support an answer - a fabricated date is worse than no date,
because somebody will schedule against it.
"""

from __future__ import annotations

import random

from pipeline.prognostics import (
    MS_PER_DAY,
    DegradationTracker,
    PrognosticsPolicy,
    alert_from_estimate,
    estimate_rul,
    theil_sen_slope,
)
from pipeline.schemas import AnomalySeverity, SensorType

VIB_LIMIT = 4.5  # ThresholdDetector envelope for vibration


def _series(slope_per_day, start=2.5, days=5.0, n=60, noise=0.05, seed=7):
    rng = random.Random(seed)
    times = [int(i * days * MS_PER_DAY / n) for i in range(n)]
    vals = [start + slope_per_day * (t / MS_PER_DAY) + rng.gauss(0, noise) for t in times]
    return times, vals


# ---------------------------------------------------------------------------
# Slope estimation
# ---------------------------------------------------------------------------
def test_theil_sen_recovers_a_known_slope():
    times, vals = _series(0.25)
    slope, _intercept = theil_sen_slope(times, vals)
    assert abs(slope * MS_PER_DAY - 0.25) < 0.02


def test_theil_sen_is_robust_where_least_squares_is_not():
    """These series are contaminated with exactly the transient spikes the rest of
    the pipeline exists to flag, so a squared-error fit is the wrong tool.

    The spikes are one-sided on purpose: a bearing knock or a cavitation event
    *adds* vibration energy, it never subtracts it. That asymmetry is what makes
    real contamination so damaging to a least-squares fit - symmetric noise would
    partly cancel, whereas real spikes all pull the line the same way.
    """
    times, vals = _series(0.25)
    rng = random.Random(3)
    contaminated = list(vals)
    for i in rng.sample(range(len(contaminated)), len(contaminated) // 7):
        contaminated[i] += 8.0

    robust, _ = theil_sen_slope(times, contaminated)
    n = len(times)
    tm, vm = sum(times) / n, sum(contaminated) / n
    ols = sum((times[i] - tm) * (contaminated[i] - vm) for i in range(n)) / sum(
        (t - tm) ** 2 for t in times
    )
    robust_err = abs(robust * MS_PER_DAY - 0.25)
    ols_err = abs(ols * MS_PER_DAY - 0.25)
    assert robust_err < 0.05
    assert ols_err > robust_err * 3, "Theil-Sen should beat OLS decisively here"


# ---------------------------------------------------------------------------
# Prediction accuracy
# ---------------------------------------------------------------------------
def test_predicted_breach_date_matches_ground_truth():
    times, vals = _series(0.25, start=2.5, days=5.0)
    est = estimate_rul("a1", SensorType.VIBRATION, times, vals)
    assert est is not None
    # Value at the end of the series is 2.5 + 0.25*5 = 3.75; (4.5-3.75)/0.25 = 3 days.
    assert abs(est.days_to_threshold - 3.0) < 0.3
    assert est.threshold == VIB_LIMIT
    assert est.r_like > 0.8


def test_confidence_band_brackets_the_estimate():
    times, vals = _series(0.25)
    est = estimate_rul("a1", SensorType.VIBRATION, times, vals)
    assert est.earliest_ms <= est.time_to_threshold_ms <= est.latest_ms


def test_robust_quality_gate_does_not_veto_a_recovered_trend():
    """Gating a robust estimator with a squared-error goodness measure hands the
    outliers back their veto - the trend is recovered, then thrown away."""
    times, vals = _series(0.25)
    rng = random.Random(3)
    for i in rng.sample(range(len(vals)), len(vals) // 7):
        vals[i] += 8.0
    est = estimate_rul("a1", SensorType.VIBRATION, times, vals)
    assert est is not None, "a recoverable trend must still be published"
    assert abs(est.days_to_threshold - 3.0) < 0.6


# ---------------------------------------------------------------------------
# Refusals - the important half
# ---------------------------------------------------------------------------
def test_refuses_on_a_flat_noisy_signal():
    times, vals = _series(0.0)
    assert estimate_rul("a1", SensorType.VIBRATION, times, vals) is None


def test_refuses_when_trend_moves_away_from_the_limit():
    times, vals = _series(-0.2, start=3.5)
    assert estimate_rul("a1", SensorType.VIBRATION, times, vals) is None


def test_refuses_with_too_few_points():
    times, vals = _series(0.25)
    assert estimate_rul("a1", SensorType.VIBRATION, times[:5], vals[:5]) is None


def test_refuses_beyond_the_planning_horizon():
    """A breach 400 days out is not actionable; publishing it is just noise."""
    times, vals = _series(0.0005, noise=0.001)
    assert estimate_rul("a1", SensorType.VIBRATION, times, vals) is None


def test_refuses_when_limit_is_already_breached():
    """An active breach is the envelope detector's job, not a forecast."""
    times, vals = _series(0.1, start=9.0)
    assert estimate_rul("a1", SensorType.VIBRATION, times, vals) is None


def test_mismatched_input_lengths_raise():
    times, vals = _series(0.25)
    try:
        estimate_rul("a1", SensorType.VIBRATION, times, vals[:-1])
    except ValueError:
        return
    raise AssertionError("expected ValueError on mismatched lengths")


# ---------------------------------------------------------------------------
# Alert rendering
# ---------------------------------------------------------------------------
def test_severity_reflects_lead_time_not_magnitude():
    """Urgency is about how long you have, not how big the number is."""
    soon = estimate_rul("a1", SensorType.VIBRATION, *_series(1.5, start=2.5, days=1.0))
    later = estimate_rul("a1", SensorType.VIBRATION, *_series(0.12, start=2.5, days=2.0))
    assert alert_from_estimate(soon).severity is AnomalySeverity.CRITICAL
    assert alert_from_estimate(later).severity.rank <= AnomalySeverity.WARNING.rank


def test_alert_is_actionable_and_scheduled():
    times, vals = _series(0.25)
    alert = alert_from_estimate(estimate_rul("a1", SensorType.VIBRATION, times, vals))
    assert "days" in alert.reason
    assert "Schedule maintenance" in alert.recommended_action
    assert alert.dedup_key == "a1:rul:vibration"
    assert alert.contributing_sensors == ["vibration"]


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
def test_degradation_tracker_produces_estimates():
    tr = DegradationTracker()
    times, vals = _series(0.25)
    for t, v in zip(times, vals):
        tr.observe("a1", SensorType.VIBRATION, t, v)
    ests = tr.estimates()
    assert len(ests) == 1
    assert abs(ests[0].days_to_threshold - 3.0) < 0.4


def test_degradation_tracker_bounds_memory():
    tr = DegradationTracker(max_history=50)
    for i in range(500):
        tr.observe("a1", SensorType.VIBRATION, i * 1000, 2.5)
    assert len(tr._series[("a1", SensorType.VIBRATION)]) <= 50


def test_tracker_ignores_signals_without_enough_history():
    tr = DegradationTracker(policy=PrognosticsPolicy(min_points=20))
    for i in range(5):
        tr.observe("a1", SensorType.VIBRATION, i * 1000, 2.5 + i)
    assert tr.estimates() == []
