"""Windowed multivariate feature extraction.

The univariate detectors in :mod:`pipeline.detection` look at one sensor stream at
a time. They cannot see *relationships between* sensors - and some of the most
valuable predictive signals are exactly there: on a healthy machine vibration,
temperature and pressure all rise and fall together with load. A fault that makes
one sensor drift *out of step* with the others (while each individual reading
still sits inside its normal range) is invisible to a per-sensor detector but
obvious in the joint distribution.

To feed a multivariate model we first turn a stream of individual readings into a
**feature vector per asset per time-window**: the mean and standard deviation of
each sensor over the window. That fixed-width vector is what the Isolation Forest
in :mod:`pipeline.ml` is trained and scored on.

Two entry points, mirroring the batch/stream split used everywhere else:

* :func:`window_features` - batch: turn a bag of readings into feature vectors.
  Used by the Spark training job and the tests.
* :class:`FeatureWindower` - streaming: fed one reading at a time in event-time
  order, emits a feature vector whenever a window closes. Used by the Flink job.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from pipeline.schemas import SensorReading, SensorType

# Deterministic feature order: (mean, std) for each sensor type. Every producer
# and consumer of a feature vector must agree on this ordering, so it lives in
# one place.
FEATURE_NAMES: tuple[str, ...] = tuple(
    f"{st.value}_{stat}" for st in SensorType for stat in ("mean", "std")
)


def _mean_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var) if var > 0 else 0.0


@dataclass(frozen=True)
class FeatureVector:
    """A fixed-width multivariate sample for one asset over one window."""

    asset_id: str
    event_time_ms: int
    values: tuple[float, ...]
    site: str = "site-unknown"
    names: tuple[str, ...] = FEATURE_NAMES

    def as_list(self) -> list[float]:
        return list(self.values)

    def to_dict(self) -> dict:
        return {
            "asset_id": self.asset_id,
            "event_time_ms": self.event_time_ms,
            "site": self.site,
            "names": list(self.names),
            "values": list(self.values),
        }

    @classmethod
    def from_dict(cls, d: dict) -> FeatureVector:
        return cls(
            asset_id=d["asset_id"],
            event_time_ms=int(d["event_time_ms"]),
            values=tuple(float(v) for v in d["values"]),
            site=d.get("site", "site-unknown"),
            names=tuple(d.get("names", FEATURE_NAMES)),
        )


def _vector_from_bucket(bucket: dict[SensorType, list[float]]) -> tuple[float, ...] | None:
    """Build a feature vector from one window's readings, or None if incomplete.

    We require *all* sensor types to be present in the window - a multivariate
    sample with a missing dimension is meaningless, so we drop it rather than
    impute (imputing would manufacture correlations the model then "learns").
    """
    out: list[float] = []
    for st in SensorType:
        vals = bucket.get(st)
        if not vals:
            return None
        mean, std = _mean_std(vals)
        out.extend((mean, std))
    return tuple(round(v, 6) for v in out)


def window_features(readings: Iterable[SensorReading], window_ms: int) -> list[FeatureVector]:
    """Batch feature extraction: group readings into per-asset, per-window vectors.

    Windows are fixed tumbling windows aligned to ``window_ms`` on the event-time
    axis, matching the tumbling windows the Flink job uses. The emitted vector is
    stamped with the window's end time.
    """
    if window_ms <= 0:
        raise ValueError("window_ms must be positive")
    # (asset_id, window_index) -> {site, buckets per sensor}
    buckets: dict[tuple[str, int], dict] = {}
    for r in readings:
        idx = r.event_time_ms // window_ms
        key = (r.asset_id, idx)
        entry = buckets.setdefault(key, {"site": r.site, "sensors": {}})
        entry["sensors"].setdefault(r.sensor_type, []).append(r.value)

    out: list[FeatureVector] = []
    for (asset_id, idx), entry in sorted(buckets.items()):
        vec = _vector_from_bucket(entry["sensors"])
        if vec is None:
            continue
        out.append(
            FeatureVector(
                asset_id=asset_id,
                event_time_ms=(idx + 1) * window_ms,  # window end
                values=vec,
                site=entry["site"],
            )
        )
    return out


@dataclass
class FeatureWindower:
    """Streaming feature extractor: one instance per running job.

    Fed readings in (roughly) event-time order via :meth:`add`. When a reading
    advances into a new tumbling window for its asset, the previous window is
    finalized and its feature vector (if complete) is returned. Call
    :meth:`flush` at end-of-stream to emit the final in-flight windows.

    This deliberately mirrors :func:`window_features` so streaming and batch
    produce identical vectors for identical data.
    """

    window_ms: int
    # asset_id -> (window_index, {sensor: [values]}, site)
    _state: dict[str, dict] = field(default_factory=dict)

    def add(self, reading: SensorReading) -> list[FeatureVector]:
        idx = reading.event_time_ms // self.window_ms
        st = self._state.get(reading.asset_id)
        emitted: list[FeatureVector] = []
        if st is None:
            self._state[reading.asset_id] = {
                "idx": idx,
                "sensors": {reading.sensor_type: [reading.value]},
                "site": reading.site,
            }
            return emitted
        if idx > st["idx"]:
            # Window closed: finalize it before starting the new one.
            vec = _vector_from_bucket(st["sensors"])
            if vec is not None:
                emitted.append(
                    FeatureVector(
                        asset_id=reading.asset_id,
                        event_time_ms=(st["idx"] + 1) * self.window_ms,
                        values=vec,
                        site=st["site"],
                    )
                )
            st["idx"] = idx
            st["sensors"] = {reading.sensor_type: [reading.value]}
            st["site"] = reading.site
        else:
            st["sensors"].setdefault(reading.sensor_type, []).append(reading.value)
        return emitted

    def flush(self) -> list[FeatureVector]:
        """Emit feature vectors for all in-flight (not-yet-closed) windows."""
        out: list[FeatureVector] = []
        for asset_id, st in sorted(self._state.items()):
            vec = _vector_from_bucket(st["sensors"])
            if vec is not None:
                out.append(
                    FeatureVector(
                        asset_id=asset_id,
                        event_time_ms=(st["idx"] + 1) * self.window_ms,
                        values=vec,
                        site=st["site"],
                    )
                )
        self._state.clear()
        return out
