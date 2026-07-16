"""Tests for windowed multivariate feature extraction."""

from __future__ import annotations

from pipeline.features import FEATURE_NAMES, FeatureVector, FeatureWindower, window_features
from pipeline.schemas import SensorReading, SensorType


def _r(asset, st, value, t):
    return SensorReading(asset_id=asset, sensor_type=st, value=value, event_time_ms=t)


def test_feature_names_are_stable_and_complete():
    # (mean, std) for each of the three sensor types => 6 features, fixed order.
    assert FEATURE_NAMES == (
        "vibration_mean",
        "vibration_std",
        "temperature_mean",
        "temperature_std",
        "pressure_mean",
        "pressure_std",
    )


def test_window_features_requires_all_sensors():
    # A window missing pressure produces no vector (no imputation).
    readings = [
        _r("a1", SensorType.VIBRATION, 2.5, 100),
        _r("a1", SensorType.TEMPERATURE, 65.0, 200),
    ]
    assert window_features(readings, window_ms=1000) == []


def test_window_features_computes_mean_and_std():
    readings = []
    # one full window for a1: vibration [2,4]->mean 3, temp [60,70]->65, press [300,300]
    for st, vals in [
        (SensorType.VIBRATION, [2.0, 4.0]),
        (SensorType.TEMPERATURE, [60.0, 70.0]),
        (SensorType.PRESSURE, [300.0, 300.0]),
    ]:
        for i, v in enumerate(vals):
            readings.append(_r("a1", st, v, i))
    vecs = window_features(readings, window_ms=1000)
    assert len(vecs) == 1
    fv = vecs[0]
    d = dict(zip(fv.names, fv.values))
    assert d["vibration_mean"] == 3.0
    assert d["temperature_mean"] == 65.0
    assert d["pressure_std"] == 0.0
    assert fv.event_time_ms == 1000  # window end


def test_window_features_separates_windows_and_assets():
    readings = []
    for asset in ("a1", "a2"):
        for win in (0, 1):
            for st in SensorType:
                t = win * 1000 + 10
                readings.append(_r(asset, st, 1.0, t))
                readings.append(_r(asset, st, 2.0, t + 1))
    vecs = window_features(readings, window_ms=1000)
    keys = {(v.asset_id, v.event_time_ms) for v in vecs}
    assert keys == {("a1", 1000), ("a1", 2000), ("a2", 1000), ("a2", 2000)}


def test_streaming_windower_matches_batch():
    """FeatureWindower fed in order must produce the same vectors as the batch
    extractor - streaming/batch parity for features."""
    readings = []
    for win in range(3):
        for st in SensorType:
            for i in range(3):
                readings.append(_r("a1", st, float(win * 10 + i), win * 1000 + i))
    readings.sort(key=lambda r: r.event_time_ms)

    batch = window_features(readings, window_ms=1000)
    w = FeatureWindower(window_ms=1000)
    streamed = []
    for r in readings:
        streamed.extend(w.add(r))
    streamed.extend(w.flush())

    assert [v.to_dict() for v in streamed] == [v.to_dict() for v in batch]


def test_feature_vector_roundtrip():
    fv = FeatureVector(
        asset_id="a1", event_time_ms=1000, values=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), site="site-b"
    )
    assert FeatureVector.from_dict(fv.to_dict()) == fv
