"""Tests for the learned multivariate models and detector wrapper."""

from __future__ import annotations

import json

from pipeline.features import window_features
from pipeline.ml import IsolationForest, LearnedDetector, MahalanobisModel
from pipeline.schemas import AnomalySeverity, SensorType
from pipeline.sensors import Asset, Fleet

WIN_MS = 10_000


def _healthy_vectors(n_assets=4, minutes=8, seed=7):
    fleet = Fleet.default(n_assets=n_assets, seed=seed)
    readings = list(fleet.stream(0, minutes * 60_000, step_ms=200))
    return window_features(readings, WIN_MS)


def _fault_vectors(kind="load_decoupling", seed=1234):
    asset = Asset("asset-000").seed(seed)
    asset.inject_fault(kind, start_ms=0, ramp_ms=60_000)
    readings = [asset.sample(st, t) for t in range(0, 180_000, 100) for st in SensorType]
    return window_features(readings, WIN_MS)


# ---------------------------------------------------------------------------
# Mahalanobis model
# ---------------------------------------------------------------------------
def test_mahalanobis_scores_normal_low_anomaly_high():
    vecs = _healthy_vectors()
    model = MahalanobisModel.fit([v.as_list() for v in vecs])
    normal_scores = [model.score(v.as_list()) for v in vecs]
    fault_scores = [model.score(v.as_list()) for v in _fault_vectors()]
    # The worst fault window is far more anomalous than the worst normal one.
    assert max(fault_scores) > 5 * max(normal_scores)


def test_mahalanobis_roundtrip():
    vecs = _healthy_vectors()
    model = MahalanobisModel.fit([v.as_list() for v in vecs])
    back = MahalanobisModel.from_dict(json.loads(json.dumps(model.to_dict())))
    x = vecs[0].as_list()
    assert abs(model.score(x) - back.score(x)) < 1e-9


# ---------------------------------------------------------------------------
# Isolation Forest
# ---------------------------------------------------------------------------
def test_isolation_forest_flags_global_outlier():
    vecs = _healthy_vectors()
    X = [v.as_list() for v in vecs]
    forest = IsolationForest(n_trees=60, sample_size=128, seed=1).fit(X)
    normal = max(forest.score(x) for x in X)
    # A grossly out-of-distribution point (all features far from normal) should
    # score higher than any training point.
    outlier = [x0 * 5 for x0 in X[0]]
    assert forest.score(outlier) > normal


def test_isolation_forest_roundtrip():
    vecs = _healthy_vectors()
    X = [v.as_list() for v in vecs]
    forest = IsolationForest(n_trees=40, sample_size=128, seed=3).fit(X)
    back = IsolationForest.from_dict(json.loads(json.dumps(forest.to_dict())))
    assert abs(forest.score(X[0]) - back.score(X[0])) < 1e-12


# ---------------------------------------------------------------------------
# LearnedDetector
# ---------------------------------------------------------------------------
def test_learned_detector_low_false_positive_on_healthy():
    det = LearnedDetector.fit(_healthy_vectors(seed=7), contamination=0.01)
    holdout = _healthy_vectors(seed=99, minutes=5)
    flagged = sum(1 for v in holdout if det.evaluate(v))
    assert flagged / len(holdout) <= 0.03  # ~1% budget, allow a little slack


def test_learned_detector_catches_decoupling_fault():
    det = LearnedDetector.fit(_healthy_vectors(), contamination=0.01)
    alerts = [det.evaluate(v) for v in _fault_vectors()]
    alerts = [a for a in alerts if a is not None]
    assert alerts, "learned model should flag the decoupling fault"
    a = alerts[-1]
    assert a.dedup_key == "asset-000:multivariate"
    assert "vibration" in a.contributing_sensors
    assert a.severity in (AnomalySeverity.WARNING, AnomalySeverity.CRITICAL)


def test_learned_detector_roundtrip_preserves_decisions():
    det = LearnedDetector.fit(_healthy_vectors(), contamination=0.01)
    det2 = LearnedDetector.from_dict(json.loads(json.dumps(det.to_dict())))
    for v in _fault_vectors():
        assert (det.evaluate(v) is None) == (det2.evaluate(v) is None)


def test_learned_detector_iforest_backend_trains_and_serializes():
    det = LearnedDetector.fit(
        _healthy_vectors(), model="iforest", n_trees=40, sample_size=128, contamination=0.02
    )
    det2 = LearnedDetector.from_dict(json.loads(json.dumps(det.to_dict())))
    v = _healthy_vectors(seed=99)[0]
    assert abs(det.score(v) - det2.score(v)) < 1e-12
