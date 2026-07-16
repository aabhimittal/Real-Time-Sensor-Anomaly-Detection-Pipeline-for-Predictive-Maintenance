"""End-to-end tests for the learned multivariate layer.

The headline test proves the model's whole reason to exist: it catches a fault the
per-sensor detectors miss, because the fault keeps every individual reading inside
its normal range and only breaks the *relationship* between sensors.
"""

from __future__ import annotations

import os

from flink_jobs.anomaly_job import run_local
from pipeline.features import window_features
from pipeline.ml import LearnedDetector
from pipeline.schemas import SensorType
from pipeline.sensors import Asset, Fleet
from spark_jobs.train_model import load_model, save_model, train

WIN_MS = 10_000


def _train_detector():
    fleet = Fleet.default(n_assets=4, seed=7)
    vecs = window_features(list(fleet.stream(0, 8 * 60_000, step_ms=200)), WIN_MS)
    return LearnedDetector.fit(vecs, contamination=0.01)


def _decoupling_readings():
    asset = Asset("asset-000").seed(1234)
    asset.inject_fault("load_decoupling", start_ms=0, ramp_ms=60_000)
    return [asset.sample(st, t) for t in range(0, 180_000, 100) for st in SensorType]


def test_learned_model_catches_what_univariate_misses(monkeypatch):
    """The decoupling fault stays inside every operating envelope and is slow
    enough for the adaptive baseline to absorb, so the univariate detectors stay
    silent - but the multivariate model fires."""
    monkeypatch.setenv("WINDOW_SECONDS", "10")  # match the training window

    det = _train_detector()
    readings = _decoupling_readings()

    # Without the learned model: (near) silence from the univariate detectors.
    _anoms_uni, alerts_uni = run_local(readings)
    multivariate_uni = [a for a in alerts_uni if (a.dedup_key or "").endswith("multivariate")]
    assert multivariate_uni == []  # no multivariate path at all here

    # With the learned model: a multivariate alert is raised.
    _anoms, alerts = run_local(readings, learned=det)
    multivariate = [a for a in alerts if (a.dedup_key or "").endswith("multivariate")]
    assert multivariate, "learned model should raise a multivariate alert"
    assert "vibration" in multivariate[0].contributing_sensors
    # And the univariate detectors contributed no envelope/z-score alert here,
    # so the model genuinely added coverage rather than duplicating it.
    assert len(alerts_uni) == 0


def test_train_reference_matches_direct_fit():
    """spark_jobs.train_model.train() must produce the same model as fitting the
    detector directly on the same windows (batch training parity)."""
    fleet = Fleet.default(n_assets=3, seed=7)
    readings = list(fleet.stream(0, 5 * 60_000, step_ms=200))
    rows = [r.to_dict() for r in readings]

    trained = train(rows, window_ms=WIN_MS, model="mahalanobis")
    direct = LearnedDetector.fit(window_features(readings, WIN_MS), model="mahalanobis")
    assert abs(trained.threshold - direct.threshold) < 1e-9


def test_model_save_load_roundtrip(tmp_path):
    det = _train_detector()
    path = os.path.join(tmp_path, "model.json")
    save_model(det, path)
    reloaded = load_model(path)
    v = window_features(_decoupling_readings(), WIN_MS)[-1]
    assert (det.evaluate(v) is None) == (reloaded.evaluate(v) is None)
