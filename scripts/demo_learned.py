"""End-to-end demo of the learned multivariate model - no infrastructure needed.

Shows the whole train-in-batch / score-in-stream loop in one process, and makes
the model's value concrete: it injects a ``load_decoupling`` fault that keeps every
individual sensor reading inside its normal operating range (so the z-score,
EWMA and envelope detectors all stay silent) while breaking the *correlation*
between sensors - which only the multivariate model can see.

    python -m scripts.demo_learned

Pipeline:
    1. Simulate a healthy fleet and train the model on its feature windows
       (this stands in for the nightly Spark training job).
    2. Serialize the model to JSON and reload it (this stands in for writing to
       and reading from HDFS).
    3. Stream a faulty asset through BOTH the univariate detectors and the loaded
       model, and compare what each catches.
"""

from __future__ import annotations

import argparse
import json
import os

from flink_jobs.anomaly_job import run_local
from pipeline.features import window_features
from pipeline.ml import LearnedDetector
from pipeline.schemas import SensorType
from pipeline.sensors import Asset, Fleet

WINDOW_S = 10


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Learned multivariate model demo")
    p.add_argument("--assets", type=int, default=4)
    p.add_argument("--train-minutes", type=int, default=8)
    p.add_argument("--model", default="mahalanobis", choices=["mahalanobis", "iforest"])
    args = p.parse_args(argv)

    # The feature/scoring window must match between training and streaming.
    os.environ["WINDOW_SECONDS"] = str(WINDOW_S)

    # 1) Train on a healthy fleet (stand-in for the nightly Spark job).
    print(
        f"[1/3] Training {args.model} model on {args.train_minutes} min of healthy "
        f"telemetry from {args.assets} assets..."
    )
    fleet = Fleet.default(n_assets=args.assets, seed=7)
    train_readings = list(fleet.stream(0, args.train_minutes * 60_000, step_ms=200))
    vectors = window_features(train_readings, WINDOW_S * 1000)
    detector = LearnedDetector.fit(vectors, model=args.model, contamination=0.01)
    print(
        f"      trained on {len(vectors)} feature windows; "
        f"anomaly threshold = {detector.threshold:.3f}"
    )

    # 2) Serialize + reload (stand-in for HDFS round-trip).
    blob = json.dumps(detector.to_dict())
    detector = LearnedDetector.from_dict(json.loads(blob))
    print(f"[2/3] Serialized model to JSON ({len(blob):,} bytes) and reloaded it.")

    # 3) Inject a decoupling fault and compare univariate vs multivariate.
    print(
        "[3/3] Streaming a 'load_decoupling' fault: vibration drifts to the top "
        "of its\n      normal band while temperature/pressure stay load-consistent.\n"
        "      Every reading stays inside its operating envelope.\n"
    )
    faulty = Asset("asset-000", site="site-a").seed(1234)
    faulty.inject_fault("load_decoupling", start_ms=0, ramp_ms=60_000)
    readings = [faulty.sample(st, t) for t in range(0, 180_000, 100) for st in SensorType]

    _anoms_uni, uni_alerts = run_local(readings)
    _anoms, all_alerts = run_local(readings, learned=detector)
    mv_alerts = [a for a in all_alerts if (a.dedup_key or "").endswith("multivariate")]

    print(f"   Univariate detectors (z-score / EWMA / envelope): {len(uni_alerts)} alerts")
    print(f"   Multivariate learned model:                       {len(mv_alerts)} alerts\n")

    if mv_alerts:
        a = mv_alerts[0]
        print("   === MULTIVARIATE MAINTENANCE ALERT ===")
        print(f"   [{a.severity.value.upper()}] {a.asset_id} ({', '.join(a.contributing_sensors)})")
        print(f"        {a.reason}")
        print(f"        -> {a.recommended_action}")

    verdict = (
        "The learned model caught a fault the per-sensor detectors could not."
        if mv_alerts and not uni_alerts
        else "See alert counts above."
    )
    print(f"\n   {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
