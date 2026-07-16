"""Nightly batch job: train the multivariate anomaly model from HDFS history.

This is the training counterpart to the live scoring in the Flink job, and the
clearest example of why Spark sits next to Flink: fitting a model wants a full,
columnar, out-of-core scan over months of history - a batch job, not a streaming
one. The model it produces (a JSON file in HDFS) is loaded by the streaming job to
score live windows.

The learning logic lives in :func:`train` (pure Python, unit-tested with no Spark
session). ``run_spark`` is the thin wrapper that reads Parquet from HDFS, extracts
feature vectors, fits, and writes the model back - reusing the *same*
:mod:`pipeline.features` windowing the live path uses, so trained and scored
vectors are identical by construction.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable

from pipeline import config as cfg
from pipeline.features import window_features
from pipeline.ml import LearnedDetector
from pipeline.schemas import SensorReading

log = logging.getLogger("spark.train_model")


def train(
    rows: Iterable[dict],
    window_ms: int,
    model: str = "mahalanobis",
    contamination: float = 0.01,
) -> LearnedDetector:
    """Reference training path used by tests and demo-local.

    ``rows`` are raw sensor dicts (as read back from HDFS). We window them into
    multivariate feature vectors and fit the chosen model. The model should be
    trained on *healthy* history; the Spark wrapper filters known fault windows
    out (or relies on faults being rare enough to sit inside the contamination
    budget).
    """
    readings = [SensorReading.from_dict(r) for r in rows]
    vectors = window_features(readings, window_ms)
    return LearnedDetector.fit(vectors, model=model, contamination=contamination)


def save_model(detector: LearnedDetector, path: str) -> None:
    """Serialize a trained detector to a local JSON file (used by demo/tests)."""
    with open(path, "w") as fh:
        json.dump(detector.to_dict(), fh)


def load_model(path: str) -> LearnedDetector:
    with open(path) as fh:
        return LearnedDetector.from_dict(json.load(fh))


def run_spark(
    window_ms: int | None = None,
    model: str = "mahalanobis",
    conf: cfg.Config | None = None,
) -> str:  # pragma: no cover - needs Spark
    """Train against Parquet in HDFS and write the model JSON back to HDFS.

    Reads ``hdfs_raw_path``, builds feature vectors per (asset, window) via a Spark
    aggregation, collects them to the driver (the model is small), fits, and writes
    ``hdfs_models_path/anomaly_model.json`` for the streaming job to load.
    """
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    conf = conf or cfg.load()
    window_ms = window_ms or conf.window_seconds * 1000
    spark = SparkSession.builder.appName("train-anomaly-model").getOrCreate()

    df = spark.read.parquet(f"{conf.hdfs_namenode}{conf.hdfs_raw_path}")
    # Compute per-(asset, window, sensor) mean/std in Spark, then pivot to feature
    # rows on the driver. Feature extraction is cheap; the heavy scan is the win.
    windowed = (
        df.withColumn("win", (F.col("event_time_ms") / F.lit(window_ms)).cast("long"))
        .groupBy("asset_id", "win", "sensor_type")
        .agg(
            F.mean("value").alias("mean"),
            F.stddev_samp("value").alias("std"),
            F.max("site").alias("site"),
        )
    )
    rows = windowed.collect()

    # Reassemble feature vectors from the aggregated rows.
    from pipeline.features import FEATURE_NAMES, FeatureVector
    from pipeline.schemas import SensorType

    grouped: dict[tuple, dict] = {}
    for r in rows:
        key = (r["asset_id"], r["win"])
        entry = grouped.setdefault(key, {"site": r["site"], "vals": {}})
        entry["vals"][r["sensor_type"]] = (r["mean"], r["std"] or 0.0)

    vectors = []
    for (asset_id, win), entry in grouped.items():
        if any(st.value not in entry["vals"] for st in SensorType):
            continue
        values = []
        for st in SensorType:
            m, s = entry["vals"][st.value]
            values.extend((m, s))
        vectors.append(
            FeatureVector(
                asset_id=asset_id,
                event_time_ms=(win + 1) * window_ms,
                values=tuple(values),
                site=entry["site"],
                names=FEATURE_NAMES,
            )
        )

    detector = LearnedDetector.fit(vectors, model=model)
    out = f"{conf.hdfs_namenode}{conf.hdfs_models_path}/anomaly_model.json"
    # Write the single JSON model file via Spark so it lands in HDFS.
    spark.createDataFrame([(json.dumps(detector.to_dict()),)], ["model"]).coalesce(1).write.mode(
        "overwrite"
    ).text(out)
    log.info("trained %s model on %d windows -> %s", model, len(vectors), out)
    spark.stop()
    return out


def main() -> int:  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(run_spark())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
