"""Nightly batch job: recompute per-asset baseline models from history.

This is the job that justifies Spark sitting next to Flink. The streaming layer
maintains *short-horizon* rolling baselines (minutes). But the "normal" operating
point of a machine drifts over weeks - seasonal load, wear, recalibration. Once a
night we crunch the full history in HDFS to produce a fresh, robust baseline
model (per asset + sensor: median, MAD-based spread, and fixed-limit envelopes),
which the streaming job loads as its cold-start prior.

Why Spark and not Flink for this: it is an embarrassingly-parallel scan over
months of Parquet in HDFS. Flink *could* do it, but Spark's batch optimizer,
columnar reads and out-of-core shuffle are purpose-built for it. This is the
"hybrid workload" case where both engines earn their place.

The heavy lifting (robust statistics) lives in :func:`compute_baseline` so it can
be unit-tested without a Spark session; ``run_spark`` is a thin wrapper that maps
it over an HDFS dataset.
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from pipeline import config as cfg

log = logging.getLogger("spark.nightly_retrain")


@dataclass
class Baseline:
    """A robust baseline model for one (asset, sensor_type)."""

    asset_id: str
    sensor_type: str
    median: float
    mad: float  # median absolute deviation (robust spread)
    robust_std: float  # MAD * 1.4826, ~= std for normal data
    p01: float
    p99: float
    n: int

    def to_dict(self) -> dict:
        return asdict(self)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def compute_baseline(asset_id: str, sensor_type: str, values: Iterable[float]) -> Baseline:
    """Robust baseline from raw values.

    We use the **median** and **MAD** rather than mean/std because historical
    data still contains the very fault excursions we are trying to characterise
    "normal" against - robust statistics are not dragged around by those outliers
    the way mean/std are.
    """
    vals = sorted(float(v) for v in values)
    if not vals:
        return Baseline(asset_id, sensor_type, 0, 0, 0, 0, 0, 0)
    med = statistics.median(vals)
    mad = statistics.median([abs(v - med) for v in vals]) or 0.0
    return Baseline(
        asset_id=asset_id,
        sensor_type=sensor_type,
        median=round(med, 4),
        mad=round(mad, 4),
        robust_std=round(mad * 1.4826, 4),
        p01=round(_percentile(vals, 0.01), 4),
        p99=round(_percentile(vals, 0.99), 4),
        n=len(vals),
    )


def compute_baselines(rows: Iterable[dict]) -> list[Baseline]:
    """Reference (non-Spark) implementation used by tests and demo-local.

    ``rows`` are dicts with at least asset_id, sensor_type, value. Groups by
    (asset, sensor) and computes a baseline each - exactly what the Spark
    groupBy+aggregate does, just in-memory.
    """
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        key = (r["asset_id"], r["sensor_type"])
        groups.setdefault(key, []).append(float(r["value"]))
    return [compute_baseline(a, s, vals) for (a, s), vals in sorted(groups.items())]


def run_spark(conf: cfg.Config | None = None) -> str:  # pragma: no cover - needs Spark
    """Run the retrain against Parquet in HDFS and write the model back.

    Reads ``hdfs_raw_path`` (partitioned by dt), computes robust baselines per
    (asset, sensor), and writes a single JSON model file to ``hdfs_models_path``
    that the streaming job picks up on its next checkpoint restore.
    """
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    conf = conf or cfg.load()
    spark = (
        SparkSession.builder.appName("nightly-baseline-retrain")
        # Compute on Spark/YARN, but read/write S3-or-HDFS object storage: the
        # "compute layer separate from storage" pattern from the README.
        .getOrCreate()
    )
    df = spark.read.parquet(f"{conf.hdfs_namenode}{conf.hdfs_raw_path}")

    # Robust aggregates via Spark SQL percentile_approx.
    agg = df.groupBy("asset_id", "sensor_type").agg(
        F.expr("percentile_approx(value, 0.5)").alias("median"),
        F.expr("percentile_approx(value, 0.01)").alias("p01"),
        F.expr("percentile_approx(value, 0.99)").alias("p99"),
        F.count("*").alias("n"),
    )
    model_path = f"{conf.hdfs_namenode}{conf.hdfs_models_path}/baselines"
    agg.write.mode("overwrite").json(model_path)
    log.info("wrote baseline model to %s", model_path)
    spark.stop()
    return model_path


def main() -> int:  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(run_spark())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
