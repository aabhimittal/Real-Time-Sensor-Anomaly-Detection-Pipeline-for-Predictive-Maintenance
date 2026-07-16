"""Backfill job: re-run the *current* detection logic over historical data.

When you improve the anomaly algorithm you want to answer "what would this new
logic have caught last month?" - both to validate the change and to populate a
labelled dataset. This job reads raw history from HDFS and replays it through the
**exact same** :mod:`pipeline.detection` / :mod:`pipeline.alerting` code the live
Flink job runs, guaranteeing parity between backfilled and live results.

That code-sharing is the whole reason the detection logic is a framework-agnostic
library rather than being embedded in the Flink job.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from pipeline import config as cfg
from pipeline.schemas import MaintenanceAlert, SensorReading

log = logging.getLogger("spark.backfill")


def replay(rows: Iterable[dict]) -> list[MaintenanceAlert]:
    """Replay raw sensor rows through the live detection+alerting logic.

    Rows must be ordered by event time within an asset (as they are when read
    back from the time-partitioned HDFS layout). Reuses the Flink job's
    reference runner so backfill == live by construction.
    """
    from flink_jobs.anomaly_job import run_local

    readings = (SensorReading.from_dict(r) for r in rows)
    _anoms, alerts = run_local(readings)
    return alerts


def run_spark(
    start_dt: str, end_dt: str, conf: cfg.Config | None = None
) -> str:  # pragma: no cover
    """Backfill alerts for the [start_dt, end_dt) partition range in HDFS.

    Partitions the replay by asset (per-asset ordering is required by the
    stateful detectors), then writes the resulting alerts back to a curated
    Parquet dataset for analysis / model labelling.
    """
    from pyspark.sql import Row, SparkSession

    conf = conf or cfg.load()
    spark = SparkSession.builder.appName("anomaly-backfill").getOrCreate()

    df = spark.read.parquet(f"{conf.hdfs_namenode}{conf.hdfs_raw_path}").where(
        f"dt >= '{start_dt}' AND dt < '{end_dt}'"
    )

    def _replay_partition(rows):
        # rows: iterator of Spark Rows for a single asset, ordered by event time.
        ordered = sorted((r.asDict() for r in rows), key=lambda d: d["event_time_ms"])
        for alert in replay(ordered):
            yield Row(**alert.to_dict())

    alerts_rdd = (
        df.rdd.keyBy(lambda r: r["asset_id"])
        .groupByKey()
        .flatMap(lambda kv: _replay_partition(kv[1]))
    )
    out = f"{conf.hdfs_namenode}{conf.hdfs_curated_path}/backfill_alerts"
    if not alerts_rdd.isEmpty():
        spark.createDataFrame(alerts_rdd).write.mode("overwrite").parquet(out)
    log.info("backfill %s..%s written to %s", start_dt, end_dt, out)
    spark.stop()
    return out


def main() -> int:  # pragma: no cover
    import argparse

    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True, help="start dt, e.g. 2026-06-01")
    p.add_argument("--end", required=True, help="end dt (exclusive)")
    args = p.parse_args()
    print(run_spark(args.start, args.end))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
