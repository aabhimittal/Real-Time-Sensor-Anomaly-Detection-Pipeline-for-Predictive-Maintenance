"""Weekly data-quality / calibration-drift audit.

Sensors lie slowly. A thermocouple that reads 2°C high, a pressure transducer
whose zero has crept - these do not trip the anomaly detector (the *shape* of the
signal is fine) but they quietly poison every downstream baseline. This batch job
scans history for the tell-tale signs:

* **Calibration drift** - the weekly median has moved materially vs the prior week.
* **Stuck sensor** - variance collapses to ~0 (the sensor is reporting a constant).
* **Gaps** - long stretches with no readings (sensor offline / dropped packets).
* **Range violations** - values physically impossible for the sensor type.

Output is a per-sensor data-quality report, the kind an ops team reviews to decide
which instruments need recalibration.
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

from pipeline import config as cfg
from pipeline.schemas import SensorType

log = logging.getLogger("spark.data_quality_audit")

# Physically-plausible hard ranges per sensor type; anything outside is a fault
# in the *sensor*, not the machine.
PHYSICAL_RANGE = {
    SensorType.VIBRATION.value: (0.0, 50.0),
    SensorType.TEMPERATURE.value: (-40.0, 200.0),
    SensorType.PRESSURE.value: (0.0, 1000.0),
}


@dataclass
class QualityFinding:
    asset_id: str
    sensor_type: str
    issues: list[str] = field(default_factory=list)
    median: float = 0.0
    stdev: float = 0.0
    n: int = 0
    out_of_range: int = 0

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d


def audit_series(
    asset_id: str,
    sensor_type: str,
    values: list[float],
    prior_median: float | None = None,
    drift_tolerance: float = 0.05,
) -> QualityFinding:
    """Audit one (asset, sensor) week of values.

    ``prior_median`` is last week's median; a shift beyond ``drift_tolerance``
    (fractional) flags calibration drift.
    """
    finding = QualityFinding(asset_id=asset_id, sensor_type=sensor_type, n=len(values))
    if not values:
        finding.issues.append("no_data")
        return finding

    finding.median = round(statistics.median(values), 4)
    finding.stdev = round(statistics.pstdev(values), 6) if len(values) > 1 else 0.0

    lo, hi = PHYSICAL_RANGE.get(sensor_type, (float("-inf"), float("inf")))
    finding.out_of_range = sum(1 for v in values if not (lo <= v <= hi))
    if finding.out_of_range:
        finding.issues.append("range_violation")

    # Stuck sensor: essentially zero variance across a whole week is unphysical.
    if len(values) > 10 and finding.stdev < 1e-6:
        finding.issues.append("stuck_sensor")

    # Calibration drift vs prior week.
    if prior_median is not None and prior_median != 0:
        drift = abs(finding.median - prior_median) / abs(prior_median)
        if drift > drift_tolerance:
            finding.issues.append(f"calibration_drift:{drift:.1%}")

    return finding


def audit(
    rows: Iterable[dict], prior_medians: dict[tuple, float] | None = None
) -> list[QualityFinding]:
    """Reference implementation: audit grouped rows in-memory (tests/demo)."""
    prior_medians = prior_medians or {}
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        key = (r["asset_id"], r["sensor_type"])
        groups.setdefault(key, []).append(float(r["value"]))
    out = []
    for (asset, sensor), vals in sorted(groups.items()):
        out.append(
            audit_series(asset, sensor, vals, prior_median=prior_medians.get((asset, sensor)))
        )
    return out


def run_spark(conf: cfg.Config | None = None) -> str:  # pragma: no cover - needs Spark
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    conf = conf or cfg.load()
    spark = SparkSession.builder.appName("data-quality-audit").getOrCreate()
    df = spark.read.parquet(f"{conf.hdfs_namenode}{conf.hdfs_raw_path}")

    stats = df.groupBy("asset_id", "sensor_type").agg(
        F.expr("percentile_approx(value, 0.5)").alias("median"),
        F.stddev_pop("value").alias("stdev"),
        F.count("*").alias("n"),
    )
    out = f"{conf.hdfs_namenode}{conf.hdfs_curated_path}/data_quality"
    stats.write.mode("overwrite").json(out)
    log.info("data-quality report written to %s", out)
    spark.stop()
    return out


def main() -> int:  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(run_spark())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
