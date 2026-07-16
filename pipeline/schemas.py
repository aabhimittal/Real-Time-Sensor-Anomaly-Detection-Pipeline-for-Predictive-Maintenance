"""Wire contracts shared by every stage of the pipeline.

Everything that crosses a Kafka topic, lands in HDFS, or is passed between the
streaming and batch layers is defined here. Using a single serialization module
guarantees the producer, the Flink job, and the Spark jobs all speak the same
JSON dialect - a surprisingly common source of bugs in multi-runtime pipelines.

We intentionally keep these as plain ``dataclasses`` + JSON rather than reaching
for Avro/Protobuf. For a portfolio-scale project JSON keeps the barrier to entry
low and every runtime (Python producer, PyFlink, PySpark) can parse it without a
schema registry. The trade-off is documented in ``docs/design_decisions.md``.
"""

from __future__ import annotations

import enum
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any


class SensorType(str, enum.Enum):
    """The classes of sensor an industrial asset exposes.

    Each type is deliberately mapped to its own Kafka topic so a firehose of
    1 kHz vibration data can never starve the 10 Hz temperature stream - see
    ``config/kafka/topics.yml``.
    """

    VIBRATION = "vibration"
    TEMPERATURE = "temperature"
    PRESSURE = "pressure"

    @property
    def topic(self) -> str:
        """Kafka topic this sensor type is published to."""
        return f"sensor.{self.value}"

    @property
    def unit(self) -> str:
        return {
            SensorType.VIBRATION: "mm/s",
            SensorType.TEMPERATURE: "degC",
            SensorType.PRESSURE: "kPa",
        }[self]


class AnomalySeverity(str, enum.Enum):
    """Severity buckets, ordered from least to most urgent."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"info": 0, "warning": 1, "critical": 2}[self.value]


@dataclass(frozen=True)
class SensorReading:
    """A single measurement from one sensor on one asset.

    ``event_time_ms`` is the *event* time (when the sensor sampled the value),
    which is distinct from processing time. The whole point of using Flink is to
    key windows off this field so late/out-of-order data is handled correctly.
    """

    asset_id: str
    sensor_type: SensorType
    value: float
    event_time_ms: int
    # Optional machine-readable context that travels with the reading.
    site: str = "site-unknown"
    unit: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.unit:
            # frozen dataclass: bypass the immutability guard for a derived default.
            object.__setattr__(self, "unit", self.sensor_type.unit)

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sensor_type"] = self.sensor_type.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SensorReading:
        return cls(
            asset_id=d["asset_id"],
            sensor_type=SensorType(d["sensor_type"]),
            value=float(d["value"]),
            event_time_ms=int(d["event_time_ms"]),
            site=d.get("site", "site-unknown"),
            unit=d.get("unit", ""),
            meta=d.get("meta", {}) or {},
        )

    @classmethod
    def from_json(cls, raw: str) -> SensorReading:
        return cls.from_dict(json.loads(raw))

    @property
    def kafka_key(self) -> str:
        """Partition key: keeping an asset's readings on one partition preserves
        per-asset ordering, which the windowed baseline logic relies on."""
        return self.asset_id


@dataclass(frozen=True)
class Anomaly:
    """A statistically-flagged deviation for a single sensor stream.

    Produced by the detection layer. An anomaly is *not* yet an alert - a single
    z-score spike is noisy. The alerting layer aggregates/correlates anomalies
    before it ever pages a technician.
    """

    asset_id: str
    sensor_type: SensorType
    value: float
    baseline_mean: float
    baseline_std: float
    z_score: float
    event_time_ms: int
    detector: str
    site: str = "site-unknown"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sensor_type"] = self.sensor_type.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Anomaly:
        return cls(
            asset_id=d["asset_id"],
            sensor_type=SensorType(d["sensor_type"]),
            value=float(d["value"]),
            baseline_mean=float(d["baseline_mean"]),
            baseline_std=float(d["baseline_std"]),
            z_score=float(d["z_score"]),
            event_time_ms=int(d["event_time_ms"]),
            detector=d["detector"],
            site=d.get("site", "site-unknown"),
        )

    @classmethod
    def from_json(cls, raw: str) -> Anomaly:
        return cls.from_dict(json.loads(raw))


@dataclass(frozen=True)
class MaintenanceAlert:
    """The actionable output of the pipeline: "go inspect asset X".

    This is what gets published to ``maintenance.alerts`` and would fan out to
    PagerDuty / a CMMS work-order system in production.
    """

    asset_id: str
    severity: AnomalySeverity
    reason: str
    contributing_sensors: list
    event_time_ms: int
    recommended_action: str
    site: str = "site-unknown"
    # A stable identity used to de-duplicate repeated alerts for the same fault.
    dedup_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MaintenanceAlert:
        return cls(
            asset_id=d["asset_id"],
            severity=AnomalySeverity(d["severity"]),
            reason=d["reason"],
            contributing_sensors=list(d.get("contributing_sensors", [])),
            event_time_ms=int(d["event_time_ms"]),
            recommended_action=d["recommended_action"],
            site=d.get("site", "site-unknown"),
            dedup_key=d.get("dedup_key"),
        )

    @classmethod
    def from_json(cls, raw: str) -> MaintenanceAlert:
        return cls.from_dict(json.loads(raw))


def now_ms() -> int:
    """Wall-clock milliseconds. Isolated here so tests can monkeypatch it."""
    return int(time.time() * 1000)
