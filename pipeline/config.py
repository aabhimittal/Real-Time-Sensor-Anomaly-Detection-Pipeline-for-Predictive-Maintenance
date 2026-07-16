"""Central runtime configuration, sourced from environment variables.

Every runtime (producer, Flink job, Spark jobs) reads its connection details from
here so there is a single place that knows where Kafka, HDFS and the topics live.
Defaults point at the ``docker-compose`` stack so ``make demo`` works out of the
box; override via env vars for a real cluster.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from pipeline.schemas import SensorType


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Topics:
    """Kafka topic names. Sensor topics are per-type (see ``SensorType.topic``)."""

    anomalies: str = _env("TOPIC_ANOMALIES", "sensor.anomalies")
    alerts: str = _env("TOPIC_ALERTS", "maintenance.alerts")

    @property
    def sensor_topics(self) -> list[str]:
        return [st.topic for st in SensorType]

    @property
    def all_topics(self) -> list[str]:
        return self.sensor_topics + [self.anomalies, self.alerts]


@dataclass
class Config:
    kafka_bootstrap: str = _env("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    # HDFS namenode URI - where Flink checkpoints and Spark reads/writes Parquet.
    hdfs_namenode: str = _env("HDFS_NAMENODE", "hdfs://localhost:9000")
    hdfs_raw_path: str = _env("HDFS_RAW_PATH", "/data/sensors/raw")
    hdfs_curated_path: str = _env("HDFS_CURATED_PATH", "/data/sensors/curated")
    hdfs_models_path: str = _env("HDFS_MODELS_PATH", "/data/models")
    consumer_group: str = _env("CONSUMER_GROUP", "anomaly-detection")
    topics: Topics = field(default_factory=Topics)

    # Detection tunables (kept here so batch + stream stay in lock-step).
    zscore_window: int = int(_env("ZSCORE_WINDOW", "120"))
    zscore_threshold: float = float(_env("ZSCORE_THRESHOLD", "4.0"))
    ewma_alpha: float = float(_env("EWMA_ALPHA", "0.05"))
    window_seconds: int = int(_env("WINDOW_SECONDS", "60"))
    watermark_seconds: int = int(_env("WATERMARK_SECONDS", "10"))


def load() -> Config:
    """Build a :class:`Config` from the current environment."""
    return Config()
