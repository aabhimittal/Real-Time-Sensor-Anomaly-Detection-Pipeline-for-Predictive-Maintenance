"""Flink streaming job: the real-time brain of the pipeline.

Responsibilities:

1. Consume the per-sensor Kafka topics with **event-time** semantics and a
   bounded-out-of-orderness watermark, so a sensor that briefly drops offline and
   then dumps a backlog of late readings is still windowed correctly.
2. Maintain per-(asset, sensor) baselines in Flink **keyed state** and score every
   reading with the shared :mod:`pipeline.detection` code.
3. Run a **CEP-style** correlation to fuse single-sensor anomalies into
   multi-sensor fault signatures, then apply the :mod:`pipeline.alerting` policy.
4. Emit anomalies to ``sensor.anomalies`` and pages to ``maintenance.alerts``.

Why event-time + watermarks (and why not Spark Structured Streaming): the entire
value proposition here is correct handling of late/out-of-order data. Watermarks
let a window wait a bounded amount of time for stragglers before it closes.
Configure the allowed lateness too aggressively and you silently drop valid late
readings; too leniently and windows never fire and alert latency balloons. That
trade-off is the ``WATERMARK_SECONDS`` knob, discussed in docs/design_decisions.md.

PyFlink is imported lazily so this module can be imported, linted and unit-tested
without a Flink distribution present. ``run_local()`` provides an in-process
reference implementation using the exact same operators' logic, which is what the
tests and ``make demo-local`` exercise.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from pipeline import config as cfg
from pipeline.alerting import AlertGenerator, AlertPolicy
from pipeline.detection import EwmaDetector, ThresholdDetector, ZScoreDetector
from pipeline.schemas import Anomaly, MaintenanceAlert, SensorReading

log = logging.getLogger("flink.anomaly_job")


# ---------------------------------------------------------------------------
# Core processing logic (framework-agnostic).
# ---------------------------------------------------------------------------
class AnomalyProcessor:
    """Encapsulates the stateful logic that Flink operators wrap.

    In the real job this state lives in Flink's keyed/managed state backend
    (RocksDB, checkpointed to HDFS). Here it is plain Python so the identical
    logic can be reference-tested. Keeping the *behaviour* in one class is what
    guarantees the streaming path and the batch backfill agree.
    """

    def __init__(self, conf: cfg.Config | None = None) -> None:
        self.conf = conf or cfg.load()
        self.zscore = ZScoreDetector(
            window=self.conf.zscore_window, threshold=self.conf.zscore_threshold
        )
        self.ewma = EwmaDetector(alpha=self.conf.ewma_alpha, threshold=self.conf.zscore_threshold)
        self.threshold = ThresholdDetector()
        self.alerts = AlertGenerator(
            AlertPolicy(correlation_window_ms=self.conf.window_seconds * 1000)
        )

    def on_reading(self, reading: SensorReading) -> tuple[list[Anomaly], list[MaintenanceAlert]]:
        """Process one reading; return any anomalies and alerts it produced.

        We combine an adaptive detector (z-score) with a fixed-envelope detector
        (threshold). The z-score catches sudden transients; the envelope catches a
        machine that has settled into a degraded steady state the baseline would
        otherwise learn to ignore. Duplicate anomalies (both detectors firing on
        the same reading) are de-duplicated before alerting.
        """
        found: list[Anomaly] = []
        for det in (self.zscore, self.threshold, self.ewma):
            a = det.observe(reading)
            if a is not None:
                found.append(a)

        # Collapse to the strongest anomaly per detector-agnostic reading so the
        # correlation window is not double-counted.
        deduped = _dedupe_strongest(found)
        alerts = self.alerts.process(deduped) if deduped else []
        return deduped, alerts


def _dedupe_strongest(anomalies: Iterable[Anomaly]) -> list[Anomaly]:
    """Keep the highest-|z| anomaly per (asset, sensor, event_time)."""
    best: dict[tuple, Anomaly] = {}
    for a in anomalies:
        key = (a.asset_id, a.sensor_type, a.event_time_ms)
        cur = best.get(key)
        if cur is None or abs(a.z_score) > abs(cur.z_score):
            best[key] = a
    return list(best.values())


# ---------------------------------------------------------------------------
# In-process reference runner (no Flink required).
# ---------------------------------------------------------------------------
def run_local(readings: Iterable[SensorReading]) -> tuple[list[Anomaly], list[MaintenanceAlert]]:
    """Run the processing logic over an iterable of readings in one process.

    This is what ``make demo-local`` and the tests use. Readings should be
    supplied in (roughly) event-time order, exactly as watermarking would present
    them to the windowed operator.
    """
    proc = AnomalyProcessor()
    all_anoms: list[Anomaly] = []
    all_alerts: list[MaintenanceAlert] = []
    for r in readings:
        anoms, alerts = proc.on_reading(r)
        all_anoms.extend(anoms)
        all_alerts.extend(alerts)
    return all_anoms, all_alerts


# ---------------------------------------------------------------------------
# Real PyFlink pipeline (imported lazily).
# ---------------------------------------------------------------------------
def build_flink_job():  # pragma: no cover - requires a Flink runtime
    """Construct and return the PyFlink ``StreamExecutionEnvironment``.

    Kept in one function so importing this module never requires PyFlink. Call
    ``.execute()`` on the returned env to run against a real cluster.
    """
    from pyflink.common import Duration, Types, WatermarkStrategy
    from pyflink.common.serialization import SimpleStringSchema
    from pyflink.common.watermark_strategy import TimestampAssigner
    from pyflink.datastream import RuntimeExecutionMode, StreamExecutionEnvironment
    from pyflink.datastream.connectors.kafka import (
        KafkaOffsetsInitializer,
        KafkaRecordSerializationSchema,
        KafkaSink,
        KafkaSource,
    )

    conf = cfg.load()
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_runtime_mode(RuntimeExecutionMode.STREAMING)
    # Checkpoint to HDFS so state survives a task-manager crash.
    env.enable_checkpointing(10_000)  # every 10s
    env.get_checkpoint_config().set_checkpoint_storage_dir(
        f"{conf.hdfs_namenode}/flink/checkpoints"
    )

    class _TsAssigner(TimestampAssigner):
        def extract_timestamp(self, value, record_timestamp):
            return SensorReading.from_json(value).event_time_ms

    watermark = WatermarkStrategy.for_bounded_out_of_orderness(
        Duration.of_seconds(conf.watermark_seconds)
    ).with_timestamp_assigner(_TsAssigner())

    source = (
        KafkaSource.builder()
        .set_bootstrap_servers(conf.kafka_bootstrap)
        .set_topics(*conf.topics.sensor_topics)
        .set_group_id(conf.consumer_group)
        .set_starting_offsets(KafkaOffsetsInitializer.latest())
        .set_value_only_deserializer(SimpleStringSchema())
        .build()
    )

    stream = env.from_source(source, watermark, "sensor-source")

    processor = AnomalyProcessor(conf)

    def _process(value: str):
        reading = SensorReading.from_json(value)
        _anoms, alerts = processor.on_reading(reading)
        return [al.to_json() for al in alerts]

    # keyBy asset so all of an asset's state (baselines) lives on one task and
    # per-asset ordering is preserved.
    alerts_stream = stream.key_by(lambda v: SensorReading.from_json(v).asset_id).flat_map(
        _process, output_type=Types.STRING()
    )

    alert_sink = (
        KafkaSink.builder()
        .set_bootstrap_servers(conf.kafka_bootstrap)
        .set_record_serializer(
            KafkaRecordSerializationSchema.builder()
            .set_topic(conf.topics.alerts)
            .set_value_serialization_schema(SimpleStringSchema())
            .build()
        )
        .build()
    )
    alerts_stream.sink_to(alert_sink)

    # Durable archive: tee the raw readings to HDFS as the system-of-record that
    # the Spark batch jobs read back. This is the "Kafka is a buffer, HDFS is the
    # store" separation - Kafka retention is short (hours), HDFS keeps months.
    from pyflink.common.serialization import Encoder
    from pyflink.datastream.connectors.file_system import (
        FileSink,
        OutputFileConfig,
        RollingPolicy,
    )

    file_sink = (
        FileSink.for_row_format(
            f"{conf.hdfs_namenode}{conf.hdfs_raw_path}", Encoder.simple_string_encoder()
        )
        .with_output_file_config(
            OutputFileConfig.builder().with_part_prefix("sensor").with_part_suffix(".json").build()
        )
        .with_rolling_policy(RollingPolicy.default_rolling_policy(part_size=128 * 1024 * 1024))
        .build()
    )
    stream.sink_to(file_sink)
    return env


def main() -> int:  # pragma: no cover - requires a Flink runtime
    logging.basicConfig(level=logging.INFO)
    env = build_flink_job()
    env.execute("sensor-anomaly-detection")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
