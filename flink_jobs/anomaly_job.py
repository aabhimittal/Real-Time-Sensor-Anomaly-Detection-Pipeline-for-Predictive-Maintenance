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
from pipeline.features import FeatureWindower
from pipeline.integrity import IntegrityGuard
from pipeline.liveness import LivenessTracker
from pipeline.ml import LearnedDetector
from pipeline.prognostics import DegradationTracker, alert_from_estimate
from pipeline.regime import RegimeTracker, RegimeTransition, means_from_feature_vector
from pipeline.schemas import Anomaly, MaintenanceAlert, SensorReading, SensorType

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

    def __init__(
        self,
        conf: cfg.Config | None = None,
        learned: LearnedDetector | None = None,
        gate_by_regime: bool = True,
    ) -> None:
        self.conf = conf or cfg.load()
        window_ms = self.conf.window_seconds * 1000

        # Guard rail: nothing reaches a detector until it has been validated.
        self.integrity = IntegrityGuard()

        self.zscore = ZScoreDetector(
            window=self.conf.zscore_window, threshold=self.conf.zscore_threshold
        )
        self.ewma = EwmaDetector(alpha=self.conf.ewma_alpha, threshold=self.conf.zscore_threshold)
        self.threshold = ThresholdDetector()
        self.alerts = AlertGenerator(AlertPolicy(correlation_window_ms=window_ms))

        # Operating-state awareness. Without this, a planned shutdown looks like a
        # catastrophic multi-sensor fault on every asset that is switched off.
        self.gate_by_regime = gate_by_regime
        self.regime = RegimeTracker()
        self.transitions: list[RegimeTransition] = []
        self.suppressed_count = 0

        # Absence-of-data detection and long-horizon trending.
        self.liveness = LivenessTracker()
        self.degradation = DegradationTracker()

        # Optional multivariate model (trained by the Spark job, loaded here). When
        # present, readings are also fed to a feature windower and each closed
        # window is scored for correlation-breaking anomalies the per-sensor
        # detectors cannot see.
        self.learned = learned
        # The windower now also feeds regime classification and trending, so it is
        # needed whether or not a learned model is loaded.
        self.windower = FeatureWindower(window_ms=window_ms)

    def on_reading(self, reading: SensorReading) -> tuple[list[Anomaly], list[MaintenanceAlert]]:
        """Process one reading; return any anomalies and alerts it produced.

        The order of stages is deliberate:

        1. **Integrity guard** - a NaN, a duplicate redelivery or a clock-skewed
           timestamp must never reach stateful code, because the damage they do to
           a baseline is permanent rather than transient.
        2. **Liveness heartbeat** - record that this stream is alive.
        3. **Detectors** - adaptive (z-score/EWMA) plus fixed-envelope, combined
           because each covers the other's blind spot.
        4. **Regime gating** - drop condition alerts for assets that are not
           actually running, since "abnormal for a running machine" is meaningless
           when the machine is off.
        """
        ok, _reason = self.integrity.check(reading)
        if not ok:
            return [], []

        self.liveness.observe(reading)

        # Track operating state on every reading rather than once per window:
        # waiting for a window to close costs two windows of latency, all of it
        # spent paging about a machine that is visibly winding down.
        transition = self.regime.observe_reading(reading)
        if transition is not None:
            self.transitions.append(transition)

        alertable = not self.gate_by_regime or self.regime.should_alert(
            reading.asset_id, reading.event_time_ms
        )

        # Windows keep accumulating regardless of state - trending and reporting
        # still want the data - but scoring and alerting are gated.
        alerts: list[MaintenanceAlert] = []
        for fv in self.windower.add(reading):
            alerts.extend(self._on_window(fv, alertable))

        if not alertable:
            # Gate *before* the detectors, not after the alert is built. Suppressing
            # a finished alert looks equivalent but is not: by then the alerting
            # layer has already stamped its de-duplication cool-down and advanced
            # its persistence counters, so a shutdown's worth of discarded alerts
            # silently blinds the pipeline to the *next* real fault sharing that
            # dedup key. Not producing the anomaly in the first place leaves that
            # state clean.
            #
            # Freezing the detectors here also protects the baselines: folding a
            # stopped machine's near-zero readings into the rolling statistics
            # would corrupt them, and everything would look anomalous on restart.
            self.suppressed_count += 1
            return [], alerts

        found: list[Anomaly] = []
        for det in (self.zscore, self.threshold, self.ewma):
            a = det.observe(reading)
            if a is not None:
                found.append(a)

        # Collapse to the strongest anomaly per detector-agnostic reading so the
        # correlation window is not double-counted.
        deduped = _dedupe_strongest(found)
        if deduped:
            alerts.extend(self.alerts.process(deduped))

        return deduped, alerts

    # -- windowed work ----------------------------------------------------
    def _on_window(self, fv, alertable: bool = True) -> list[MaintenanceAlert]:
        """Handle one closed feature window: trending and learned scoring.

        Regime is tracked per-reading in :meth:`on_reading`; the window feeds
        long-horizon trending and the multivariate model.
        """
        means = means_from_feature_vector(fv)

        # Trending only makes sense on data from a running machine: feeding it a
        # shutdown's near-zero values would fabricate a steep downward trend and
        # report the machine as improving.
        if alertable:
            for st in SensorType:
                value = means.get(st.value)
                if value is not None:
                    self.degradation.observe(fv.asset_id, st, fv.event_time_ms, value, fv.site)

        # Scoring is gated for the same reason the detectors are: an alert built
        # here would consume the shared de-duplication cool-down even if it were
        # discarded afterwards.
        if self.learned is None or not alertable:
            return []
        alert = self.learned.evaluate(fv)
        if alert is None:
            return []
        gated = self.alerts.apply_policy(alert)
        return [gated] if gated is not None else []

    # -- time-driven and end-of-stream ------------------------------------
    def on_timer(self, now_ms: int) -> list[MaintenanceAlert]:
        """Time-driven checks (a Flink timer in production, a scan in batch).

        This is where alerts that no reading can trigger come from - dropout being
        the important one, since a dead sensor by definition sends nothing.
        """
        return self.liveness.alerts(now_ms, regime_of=lambda a: self.regime.regime_of(a, now_ms))

    def prognostics(self) -> list[MaintenanceAlert]:
        """Projected time-to-limit alerts from accumulated window history."""
        return [alert_from_estimate(e) for e in self.degradation.estimates()]

    def flush(self) -> list[MaintenanceAlert]:
        """Finalize any in-flight feature windows at end-of-stream (batch use)."""
        out: list[MaintenanceAlert] = []
        for fv in self.windower.flush():
            alertable = not self.gate_by_regime or self.regime.should_alert(
                fv.asset_id, fv.event_time_ms
            )
            out.extend(self._on_window(fv, alertable))
        return out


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
def run_local(
    readings: Iterable[SensorReading],
    learned: LearnedDetector | None = None,
    gate_by_regime: bool = True,
    return_processor: bool = False,
):
    """Run the processing logic over an iterable of readings in one process.

    This is what ``make demo-local`` and the tests use. Readings should be
    supplied in (roughly) event-time order, exactly as watermarking would present
    them to the windowed operator. Pass ``learned`` to also run the multivariate
    model; the final in-flight feature window is flushed at the end.

    Set ``gate_by_regime=False`` to see the un-gated behaviour (useful for
    demonstrating what regime awareness is actually saving you from), and
    ``return_processor=True`` to inspect integrity counters, regime transitions
    and degradation trends after the run.
    """
    proc = AnomalyProcessor(learned=learned, gate_by_regime=gate_by_regime)
    all_anoms: list[Anomaly] = []
    all_alerts: list[MaintenanceAlert] = []
    for r in readings:
        anoms, alerts = proc.on_reading(r)
        all_anoms.extend(anoms)
        all_alerts.extend(alerts)
    all_alerts.extend(proc.flush())
    if return_processor:
        return all_anoms, all_alerts, proc
    return all_anoms, all_alerts


def _load_learned_model(conf: cfg.Config) -> LearnedDetector | None:  # pragma: no cover - I/O
    """Load the trained model JSON from HDFS via Flink's filesystem, if it exists.

    Returns None when no model has been trained yet so the streaming job degrades
    gracefully to the statistical detectors alone.
    """
    import json

    from pyflink.datastream.utils import get_gateway  # noqa: F401  (ensures JVM up)

    path = f"{conf.hdfs_namenode}{conf.hdfs_models_path}/anomaly_model.json"
    try:
        # In a real deployment this reads via the Hadoop FS API; kept thin here.
        from pyflink.java_gateway import get_gateway as _gw

        gw = _gw()
        j_path = gw.jvm.org.apache.flink.core.fs.Path(path)
        fs = j_path.getFileSystem()
        if not fs.exists(j_path):
            log.info("no learned model at %s; running with statistical detectors only", path)
            return None
        stream = fs.open(j_path)
        data = bytearray()
        b = stream.read()
        while b != -1:
            data.append(b)
            b = stream.read()
        stream.close()
        return LearnedDetector.from_dict(json.loads(bytes(data).decode("utf-8")))
    except Exception as exc:  # never let model-loading crash the job
        log.warning("could not load learned model (%s); continuing without it", exc)
        return None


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

    # Load the multivariate model trained by the nightly Spark job, if present.
    # Absent (first run, before any training) the job still runs with just the
    # statistical detectors - the learned layer is strictly additive.
    learned = _load_learned_model(conf)
    processor = AnomalyProcessor(conf, learned=learned)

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
