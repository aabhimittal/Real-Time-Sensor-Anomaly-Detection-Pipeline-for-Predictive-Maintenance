# Architecture

This document describes how data moves through the pipeline and why each stage is
shaped the way it is.

## Data flow

```
 simulator ──► Kafka (per-sensor topics) ──► Flink ──► maintenance.alerts
                       │                        │
                       │                        └──► sensor.anomalies
                       └────────────────────────────► HDFS raw (durable archive)
                                                          │
                                          Spark batch ◄────┘
                                          (retrain / backfill / audit)
                                                          │
                                                          └──► HDFS curated + /models
```

1. **Producer** (`data_generator/producer.py`) drives the simulator in wall-clock
   time and publishes each reading to its per-type Kafka topic, keyed by
   `asset_id`.
2. **Kafka** buffers with short, bounded retention. It is a transport and replay
   buffer, not the store.
3. **Flink** consumes with event-time semantics, maintains per-asset baselines in
   keyed state, scores every reading, correlates across sensors, and emits alerts.
   It also tees the raw stream to HDFS as the durable system-of-record.
4. **HDFS** holds raw (months), curated (backfill output, DQ reports), and models.
5. **Spark** periodically scans HDFS to retrain baselines, backfill new algorithm
   versions over history, and audit sensor health.

## Kafka: topic & partition design

| Topic | Partitions | Retention | Policy | Rationale |
|-------|-----------:|-----------|--------|-----------|
| `sensor.vibration` | 6 | 6h, 5 GiB cap | delete | Highest rate (~100 Hz) → most consumer parallelism; hard byte cap. |
| `sensor.temperature` | 2 | 12h | delete | Low rate; keep a bit longer since volume is small. |
| `sensor.pressure` | 3 | 12h | delete | Mid rate. |
| `sensor.anomalies` | 3 | 3d | delete | Useful window for tuning/backtesting. |
| `maintenance.alerts` | 3 | ∞ | **compact** | Keyed by `asset:fault`; compaction keeps the *latest* state per key so a dashboard can always read "current open alerts" while storage stays bounded. |

Keying every sensor topic by `asset_id` keeps all of an asset's readings on one
partition, preserving the per-asset ordering the stateful baselines rely on.

**"Kafka is not a database."** Every topic has an explicit retention or compaction
policy (`config/kafka/topics.yml`, applied by `scripts/create_topics.sh`). The
durable copy of everything lives in HDFS; Kafka only holds a short replay buffer.

## Flink: the streaming brain

### Event time & watermarks

Readings carry an `event_time_ms` (when the sensor sampled) that is distinct from
processing time. Flink assigns timestamps from that field and uses a
**bounded-out-of-orderness** watermark (`WATERMARK_SECONDS`, default 10s). When a
sensor reconnects and floods late data, windows that have not yet passed the
watermark still incorporate it correctly.

- Too **aggressive** (small bound): valid late readings are dropped.
- Too **lenient** (large bound): windows close late, alert latency grows.

### State & detectors

State is keyed by `asset_id` so all of an asset's baselines live on one task
(RocksDB backend, checkpointed to HDFS every 10s). Three detectors run together:

- **Rolling z-score** (`ZScoreDetector`) — adaptive baseline, catches transients.
- **EWMA control chart** (`EwmaDetector`) — cheap, no window buffer, reacts fast.
- **Fixed operating envelope** (`ThresholdDetector`) — ISO-10816-style hard limits
  that catch a *sustained* degraded regime the adaptive baseline learns to ignore.

### CEP: multi-sensor correlation

A single spiking sensor is noise. A real fault has a **signature** across sensors:

| Signature | Sensors | Severity |
|-----------|---------|----------|
| `bearing_wear` | vibration + temperature | CRITICAL |
| `seal_leak` | pressure + temperature | WARNING |
| `imbalance` | vibration + pressure | WARNING |

`pipeline/detection.py::correlate` fires only when *all* required sensors are
anomalous within the correlation window. The alerting layer keeps a rolling
window of recent anomalies (mirroring Flink CEP) so vibration flagged now can
correlate with temperature flagged seconds later.

## Alerting policy

`pipeline/alerting.py` converts anomalies into pages:

1. **Correlated fault** → alert immediately (subject to cool-down).
2. **Single-sensor** → only after it *persists* `persist_count` times; lone spikes
   are suppressed.
3. **De-dup / cool-down** → identical alerts (same `asset:fault`) within
   `cooldown_ms` are collapsed.
4. **Decay** → streams that recover have their persistence counter reset.

## Spark: the batch analyst

- **`nightly_retrain.py`** — robust per-asset baselines (median + MAD, not
  mean/std, so historical fault excursions don't poison the baseline). Written to
  `/data/models`; the streaming job loads them as a cold-start prior.
- **`backfill.py`** — replays raw history through the *exact same* detection code
  the live job runs, so "what would the new algorithm have caught last month?" is
  answerable and provably consistent with production.
- **`data_quality_audit.py`** — calibration drift, stuck sensors, gaps, and
  physically-impossible values. Catches instruments that lie *slowly*.

## HDFS layout

```
/data/sensors/raw        raw telemetry, partitioned by dt (system-of-record)
/data/sensors/curated    backfill alerts, data-quality reports
/data/models             nightly-retrained baseline models
/flink/checkpoints       Flink state backend checkpoints
```

## Code sharing = correctness

The single most important design choice: **detection logic is a framework-agnostic
library**, not code embedded in the Flink job. The streaming job, the Spark
backfill, and the unit tests all import `pipeline/`. That is what guarantees the
live path and the batch path agree on what "anomalous" means — a property the test
suite actively enforces.
