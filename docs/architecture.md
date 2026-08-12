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

## Industrial hardening layers

Between the Kafka source and the detectors sit guards that exist because the
un-guarded pipeline demonstrably broke on real-world input. The order is
deliberate — each stage protects the state of the one after it.

```
reading ─► integrity ─► liveness ─► regime ─► [gate] ─► detectors ─► alerting
           (reject)     (heartbeat) (state)              (score)      (policy)
                                        │                               │
                                        └──► transitions ──► utilisation │
                                                                         ▼
              window ─► trending ─► prognostics ─► "breach in ~N days"  fleet
                                                                     correlation
```

| Layer | Module | Failure it prevents |
|-------|--------|---------------------|
| **Integrity** | `integrity.py` | A single `NaN` folded into a rolling sum can never be evicted — the baseline stays `NaN` forever and that sensor **never alerts again**. Also: Kafka at-least-once redelivery biasing baselines, a dead-RTC sensor stamping readings a year ahead and wrecking windowing, and late data being silently merged into the wrong window. Every rejection is counted, because silent data loss is worse than none. |
| **Regime** | `regime.py` | A machine that is simply **switched off** reads near-zero everywhere, which is a huge deviation from its running baseline — the un-gated pipeline raised 929 anomalies and a CRITICAL "bearing wear" page on a planned shutdown. Alert fatigue from exactly this is why condition-monitoring deployments get muted. |
| **Liveness** | `liveness.py` | A dead sensor sends *nothing*, and a reading-driven pipeline answers nothing with nothing — forever, while the dashboard stays green. Only a time-driven check can raise this. |
| **Prognostics** | `prognostics.py` | Detection alone is not *predictive*. Robust (Theil-Sen) trend extrapolation converts an elevated reading into a date to schedule against. |
| **Fleet** | `fleet.py` | A site-wide cause (supply sag, ambient spike) makes every machine deviate at once, producing N pages naming N machines and hiding the one fact that matters. |

Two behaviours are worth calling out because they are easy to get subtly wrong:

* **Gating happens *before* the detectors, not after the alert.** Suppressing a
  finished alert looks equivalent but is not: by then the alerting layer has
  stamped its de-duplication cool-down and advanced its persistence counters, so a
  shutdown's worth of discarded alerts silently blinds the pipeline to the *next*
  real fault sharing that dedup key. Gating early also freezes the baselines, so a
  stopped machine's near-zero readings never corrupt them.
* **Uncertainty fails open.** `UNKNOWN` regime is alertable. Suppressing on
  uncertainty converts "we don't know" into silence, which is how a real fault
  goes unreported; the opposite error costs a wasted glance at a dashboard.

## Learned multivariate model (train in Spark, score in Flink)

The univariate detectors above judge one sensor at a time. The learned layer adds a
*multivariate* view that catches a sensor drifting out of its normal relationship
with the others — even when each individual reading is in-range.

```
 HDFS raw ──► Spark train_model.py ──► anomaly_model.json (HDFS /data/models)
                                              │  loaded on startup
                                              ▼
 sensor stream ──► Flink: FeatureWindower ──► LearnedDetector.evaluate ──► alerts
```

- **Features** (`pipeline/features.py`): each tumbling window becomes one feature
  vector per asset — the mean and std of every sensor (6 dims). The *same* windowing
  runs in batch (`window_features`, for training) and streaming (`FeatureWindower`,
  for scoring), so trained and scored vectors are identical by construction.
- **Model** (`pipeline/ml.py`): a **Mahalanobis** model (default) learns the mean
  and covariance of the healthy joint distribution; a point off the correlation
  ridge scores a large distance. An **Isolation Forest** is available for global
  outliers. Both are pure-Python and serialise to JSON.
- **Training** (`spark_jobs/train_model.py`): a full scan over HDFS history →
  feature vectors → fit → write `anomaly_model.json` back to HDFS.
- **Scoring** (`flink_jobs/anomaly_job.py`): the job loads the model on startup
  (degrading gracefully to the statistical detectors if none exists), scores each
  closed window, and routes multivariate alerts through the same de-dup/cool-down
  policy as every other alert. The threshold is calibrated from the training-score
  distribution, and the alert names the sensor that broke the pattern via the
  Mahalanobis per-feature contributions.

The `load_decoupling` fault in the simulator exercises exactly this: vibration
drifts to the top of its normal band while temperature/pressure stay
load-consistent. Every reading is inside its envelope and the adaptive baseline
absorbs it — so the univariate detectors stay silent and only the learned model
fires. See `tests/test_learned_integration.py`.

## Spark: the batch analyst

- **`nightly_retrain.py`** — robust per-asset baselines (median + MAD, not
  mean/std, so historical fault excursions don't poison the baseline). Written to
  `/data/models`; the streaming job loads them as a cold-start prior.
- **`train_model.py`** — trains the multivariate anomaly model (above) over HDFS
  history and writes the model JSON back to HDFS for the streaming job to load.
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
