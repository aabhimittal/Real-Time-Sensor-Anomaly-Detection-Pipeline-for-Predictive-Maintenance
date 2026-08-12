# Real-Time Sensor Anomaly Detection Pipeline for Predictive Maintenance

A streaming platform that ingests telemetry from industrial equipment (motors,
pumps, HVAC, warehouse robots), detects anomalies **in real time**, correlates
signals across sensors, and raises maintenance alerts *before* a failure — with a
batch layer that keeps the models honest over time.

It is built on four technologies, and — importantly — each one is here because the
workload genuinely needs it, not to pad a résumé. Where a technology is arguably
redundant, this README says so plainly and explains the specific case that earns
its place. See [`docs/design_decisions.md`](docs/design_decisions.md) for the full
argument.

```
                                    ┌────────────────────────────────────────────┐
  vibration (100Hz) ┐               │  FLINK  (real-time brain)                   │
  temperature (10Hz)├─► KAFKA ──────►  • event-time windows + watermarks          ├─► maintenance.alerts (compacted)
  pressure (20Hz)   ┘  (per-sensor  │  • rolling z-score + EWMA + fixed envelopes │      │
                        topics)     │  • CEP: multi-sensor fault correlation      │      ▼
                          │         └──────────────────┬──────────────────────────┘  [ PagerDuty / CMMS ]
                          │ raw archive                │ anomalies
                          ▼                            ▼
                 ┌────────────────┐          ┌──────────────────────────────────┐
                 │  HDFS (store)  │◄─────────┤  SPARK (batch analyst)            │
                 │  raw / curated │          │  • nightly baseline retrain       │
                 │  /models       │─────────►│  • algorithm backfill / replay    │
                 └────────────────┘          │  • weekly data-quality audit      │
                                             └──────────────────────────────────┘
```

## Why each technology is here (the honest version)

| Layer | Tech | Why it genuinely earns its place | Where it's weak |
|-------|------|----------------------------------|-----------------|
| **Ingestion** | **Kafka** | Sensors emit at wildly different rates (10 Hz → 1 kHz). Per-**topic** isolation stops the vibration firehose from starving the temperature stream; partitions give per-consumer parallelism. | It is **not a database.** Every topic here has explicit, bounded retention/compaction (`config/kafka/topics.yml`) so storage cost can't run away. |
| **Streaming** | **Flink** | True **event-time** processing with **watermarks**: when a sensor drops offline and dumps 1000 late events, windows still close correctly. Keyed state tracks per-asset baselines; **CEP** correlates sensors. | Watermark tuning is an art — too tight drops valid late data, too loose and windows never fire. Exposed as one knob, `WATERMARK_SECONDS`. |
| **Batch** | **Spark** | **Partially redundant with Flink — and that's acknowledged.** It earns its keep on *hybrid* work: nightly baseline **retrain** over months of history, **backfill/replay** when the algorithm changes, and **data-quality audits**. Embarrassingly-parallel scans over columnar HDFS are exactly what Spark's batch optimizer is for. | If you only ever stream, Flink alone suffices. Spark is justified here *only* by the batch workloads. |
| **Storage** | **Hadoop / HDFS** | The durable system-of-record behind Kafka's short retention. Demonstrates distributed-FS fundamentals and on-prem readiness. | **Borderline legacy for a greenfield 2024 build** — cloud object storage (S3/GCS) has largely replaced it. The recommended evolution is *keep Hadoop/YARN as the compute layer, move storage to S3*. See design docs. |

## What actually makes this more than a toy

- **One detection library, three runtimes.** The anomaly logic lives in
  `pipeline/` as framework-agnostic Python. The Flink job, the Spark backfill,
  and the tests all import the *same* code — so a backfill can never disagree
  with a live alert. `tests/test_batch_jobs.py::test_backfill_replay_matches_live_logic`
  enforces that parity.
- **Adaptive *and* fixed detectors, together.** A slowly-ramping fault gets
  absorbed by an adaptive rolling baseline (only the transient is flagged). Real
  condition-monitoring pairs the adaptive detector with **fixed operating-envelope
  limits** (à la ISO 10816 vibration zones) to catch a machine that has settled
  into a degraded steady state. Both run side by side.
- **Anomalies ≠ alerts.** The detection layer is deliberately trigger-happy; a
  policy layer (`pipeline/alerting.py`) only pages a human on a correlated fault
  signature or a *persistent* single-sensor deviation, with cool-down de-dup so
  one bad bearing doesn't generate 10,000 pages.
- **You can watch a fault develop.** The simulator injects a `bearing_wear` fault
  that ramps in and drives vibration *and* temperature up together — which is what
  lights up the CEP correlation.
- **A learned model that catches what the rules miss.** A multivariate anomaly
  model (`pipeline/ml.py`) is **trained in the nightly Spark job** and **scored
  live in the Flink job** — the batch-trains / stream-scores loop. It learns the
  normal *correlation* between sensors (they rise and fall together with load) and
  flags a sensor that drifts *out of step* — even when every individual reading is
  still inside its operating envelope and the adaptive baseline has absorbed it.
  `scripts/demo_learned.py` shows a `load_decoupling` fault the univariate
  detectors miss entirely and the model catches as CRITICAL.
- **It survives contact with real telemetry.** Industrial data arrives broken in
  specific, recurring ways, and each one used to break something here — a single
  `NaN` *permanently* poisoned a rolling baseline, Kafka redelivery silently
  biased it, a sensor with a dead clock wrecked windowing, and a machine that was
  simply **switched off** raised 929 anomalies and a CRITICAL "bearing wear" page.
  Those are now guarded, gated, and regression-tested (`make demo-industrial`).
- **It predicts, not just detects.** Robust trend extrapolation
  (`pipeline/prognostics.py`) turns "vibration is elevated" into "reaches its
  limit in ~2.8 days" — a date a planner can schedule against, which is the
  actual deliverable of *predictive* maintenance.

## Quick start

### 1. See it work in 5 seconds (no infrastructure)

The entire detection pipeline runs in one process — no Kafka, Flink, Spark, or
HDFS required:

```bash
pip install -r requirements-dev.txt
make demo-local        # or: python -m scripts.demo_local
```

You'll see it ingest ~16k readings, flag raw anomalies, and raise a **CRITICAL**
correlated `bearing_wear` alert once the injected fault matures:

```
[CRITICAL] t=104s  asset-000  (temperature, vibration)
           Correlated fault signature 'bearing_wear' detected across temperature, vibration.
           -> Schedule bearing inspection within 24h; check lubrication.
```

Then see the **learned multivariate model** catch a fault the rule-based detectors
cannot — it trains, serializes, reloads, and scores, all in one process:

```bash
make demo-learned      # or: python -m scripts.demo_learned
```

```
Univariate detectors (z-score / EWMA / envelope): 0 alerts
Multivariate learned model:                       1 alerts

[CRITICAL] asset-000 (vibration, temperature)
     Multivariate anomaly (mahalanobis score 125.44 ≥ 21.37); sensors out of
     their normal joint pattern: vibration, temperature.

The learned model caught a fault the per-sensor detectors could not.
```

Then see the **industrial hardening** — five scenarios that break a naive
pipeline, and what each guard changes:

```bash
make demo-industrial   # or: python -m scripts.demo_industrial
```

```
2. PLANNED SHUTDOWN  - a machine that is simply switched off
   without regime awareness : 6 alerts
        [CRITICAL] Sustained anomaly on pressure: value 1.05 breached the operati...
   with regime awareness    : 0 alerts
   utilisation              : {'off': 0.43, 'running': 0.554286, 'idle': 0.015714}

4. SLOW DEGRADATION  - predicting *when*, not just detecting *that*
   projection : breach in 2.8 days (range 2.7-3.0)
        [CRITICAL] Schedule maintenance within 2 day(s), before the limit is reached
```

### 2. Run the full stack

```bash
make up            # start Kafka + Flink + Spark + HDFS (docker compose)
make setup         # create Kafka topics (with retention) + HDFS layout
make flink-submit  # submit the streaming job
make produce INJECT=bearing_wear    # stream telemetry, inject a fault after 30s
```

Watch alerts land on the `maintenance.alerts` topic; open the Flink dashboard at
http://localhost:8081 and the HDFS UI at http://localhost:9870.

Batch jobs:

```bash
make spark-retrain   # recompute robust per-asset baselines from HDFS history
make spark-train     # train the multivariate anomaly model -> model JSON in HDFS
make spark-audit     # weekly calibration-drift / stuck-sensor audit
```

The Flink job loads the trained model on startup (falling back to the statistical
detectors alone if none exists yet), so the learned layer is strictly additive.

## Repository layout

```
pipeline/               # Framework-agnostic core (pure stdlib, fully unit-tested)
  schemas.py            #   wire contracts: SensorReading, Anomaly, MaintenanceAlert
  sensors.py            #   simulator: faults, load correlation, operating states
  detection.py          #   z-score, EWMA, fixed-envelope, and CEP correlation
  features.py           #   windowed multivariate feature extraction (batch + stream)
  ml.py                 #   learned models: Mahalanobis + Isolation Forest, from scratch
  integrity.py          #   guard: NaN/Inf, duplicates, clock skew, late data
  regime.py             #   operating-state detection (off/idle/startup/running) + gating
  liveness.py           #   dropout detection - the alerts that *absence* of data raises
  prognostics.py        #   robust trend extrapolation -> time-to-limit (RUL)
  fleet.py              #   common-cause correlation / alert-storm suppression
  alerting.py           #   anomaly -> alert policy (persistence, correlation, dedup)
  config.py             #   env-driven runtime config (single source of truth)
data_generator/         # Kafka producer that drives the simulator in wall-clock time
flink_jobs/             # PyFlink streaming job (+ in-process reference runner)
spark_jobs/             # PySpark batch: retrain, train_model, backfill, data-quality
config/kafka/           # topic declarations w/ retention + compaction policy
infra/hadoop/           # HDFS/YARN configuration for the compose stack
scripts/                # topic creation, HDFS init, demos (rules / learned / industrial)
tests/                  # 145 tests, ~96% coverage, no infra required
docs/                   # architecture, design decisions, runbook
```

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — data flow, topics, windows,
  state, and how the pieces connect.
- [`docs/design_decisions.md`](docs/design_decisions.md) — the honest trade-offs:
  Flink vs Spark Streaming, when Spark is redundant, and the HDFS-vs-S3 argument.
- [`docs/runbook.md`](docs/runbook.md) — operating the stack, tuning watermarks,
  and troubleshooting.

## Development

```bash
make test    # run the suite
make cov     # with coverage
make lint    # ruff
make fmt     # ruff format
```

## License

MIT — see [LICENSE](LICENSE).
