# Runbook

Operating, tuning, and troubleshooting the pipeline.

## Bring-up

```bash
make up       # start Kafka, Zookeeper, Flink (JM+TM), Spark (master+worker), HDFS (NN+DN)
make setup    # create topics with retention/compaction + HDFS directory layout
```

Wait for health checks to go green (`docker compose ps`). Kafka's healthcheck
lists topics; the NameNode UI at http://localhost:9870 should show one live
DataNode.

## Run the streaming job

```bash
make flink-submit
```

Then produce telemetry (optionally injecting a fault):

```bash
make produce INJECT=bearing_wear ASSETS=3 DURATION=300
# faults: bearing_wear | seal_leak | imbalance
```

Consume alerts:

```bash
docker compose exec kafka kafka-console-consumer \
  --bootstrap-server localhost:9092 --topic maintenance.alerts --from-beginning
```

## Batch jobs

```bash
make spark-retrain   # robust baselines -> /data/models
make spark-train     # multivariate anomaly model -> /data/models/anomaly_model.json
make spark-audit     # data-quality report -> /data/sensors/curated/data_quality
# backfill a date range:
docker compose exec spark spark-submit /opt/jobs/spark_jobs/backfill.py \
  --start 2026-06-01 --end 2026-07-01
```

Schedule the batch jobs with cron/Airflow in production (nightly retrain + model
train, weekly audit). After `spark-train` writes a new model, restart the Flink job
(or wait for its next start) to pick it up — it loads the model on startup. If no
model file exists yet, the streaming job runs with the statistical detectors alone.

## Tuning

### Watermark (`WATERMARK_SECONDS`, default 10)

The single most important streaming knob. It is the bounded lateness Flink will
tolerate before closing a window.

- **Alerts arriving late / windows firing slowly** → lower it (but watch for
  dropped late data).
- **Valid late readings being dropped** (sensor reconnects and its backlog is
  ignored) → raise it (but alert latency grows).

Check dropped-late-data via Flink's numLateRecordsDropped metric on the dashboard.

### Detection sensitivity

| Env var | Default | Effect |
|---------|--------:|--------|
| `ZSCORE_WINDOW` | 120 | Rolling baseline length. Longer = smoother baseline, slower to adapt. |
| `ZSCORE_THRESHOLD` | 4.0 | σ to flag. Lower = more sensitive, more noise. |
| `EWMA_ALPHA` | 0.05 | EWMA reactivity. Higher = faster, twitchier. |
| `WINDOW_SECONDS` | 60 | CEP correlation window. |

Keep these identical between the streaming job and the Spark jobs (they read the
same `pipeline/config.py`) or backfills will diverge from live.

### Alerting policy

Edit `AlertPolicy` (`pipeline/alerting.py`):

- `persist_count` — how many consecutive single-sensor anomalies before paging.
- `cooldown_ms` — de-dup suppression window.
- `correlation_window_ms` — how close in event-time multi-sensor anomalies must be.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| No alerts despite injected fault | Fault still ramping; baseline not warmed up | Wait past `inject-after` + ramp; ensure `ZSCORE_WINDOW` readings have flowed. |
| No alerts, asset looks healthy | Regime gating — asset classified OFF/IDLE/STARTUP | Check `RegimeTracker.suppression_reason(asset_id)`; it always explains the silence. Verify the vibration/pressure thresholds match this asset class. |
| Alerts silent for minutes after a restart | Startup warm-up exclusion (`startup_settle_ms`, default 3 min) | Expected. Shorten only if the asset has little thermal mass. |
| High `reject_rate` in integrity stats | Bad sensor, dead RTC, or a producer replaying | Inspect the per-reason counts: `non_finite` = failing transducer; `future_skew`/`stale_skew` = clock; `duplicate` = producer retries; `too_late` = raise `WATERMARK_SECONDS`. |
| Dropout alerts for an asset that's off | Regime not wired into the liveness check | Pass `regime_of=` to `LivenessTracker.alerts()`; planned downtime must not page. |
| No prognostics output | Trend too weak, too short, or beyond horizon | By design — it refuses rather than fabricate a date. Check `min_points`, `min_trend_quality`, `horizon_ms`. |
| Flood of INFO alerts | Threshold too low or persistence too short | Raise `ZSCORE_THRESHOLD` / `persist_count`. |
| Kafka `LEADER_NOT_AVAILABLE` | Topics not created | `make topics`. |
| Flink checkpoint failures | HDFS not reachable | Check NameNode UI; `make init-hdfs`. |
| Spark job reads 0 rows | No raw data archived yet | Ensure the Flink job's HDFS file sink has rolled a part file (128 MiB or on checkpoint). |
| Disk filling up | Retention not applied | Re-run `scripts/create_topics.sh`; verify with `kafka-topics --describe`. |

## Health checks

- Kafka: `docker compose exec kafka kafka-topics --bootstrap-server localhost:9092 --describe`
- HDFS: http://localhost:9870 (NameNode) — DataNodes live, capacity used
- Flink: http://localhost:8081 — job running, no restarts, watermarks advancing
- Spark: http://localhost:8080 — worker registered

## Shutdown

```bash
make down            # stop containers (volumes persist)
docker compose down -v   # also wipe HDFS/Kafka volumes
```
