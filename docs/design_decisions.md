# Design decisions & trade-offs

This project deliberately uses four heavyweight technologies. This document is the
honest accounting of *why* — including the cases where a technology is arguably
redundant. A portfolio project that can't articulate its own trade-offs isn't
worth much; the goal here is to show judgement, not just wiring.

## 1. Flink vs. Spark Structured Streaming

**Decision: Flink for the streaming path.**

Spark Structured Streaming is micro-batch at heart; its event-time support is real
but its watermark/late-data story and per-key state management are less expressive
than Flink's. The core value proposition of this pipeline is **correct handling of
late, out-of-order sensor data** — a sensor drops offline for 30s and then dumps a
backlog. Flink's true event-time engine with bounded-out-of-orderness watermarks
handles that natively, and its keyed state + CEP library map directly onto
"per-asset baseline" and "multi-sensor fault signature".

**When this would flip:** if the latency budget were minutes rather than seconds
and the team already ran Spark, Structured Streaming would be the pragmatic choice
and would collapse two engines into one. The Flink choice is justified by the
sub-second, event-time-correct requirement — not by dogma.

## 2. Is Spark redundant with Flink?

**Partially — and we say so.**

If the only workload were streaming, **Flink alone would be sufficient** and Spark
would be dead weight. Spark earns its place *only* because there are genuine batch
workloads that are a poor fit for a streaming engine:

- **Nightly baseline retrain** — a full scan over months of columnar history to
  recompute robust per-asset baselines. Spark's Catalyst optimizer, columnar
  Parquet reads, and out-of-core shuffle are purpose-built for this; doing it in
  Flink would be fighting the tool.
- **Backfill / replay** — re-running a new algorithm version over historical data.
  Naturally bounded, parallel, and one-shot.
- **Data-quality audits** — weekly aggregate scans.

This is the textbook **hybrid (Lambda-ish) workload** where a streaming engine and
a batch engine coexist because they're each doing what they're best at. We keep
them consistent by sharing the detection library (see below), which sidesteps the
classic Lambda-architecture complaint that the two paths drift apart.

**Mitigation for "two codebases":** the number-one criticism of Lambda
architectures is maintaining stream and batch logic twice. We don't — the
detection/alerting logic is a single `pipeline/` library imported by both, and a
test (`test_backfill_replay_matches_live_logic`) enforces byte-for-byte parity.

## 3. HDFS: the controversial choice

**Decision: include HDFS, but be clear-eyed that it's the weakest link for a
greenfield 2024 build.**

Hard truth: for a new cloud project, **cloud object storage (S3/GCS) has largely
replaced HDFS.** Decoupled storage/compute, infinite scaling, and lower ops burden
win in almost every greenfield case.

**Why include it anyway:**
- On-prem / air-gapped industrial environments (factories, utilities) frequently
  *do* still run HDFS, and predictive-maintenance customers skew industrial.
- It demonstrates understanding of distributed-filesystem fundamentals — block
  replication, the NameNode/DataNode split, data locality — which still underpins
  how the cloud engines think about partitioning.

**The recommended evolution (and what a real deployment should do):** keep
**Hadoop/YARN as the compute/resource layer** but move **storage to S3/GCS** via
the S3A connector. Spark reads `s3a://…` exactly as it reads `hdfs://…`; only the
`HDFS_NAMENODE` / path config changes. This shows you know the ecosystem evolved
past co-located storage. The config in `pipeline/config.py` is written so swapping
the storage URI is a one-line change.

## 4. JSON on the wire (not Avro/Protobuf + schema registry)

**Decision: JSON, for now.**

For a portfolio-scale system JSON keeps the barrier to entry near zero — every
runtime (Python producer, PyFlink, PySpark) parses it with no schema registry to
stand up. The cost is no schema enforcement and larger payloads.

**When this would flip:** at real sensor volumes (1 kHz × thousands of assets), the
bandwidth and the lack of schema evolution guarantees would justify Avro +
Confluent Schema Registry. The `pipeline/schemas.py` contracts are centralized
precisely so this swap touches one module.

## 5. One detection library, three runtimes

**Decision: detection/alerting logic is framework-agnostic pure Python.**

This is the keystone decision. By keeping the logic out of the Flink job and out of
the Spark jobs, the *same* code decides what is anomalous everywhere:

- Correctness: backfills can't disagree with live alerts (enforced by tests).
- Testability: the whole detection stack is unit-tested in milliseconds with no
  cluster.
- Portability: if Flink were swapped for another engine, the logic moves untouched.

The trade-off is a thin adapter layer in each runtime (deserialize → call library →
serialize), which is a small price for the guarantees.

## 6. Adaptive + fixed detectors, not either/or

**Decision: run a rolling z-score, an EWMA chart, *and* a fixed operating
envelope simultaneously.**

Adaptive detectors have a blind spot: a *slowly-ramping* fault is absorbed into the
moving baseline, so a machine that settles into a degraded-but-stable regime looks
"normal" again. Fixed envelopes (ISO 10816-style) have the opposite blind spot —
they miss subtle relative changes but reliably catch absolute limit breaches. Real
condition-monitoring uses both; so do we. `test_threshold_detector_catches_sustained_fault`
demonstrates the adaptive blind spot the envelope covers.

## 7. What this project intentionally does *not* do

- **No ML model server.** The detectors are statistical/rule-based on purpose —
  they're explainable, need no labelled failure data (which is scarce in practice),
  and are what most production PdM starts with. A learned model (Isolation Forest,
  autoencoder) would slot into `pipeline/detection.py` behind the same interface;
  the nightly Spark job is the natural place to train it.
- **No exactly-once sink to a work-order system.** The alert topic is the
  integration seam; wiring PagerDuty/a CMMS is deployment-specific.
- **No multi-region / HA.** Single broker, single DataNode — this is a laptop-sized
  demonstration topology, called out as such in `docker-compose.yml`.
