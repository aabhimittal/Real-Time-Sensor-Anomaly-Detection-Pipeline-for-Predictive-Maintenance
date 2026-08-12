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

## 7. The learned multivariate model: Mahalanobis vs. Isolation Forest

**Decision: add an unsupervised multivariate model, trained in Spark and scored in
Flink; use Mahalanobis distance as the default and offer Isolation Forest as an
alternative.**

The statistical detectors are all *univariate* — they judge one sensor stream at a
time. But some of the most valuable early-warning signals live in the
*relationships between* sensors: on a healthy machine vibration, temperature and
pressure all move together with load. A fault that makes one sensor drift out of
step — while each individual reading stays inside its normal range and the adaptive
baseline absorbs the slow ramp — is invisible to every univariate detector. That is
the gap the learned model fills.

Why this earns its place (and closes the batch/stream loop): fitting a model wants
a full columnar scan over history — a Spark batch job — and scoring wants
per-window state on the live stream — a Flink job. The model file (JSON in HDFS) is
the hand-off. This is the concrete realisation of the "hybrid workload" argument in
§2: the nightly job trains, the streaming job serves.

**Why Mahalanobis as the default, not Isolation Forest** — even though IForest is
the more famous name:

- The target anomaly is *conditional / contextual*: a point that is normal on every
  axis individually but sits **off the correlation ridge**. Mahalanobis distance,
  built on the covariance matrix, measures exactly this — distance from the joint
  distribution accounting for how the sensors normally co-vary.
- Isolation Forest excels at **global** outliers (extreme on several axes at once —
  e.g. a fully-developed bearing fault) but is weak on the just-off-the-ridge case:
  a point only slightly beyond the edge of one correlated axis does not isolate
  quickly. Empirically, on the `load_decoupling` fault IForest flagged **0** windows
  while Mahalanobis flagged **17/18** with a wide margin (see the git history / the
  `test_ml.py` and `test_learned_integration.py` suites).
- Mahalanobis also gives **free attribution**: the per-feature terms of the distance
  quadratic form (`d_i · (Σ⁻¹d)_i`) point at the sensor that broke the pattern, so
  the alert can name it. IForest needs a separate attribution method.

IForest is kept in `pipeline/ml.py` behind the same interface for the workloads it
*is* better at, selectable via `LearnedDetector.fit(..., model="iforest")`.

Both are implemented from scratch (no scikit) so the whole `pipeline/` library still
runs and unit-tests with only the standard library, and a trained model serialises
to plain JSON that a different runtime can reload.

**Honest limitations:** a single multivariate-Gaussian is unimodal — a machine with
several distinct healthy operating modes would need a mixture (or per-mode models).
The model is retrained nightly on recent history, so genuine long-term drift is
re-learned as "normal", which is usually what you want but will mask a very slow
degradation — the fixed envelopes (§6) are the backstop for that.

## 8. Hardening against real telemetry: what actually broke

Each guard below was added because the pipeline was *measured* failing on it, not
because it seemed prudent. The reproductions live in
`tests/test_industrial_edge_cases.py`.

**Non-finite values are a permanent failure, not a transient one.** A `NaN` folded
into a running sum cannot be undone by evicting it from the window, because the
sum itself is contaminated. The consequence is not a bad reading — it is a sensor
whose detector is blinded *for the life of the job*, silently. That asymmetry
(cheap to prevent, impossible to recover from, invisible when it happens) is why
non-finite values are rejected in three places: the guard, `RollingStats`, and the
EWMA detector.

**Gate before the detectors, not after the alert.** The first implementation
suppressed finished alerts, which is the obvious design and is wrong: the alerting
layer had already stamped its cool-down and persistence state, so a planned
shutdown's worth of *discarded* alerts blinded the pipeline to a genuine bearing
fault an hour later. Suppression must prevent the anomaly, not discard its output.

**Uncertainty fails open.** When the operating regime cannot be established we
alert anyway. The cost matrix is lopsided: an unnecessary page wastes a few
minutes, a suppressed real fault wastes a machine.

**Asymmetric confirmation.** Transitioning *into* a quiet state (suppressing) is
confirmed far faster than transitioning back to RUNNING (resuming), and a collapse
corroborated across two independent channels skips confirmation entirely. Every
second spent "confirming" a shutdown is a second of paging about a machine that is
visibly stopping. The corroboration requirement is what keeps this safe — a
pressure collapse *without* a vibration collapse is a seal failure, not a stop, and
is never suppressed.

**The startup exclusion is sized by the thermal time constant, not the mechanical
one.** Inrush vibration settles in seconds; a machine restarted from cold takes
minutes to return to running temperature, and for that whole period its
temperature legitimately sits below the learned baseline. A short exclusion covers
the mechanical transient and then pages about a machine that is merely warming up.

**Robust estimators need robust gates.** The prognostics slope uses Theil-Sen
precisely because degradation series are spike-contaminated — then the first
version gated it with an R² built from *squared* residuals, which handed the
outliers back their veto: the trend was recovered correctly and then thrown away.
The goodness measure has to tolerate the same contamination the estimator does.

### Known limitations

* Regime thresholds are per-fleet constants. A real deployment needs them per
  asset class (a fan and a hydraulic press have nothing in common), ideally
  learned from a commissioning run rather than configured.
* Duplicate detection is bounded-memory and therefore approximate: it catches the
  redelivery bursts that occur in practice, not an adversarial replay of very old
  offsets.
* Common-cause correlation groups by signature, so one physical event that
  manifests as several distinct signatures still yields several site-level alerts
  (better than one per asset, not yet one per incident).
* Prognostics assumes a locally linear degradation path. Wear that accelerates
  (crack propagation) will be under-predicted; the horizon check limits how far
  that error can propagate, but a physics-informed model would be better.

## 9. What this project intentionally does *not* do

- **No deep model / autoencoder.** The learned layer is a classical multivariate
  model on purpose — explainable, needs no labelled failures (scarce in practice),
  trains in seconds, and serialises to tiny JSON. An autoencoder would slot in
  behind the same `LearnedDetector` interface; the nightly Spark job is where it
  would train.
- **No exactly-once sink to a work-order system.** The alert topic is the
  integration seam; wiring PagerDuty/a CMMS is deployment-specific.
- **No multi-region / HA.** Single broker, single DataNode — this is a laptop-sized
  demonstration topology, called out as such in `docker-compose.yml`.
