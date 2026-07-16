#!/usr/bin/env bash
# Create the Kafka topics with the partitioning + retention/compaction policies
# declared in config/kafka/topics.yml.
#
# We keep the policy in YAML for humans but apply it with plain kafka-topics
# calls so there is no extra tooling dependency. Retention values are duplicated
# here from topics.yml; keep them in sync (a CI check could enforce this).
#
#   ./scripts/create_topics.sh            # against docker-compose Kafka
#   BOOTSTRAP=broker:9092 ./scripts/create_topics.sh
set -euo pipefail

BOOTSTRAP="${BOOTSTRAP:-localhost:9092}"
KT="${KAFKA_TOPICS_BIN:-docker compose exec -T kafka kafka-topics}"

create() {
  local name="$1" partitions="$2"; shift 2
  echo ">> creating topic ${name} (partitions=${partitions})"
  # shellcheck disable=SC2086
  $KT --bootstrap-server "${BOOTSTRAP}" --create --if-not-exists \
      --topic "${name}" --partitions "${partitions}" --replication-factor 1 "$@"
}

# sensor.vibration: high-rate, short retention, hard byte cap.
create sensor.vibration 6 \
  --config retention.ms=21600000 \
  --config retention.bytes=5368709120 \
  --config cleanup.policy=delete \
  --config segment.ms=3600000

create sensor.temperature 2 \
  --config retention.ms=43200000 \
  --config cleanup.policy=delete

create sensor.pressure 3 \
  --config retention.ms=43200000 \
  --config cleanup.policy=delete

create sensor.anomalies 3 \
  --config retention.ms=259200000 \
  --config cleanup.policy=delete

# maintenance.alerts: compacted so the latest state per (asset, fault) is kept.
create maintenance.alerts 3 \
  --config cleanup.policy=compact \
  --config min.cleanable.dirty.ratio=0.1 \
  --config segment.ms=3600000

echo ">> topics:"
# shellcheck disable=SC2086
$KT --bootstrap-server "${BOOTSTRAP}" --list
