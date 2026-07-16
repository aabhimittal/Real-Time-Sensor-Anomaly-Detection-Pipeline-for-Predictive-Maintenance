#!/usr/bin/env bash
# Create the HDFS directory layout the pipeline expects.
#
# Layout:
#   /data/sensors/raw       <- durable landing zone (Parquet, partitioned by dt)
#   /data/sensors/curated   <- backfill output, data-quality reports
#   /data/models            <- nightly-retrained baseline models
#   /flink/checkpoints      <- Flink state backend checkpoints
set -euo pipefail

HDFS="${HDFS:-docker compose exec -T namenode hdfs}"

echo ">> creating HDFS directories"
$HDFS dfs -mkdir -p /data/sensors/raw
$HDFS dfs -mkdir -p /data/sensors/curated
$HDFS dfs -mkdir -p /data/models
$HDFS dfs -mkdir -p /flink/checkpoints
$HDFS dfs -chmod -R 777 /data /flink

echo ">> HDFS layout:"
$HDFS dfs -ls -R /data
