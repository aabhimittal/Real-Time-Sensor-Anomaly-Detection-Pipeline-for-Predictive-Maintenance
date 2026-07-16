"""Kafka producer that streams simulated sensor telemetry into the pipeline.

This is the front door of the whole system. It drives the :mod:`pipeline.sensors`
simulator in wall-clock time and publishes each reading to the per-sensor Kafka
topic, keyed by ``asset_id`` so an asset's readings stay ordered on one partition.

Why per-type topics matter: vibration is emitted at ~100 Hz while temperature is
~10 Hz. Interleaving them on one topic would let the vibration firehose dominate
partition throughput and add latency to the slow streams. Separate topics (each
with its own partition count and retention) isolate them - the "different
conveyor belts for different flights" model from the README.

Run:
    python -m data_generator.producer --assets 3 --duration 300 --inject bearing_wear
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from pipeline import config as cfg
from pipeline.schemas import SensorType, now_ms
from pipeline.sensors import Fleet

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("producer")

# Per-sensor emission cadence (ms between samples). Mirrors SENSOR_PROFILE rates
# but down-sampled so a laptop demo does not melt; the *ratio* is what matters.
CADENCE_MS = {
    SensorType.VIBRATION: 10,  # ~100 Hz
    SensorType.TEMPERATURE: 100,  # ~10 Hz
    SensorType.PRESSURE: 50,  # ~20 Hz
}


def _make_producer(bootstrap: str):
    """Construct a KafkaProducer, or fall back to a stdout stub.

    We import ``kafka-python`` lazily so the module can be imported (and unit
    tested) without the dependency installed. ``--dry-run`` uses the stub, which
    is also what CI exercises - no broker required.
    """
    try:
        from kafka import KafkaProducer  # type: ignore
    except ImportError:  # pragma: no cover - exercised only without the dep
        log.warning("kafka-python not installed; use --dry-run to print instead")
        raise

    return KafkaProducer(
        bootstrap_servers=bootstrap,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: v.encode("utf-8"),
        acks="all",  # durability over throughput for a demo
        linger_ms=20,  # small batching window
        retries=5,
    )


class StdoutProducer:
    """A drop-in stub matching the tiny slice of the KafkaProducer API we use."""

    def __init__(self) -> None:
        self.sent = 0

    def send(self, topic: str, key=None, value=None) -> None:
        self.sent += 1
        print(json.dumps({"topic": topic, "key": key, "value": value}))

    def flush(self) -> None:  # pragma: no cover - trivial
        sys.stdout.flush()

    def close(self) -> None:  # pragma: no cover - trivial
        self.flush()


def run(
    assets: int,
    duration_s: int,
    bootstrap: str,
    inject: str | None = None,
    inject_asset: str = "asset-000",
    inject_after_s: int = 30,
    speed: float = 1.0,
    dry_run: bool = False,
) -> int:
    """Stream telemetry for ``duration_s`` seconds.

    ``inject`` optionally schedules a fault (e.g. ``bearing_wear``) on one asset
    partway through, so you can watch the pipeline detect and page on it live.
    ``speed`` compresses wall-clock time for faster demos (2.0 = twice as fast).
    Returns the number of records produced.
    """
    fleet = Fleet.default(n_assets=assets)
    if inject:
        target = next((a for a in fleet.assets if a.asset_id == inject_asset), fleet.assets[0])
        start_ms = now_ms() + int(inject_after_s * 1000)
        target.inject_fault(inject, start_ms=start_ms, ramp_ms=60_000)
        log.info("scheduled fault %s on %s in %ss", inject, target.asset_id, inject_after_s)

    producer = StdoutProducer() if dry_run else _make_producer(bootstrap)
    cfg.Topics()
    log.info(
        "producing to %s (assets=%d, duration=%ds, dry_run=%s)",
        bootstrap,
        assets,
        duration_s,
        dry_run,
    )

    # Per-(asset, sensor) next-emit schedule.
    next_emit = {(a.asset_id, st): 0 for a in fleet.assets for st in SensorType}
    count = 0
    wall_start = time.time()
    try:
        while (time.time() - wall_start) * speed < duration_s:
            t_ms = now_ms()
            for asset in fleet.assets:
                for st in SensorType:
                    key = (asset.asset_id, st)
                    if t_ms < next_emit[key]:
                        continue
                    reading = asset.sample(st, t_ms)
                    producer.send(st.topic, key=reading.kafka_key, value=reading.to_json())
                    next_emit[key] = t_ms + int(CADENCE_MS[st] / speed)
                    count += 1
            if count % 5000 == 0 and count:
                producer.flush()
                log.info("produced %d records", count)
            time.sleep(0.005 / speed)
    except KeyboardInterrupt:  # pragma: no cover
        log.info("interrupted")
    finally:
        producer.flush()
        producer.close()
    log.info("done: produced %d records", count)
    return count


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Simulated sensor -> Kafka producer")
    p.add_argument("--assets", type=int, default=3)
    p.add_argument("--duration", type=int, default=300, help="seconds")
    p.add_argument("--bootstrap", default=cfg.load().kafka_bootstrap)
    p.add_argument(
        "--inject", choices=["bearing_wear", "seal_leak", "imbalance", "load_decoupling"]
    )
    p.add_argument("--inject-asset", default="asset-000")
    p.add_argument("--inject-after", type=int, default=30, help="seconds")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true", help="print to stdout, no Kafka")
    args = p.parse_args(argv)

    run(
        assets=args.assets,
        duration_s=args.duration,
        bootstrap=args.bootstrap,
        inject=args.inject,
        inject_asset=args.inject_asset,
        inject_after_s=args.inject_after,
        speed=args.speed,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
