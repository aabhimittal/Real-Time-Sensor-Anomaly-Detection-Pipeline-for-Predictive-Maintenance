"""Tests for the Kafka producer's dry-run path (no broker required)."""

from __future__ import annotations

import json

from data_generator.producer import StdoutProducer, run
from pipeline.schemas import SensorReading, SensorType


def test_stdout_producer_emits_parseable_records(capsys):
    p = StdoutProducer()
    reading = SensorReading("asset-001", SensorType.VIBRATION, 2.5, 1000)
    p.send(SensorType.VIBRATION.topic, key=reading.kafka_key, value=reading.to_json())
    out = capsys.readouterr().out.strip()
    record = json.loads(out)
    assert record["topic"] == "sensor.vibration"
    assert record["key"] == "asset-001"
    # value is itself a JSON-encoded SensorReading
    assert SensorReading.from_json(record["value"]).asset_id == "asset-001"
    assert p.sent == 1


def test_run_dry_run_produces_all_sensor_types(capsys):
    count = run(assets=2, duration_s=1, bootstrap="unused", speed=50.0, dry_run=True)
    assert count > 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    topics = {json.loads(line)["topic"] for line in lines}
    # All three per-sensor topics should have been produced to.
    assert topics == {st.topic for st in SensorType}


def test_run_dry_run_injects_fault(capsys):
    run(
        assets=1,
        duration_s=1,
        bootstrap="unused",
        inject="bearing_wear",
        inject_after_s=0,
        speed=50.0,
        dry_run=True,
    )
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    # At least one produced reading should carry the injected-fault marker in meta.
    faults = set()
    for line in lines:
        value = json.loads(line)["value"]
        faults.add(SensorReading.from_json(value).meta.get("fault"))
    assert "bearing_wear" in faults
