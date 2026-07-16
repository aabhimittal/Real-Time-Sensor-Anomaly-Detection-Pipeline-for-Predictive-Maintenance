"""Shared library for the sensor anomaly-detection pipeline.

This package holds the pure-Python domain logic that is reused across every
runtime in the platform:

* ``schemas``   - the wire contracts (sensor readings, anomalies, alerts).
* ``sensors``   - a physically-plausible sensor simulator with fault injection.
* ``detection`` - the streaming/batch anomaly-detection algorithms.
* ``alerting``  - turning raw anomalies into de-duplicated maintenance alerts.

Keeping this logic framework-agnostic means the exact same detection code runs
inside the Flink streaming job, the Spark batch jobs, and the unit-test suite.
That is deliberate: the streaming path and the nightly batch path must agree on
what "anomalous" means, otherwise backfills would disagree with live alerts.
"""

from __future__ import annotations

__version__ = "1.0.0"

from pipeline.schemas import (  # noqa: F401
    Anomaly,
    AnomalySeverity,
    MaintenanceAlert,
    SensorReading,
    SensorType,
)

__all__ = [
    "Anomaly",
    "AnomalySeverity",
    "MaintenanceAlert",
    "SensorReading",
    "SensorType",
    "__version__",
]
