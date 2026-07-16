"""Physically-plausible industrial sensor simulator with fault injection.

This is the data source for the whole demo. Instead of replaying a static CSV it
generates a live signal per asset so you can *watch* a fault develop and see the
pipeline page on it. Each sensor produces:

* a baseline governed by its own physics (a mean, a daily thermal cycle, noise);
* correlated behaviour - injecting a "bearing_wear" fault simultaneously drives
  vibration *and* temperature up, which is what makes the CEP layer light up;
* a gradual degradation ramp, because real machines rarely fail instantaneously.

The simulator is deterministic given a seed so tests are reproducible.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass, field

from pipeline.schemas import SensorReading, SensorType

# Nominal operating point and noise for each sensor type. These are rough but
# realistic values for a mid-size industrial motor/pump.
SENSOR_PROFILE = {
    SensorType.VIBRATION: {"mean": 2.5, "noise": 0.3, "rate_hz": 100},  # mm/s
    SensorType.TEMPERATURE: {"mean": 65.0, "noise": 0.8, "rate_hz": 10},  # degC
    SensorType.PRESSURE: {"mean": 300.0, "noise": 4.0, "rate_hz": 20},  # kPa
}

# How a given fault perturbs each sensor's mean, as a multiplicative factor
# applied at full fault severity. A factor of 1.0 means "unaffected".
FAULT_EFFECT = {
    "bearing_wear": {SensorType.VIBRATION: 3.2, SensorType.TEMPERATURE: 1.4},
    "seal_leak": {SensorType.PRESSURE: 0.75, SensorType.TEMPERATURE: 1.15},
    "imbalance": {SensorType.VIBRATION: 2.4, SensorType.PRESSURE: 1.1},
}

# Shared "load" latent: a healthy machine's sensors do not vary independently -
# they all rise and fall together as mechanical load changes. Each sensor has a
# sensitivity to this common driver, which creates the *correlation structure* the
# multivariate learned model (pipeline/ml.py) learns. The univariate detectors are
# blind to it, which is exactly why the load_decoupling fault needs the ML layer.
LOAD_SENSITIVITY = {
    SensorType.VIBRATION: 1.6,
    SensorType.TEMPERATURE: 0.6,
    SensorType.PRESSURE: 1.0,
}
_LOAD_AMPLITUDE = 0.08  # ±8% swing in the common load driver
_LOAD_PERIOD_MS = 45_000  # load cycles roughly every 45s

# Additive fault offsets applied AFTER load scaling and NOT scaled by load, in the
# sensor's native units. This models a sensor/component *decoupling* from the load:
# vibration climbs to the top of its normal band while temperature and pressure
# stay load-consistent. Every individual reading stays inside its operating
# envelope and the adaptive baseline absorbs the slow ramp - so only a model of the
# joint distribution can see that the sensors have fallen out of step.
FAULT_ADDITIVE = {
    "load_decoupling": {SensorType.VIBRATION: 0.9},  # mm/s, keeps vib < 4.5 envelope
}


def _known_fault(kind: str) -> bool:
    return kind in FAULT_EFFECT or kind in FAULT_ADDITIVE


@dataclass
class FaultState:
    """A fault ramping in on one asset over time."""

    kind: str
    start_ms: int
    ramp_ms: int  # time to reach full severity

    def severity(self, t_ms: int) -> float:
        """Fraction in [0, 1] of how far the fault has progressed at time t."""
        if t_ms < self.start_ms:
            return 0.0
        if self.ramp_ms <= 0:
            return 1.0
        return min(1.0, (t_ms - self.start_ms) / self.ramp_ms)


@dataclass
class Asset:
    """One piece of equipment carrying all three sensor types."""

    asset_id: str
    site: str = "site-a"
    fault: FaultState | None = None
    _rng: random.Random = field(default_factory=random.Random)

    def __post_init__(self) -> None:
        # Per-asset load phase, derived deterministically from the id so it is
        # stable without consuming the value RNG (keeps streams reproducible).
        h = sum(ord(c) for c in self.asset_id)
        self._load_phase = (h % 360) / 360.0 * 2 * math.pi

    def seed(self, s: int) -> Asset:
        self._rng = random.Random(s)
        return self

    def inject_fault(self, kind: str, start_ms: int, ramp_ms: int = 120_000) -> None:
        if not _known_fault(kind):
            raise ValueError(f"unknown fault kind: {kind}")
        self.fault = FaultState(kind=kind, start_ms=start_ms, ramp_ms=ramp_ms)

    def _thermal_cycle(self, t_ms: int) -> float:
        """A slow ±1.5°C daily cycle so the baseline is not perfectly flat -
        this is what forces the detector to track drift rather than a constant."""
        phase = (t_ms % 86_400_000) / 86_400_000 * 2 * math.pi
        return 1.5 * math.sin(phase)

    def _load(self, t_ms: int) -> float:
        """The shared load driver at time ``t``: ~1.0, swinging by ±amplitude."""
        phase = (t_ms % _LOAD_PERIOD_MS) / _LOAD_PERIOD_MS * 2 * math.pi + self._load_phase
        return 1.0 + _LOAD_AMPLITUDE * math.sin(phase)

    def sample(self, sensor_type: SensorType, t_ms: int) -> SensorReading:
        profile = SENSOR_PROFILE[sensor_type]
        mean = profile["mean"]

        # Common load driver: correlates the sensors on a healthy machine.
        load = self._load(t_ms)
        mean = mean * (1.0 + LOAD_SENSITIVITY[sensor_type] * (load - 1.0))

        if self.fault is not None:
            sev = self.fault.severity(t_ms)
            # Multiplicative faults (bearing_wear, seal_leak, imbalance).
            factor = FAULT_EFFECT.get(self.fault.kind, {}).get(sensor_type, 1.0)
            mean = mean * (1.0 + (factor - 1.0) * sev)
            # Additive, load-independent faults (load_decoupling): the sensor
            # leaves its normal relationship with the shared load driver.
            offset = FAULT_ADDITIVE.get(self.fault.kind, {}).get(sensor_type, 0.0)
            mean = mean + offset * sev

        if sensor_type is SensorType.TEMPERATURE:
            mean += self._thermal_cycle(t_ms)

        value = self._rng.gauss(mean, profile["noise"])
        return SensorReading(
            asset_id=self.asset_id,
            sensor_type=sensor_type,
            value=round(value, 4),
            event_time_ms=t_ms,
            site=self.site,
            meta={"fault": self.fault.kind if self.fault else "none"},
        )


class Fleet:
    """A collection of assets, used to drive the producer.

    ``stream`` yields readings in event-time order across all assets/sensors,
    which is convenient for offline generation (backfill fixtures, tests). The
    live Kafka producer uses :meth:`sample_at` for wall-clock pacing instead.
    """

    def __init__(self, assets: list[Asset]) -> None:
        self.assets = assets

    @classmethod
    def default(cls, n_assets: int = 3, site: str = "site-a", seed: int = 7) -> Fleet:
        rng = random.Random(seed)
        assets = [
            Asset(asset_id=f"asset-{i:03d}", site=site).seed(rng.randint(0, 1_000_000))
            for i in range(n_assets)
        ]
        return cls(assets)

    def sample_at(self, t_ms: int) -> list[SensorReading]:
        """One reading per (asset, sensor) at time ``t_ms``.

        Higher-rate sensors are meant to be sampled more often by the caller; this
        helper produces a single tick and lets the producer control cadence.
        """
        out: list[SensorReading] = []
        for asset in self.assets:
            for sensor_type in SensorType:
                out.append(asset.sample(sensor_type, t_ms))
        return out

    def stream(
        self,
        start_ms: int,
        duration_ms: int,
        step_ms: int = 100,
    ) -> Iterator[SensorReading]:
        """Deterministic event-time stream, useful for fixtures and tests."""
        t = start_ms
        end = start_ms + duration_ms
        while t < end:
            yield from self.sample_at(t)
            t += step_ms
