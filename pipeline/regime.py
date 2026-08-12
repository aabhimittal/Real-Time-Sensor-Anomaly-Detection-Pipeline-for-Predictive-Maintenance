"""Operating-regime detection: knowing whether the machine is even running.

Every detector in this pipeline implicitly assumes the asset is *operating*. That
assumption is wrong a large fraction of the time in a real plant - machines are
shut down overnight, idled between batches, and started up cold each morning - and
when it is wrong the pipeline is catastrophically noisy. A cleanly shut-down
machine reads vibration ~0, temperature drifting to ambient, pressure ~0: every one
of those is a huge deviation from the running baseline and a breach of the
operating envelope, so the un-gated pipeline pages an engineer to inspect a machine
whose only problem is that somebody turned it off. Alert fatigue from exactly this
failure mode is the most common reason condition-monitoring deployments get muted
and then abandoned.

So before asking "is this reading anomalous?" we ask "anomalous *for what state*?":

* ``OFF``      - not running. No condition alerts are meaningful.
* ``IDLE``     - turning but unloaded (spinning down, waiting for work).
* ``STARTUP``  - just transitioned to load. Inrush transients are *expected*, so
                 condition alerts are suppressed for a settling period.
* ``RUNNING``  - under normal load. The only state where condition alerts mean
                 something.

Two details that matter in practice and are easy to get wrong:

* **Hysteresis.** A machine hovering on a threshold would otherwise flap between
  states every window, and each flap re-triggers a STARTUP suppression window. We
  require a state to be observed for a minimum dwell before we accept the
  transition.
* **Regime transitions are output, not just control flow.** The transition stream
  is what utilisation/OEE reporting is built from ("this line ran 6.2 h of an 8 h
  shift"), so we emit it rather than discarding it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from pipeline.schemas import SensorType


class OperatingRegime(str, Enum):
    """Coarse operating state of one asset."""

    OFF = "off"
    IDLE = "idle"
    STARTUP = "startup"
    RUNNING = "running"
    UNKNOWN = "unknown"

    @property
    def alertable(self) -> bool:
        """Whether *condition* anomalies are meaningful in this state.

        OFF and IDLE deviations are expected (the machine is not doing the thing
        whose deviations we monitor), and STARTUP transients are expected by
        definition, so all three suppress.

        UNKNOWN deliberately **fails open**. When we cannot establish the operating
        state - an asset that does not report every sensor, or a job that has only
        just started - the safe direction is to alert anyway. Suppressing on
        uncertainty converts "we don't know" into silence, which is how a real
        fault goes unreported; the opposite error costs somebody a wasted look at a
        dashboard. Given the asymmetry, uncertainty must never be a reason to stay
        quiet.
        """
        return self in (OperatingRegime.RUNNING, OperatingRegime.UNKNOWN)


@dataclass
class RegimeThresholds:
    """Boundaries that separate the states, in native sensor units.

    Defaults are derived from the simulator's healthy operating point (vibration
    ~2.5 mm/s, pressure ~300 kPa under load) and are the kind of numbers that in a
    real deployment come from the asset's datasheet or from a commissioning run.
    """

    # Below this the shaft is effectively not turning.
    vibration_off: float = 0.5  # mm/s
    # Between off and this, it is turning but not loaded.
    vibration_running: float = 1.2  # mm/s
    # Process pressure below this means the machine is not doing work.
    pressure_loaded: float = 150.0  # kPa

    # How long a candidate state must persist before we accept a transition *into
    # a state where we resume alerting* (i.e. back to RUNNING). Generous, because
    # re-enabling alerts on a machine that is still stabilising causes noise.
    min_dwell_ms: int = 5_000
    # Dwell required to transition into a *quiet* state (OFF/IDLE). Deliberately
    # much shorter, because the cost matrix is asymmetric: every second we spend
    # confirming a shutdown is a second of spurious pages about a machine that is
    # visibly stopping, whereas being briefly over-eager to suppress costs at most
    # a short gap in monitoring of a machine that is winding down anyway. A
    # simultaneous collapse of vibration *and* pressure is also a very strong
    # signal - independent channels do not fall together by chance.
    stop_dwell_ms: int = 1_500
    # How long after reaching load we treat behaviour as startup transient.
    #
    # Sized by the *thermal* time constant, not the mechanical one. Inrush
    # vibration settles in seconds, but a machine restarted from cold takes
    # minutes to return to its running temperature, and for that whole period its
    # temperature legitimately sits below the baseline the detectors learned while
    # it was hot. A 30-second window covers the mechanical transient and then
    # spends the next several minutes paging about a machine that is simply still
    # warming up, so the exclusion has to be set by the slowest channel. Real
    # condition-monitoring installations use warm-up exclusion periods for exactly
    # this reason.
    startup_settle_ms: int = 180_000
    # Half-life of the per-reading smoother used for fast state tracking. Short
    # enough to follow a spin-down within seconds, long enough to ignore
    # individual noisy samples.
    smoothing_halflife_ms: int = 2_000


@dataclass(frozen=True)
class RegimeTransition:
    """An accepted state change - the unit of utilisation reporting."""

    asset_id: str
    previous: OperatingRegime
    current: OperatingRegime
    event_time_ms: int
    site: str = "site-unknown"

    def to_dict(self) -> dict:
        return {
            "asset_id": self.asset_id,
            "previous": self.previous.value,
            "current": self.current.value,
            "event_time_ms": self.event_time_ms,
            "site": self.site,
        }


def classify(
    vibration: float | None,
    pressure: float | None,
    thresholds: RegimeThresholds | None = None,
) -> OperatingRegime:
    """Instantaneous (stateless) classification from a window's mean values.

    Vibration answers "is the shaft turning?"; pressure answers "is it doing
    work?". Temperature is deliberately *not* used: it lags by minutes, so a
    just-stopped machine is still hot and would be misread as running.

    STARTUP is not returned here - it is a property of a *transition*, which only
    the stateful :class:`RegimeTracker` can see.
    """
    t = thresholds or RegimeThresholds()
    if vibration is None:
        return OperatingRegime.UNKNOWN

    if vibration < t.vibration_off:
        return OperatingRegime.OFF
    if vibration < t.vibration_running:
        return OperatingRegime.IDLE
    # Shaft is turning at speed; loaded only if the process is pressurised.
    if pressure is not None and pressure < t.pressure_loaded:
        return OperatingRegime.IDLE
    return OperatingRegime.RUNNING


@dataclass
class RegimeTracker:
    """Per-asset regime state machine with hysteresis and startup handling.

    Feed it each closed feature window via :meth:`observe`; it returns any accepted
    :class:`RegimeTransition`. Query :meth:`regime_of` / :meth:`should_alert` to
    gate condition alerting.
    """

    thresholds: RegimeThresholds = field(default_factory=RegimeThresholds)
    # asset_id -> accepted regime
    _state: dict[str, OperatingRegime] = field(default_factory=dict)
    # asset_id -> (candidate regime, first time it was observed)
    _candidate: dict[str, tuple[OperatingRegime, int]] = field(default_factory=dict)
    # asset_id -> event time at which the asset entered RUNNING (for startup settle)
    _running_since: dict[str, int] = field(default_factory=dict)
    # (asset_id, sensor_type) -> time-decayed smoothed value, for the fast path
    _smooth: dict[tuple, float] = field(default_factory=dict)
    _smooth_t: dict[tuple, int] = field(default_factory=dict)
    _raw: dict[tuple, float] = field(default_factory=dict)

    # -- queries ----------------------------------------------------------
    def regime_of(self, asset_id: str, now_ms: int | None = None) -> OperatingRegime:
        """Current accepted regime, resolving STARTUP from the settle window."""
        state = self._state.get(asset_id, OperatingRegime.UNKNOWN)
        if state is OperatingRegime.RUNNING and now_ms is not None:
            started = self._running_since.get(asset_id)
            if started is not None and now_ms - started < self.thresholds.startup_settle_ms:
                return OperatingRegime.STARTUP
        return state

    def should_alert(self, asset_id: str, now_ms: int | None = None) -> bool:
        """Whether condition alerts for this asset are currently meaningful."""
        return self.regime_of(asset_id, now_ms).alertable

    def suppression_reason(self, asset_id: str, now_ms: int | None = None) -> str | None:
        """Human-readable explanation for a suppressed alert, or None.

        Suppression must always be explainable - an operator who cannot find out
        *why* the system stayed quiet will stop trusting it.
        """
        regime = self.regime_of(asset_id, now_ms)
        if regime.alertable:
            return None
        return {
            OperatingRegime.OFF: "asset is shut down",
            OperatingRegime.IDLE: "asset is idling (turning but unloaded)",
            OperatingRegime.STARTUP: "asset is in startup settling period",
            OperatingRegime.UNKNOWN: "operating regime not yet established",
        }[regime]

    # -- state machine ----------------------------------------------------
    def observe_reading(self, reading) -> RegimeTransition | None:
        """Feed a single raw reading (the low-latency path).

        Waiting for a feature window to close before noticing a shutdown costs two
        windows of latency - detection plus hysteresis - and every one of those
        seconds is spent paging about a machine that is visibly stopping. Instead
        we keep a short exponential smoother per sensor and run the same state
        machine on every reading, so a spin-down is recognised in seconds.

        A time-decayed smoother is used rather than a fixed-N average because
        sensors report at very different rates; weighting by elapsed time keeps a
        10 Hz temperature channel and a 100 Hz vibration channel comparable.
        """
        key = (reading.asset_id, reading.sensor_type)
        self._raw[key] = reading.value
        prev = self._smooth.get(key)
        prev_t = self._smooth_t.get(key)
        if prev is None or prev_t is None:
            smoothed = reading.value
        else:
            dt = max(0, reading.event_time_ms - prev_t)
            # alpha = 1 - 2^(-dt/halflife): older values decay by half each halflife.
            alpha = 1.0 - 2.0 ** (-dt / max(1, self.thresholds.smoothing_halflife_ms))
            smoothed = prev + alpha * (reading.value - prev)
        self._smooth[key] = smoothed
        self._smooth_t[key] = reading.event_time_ms

        # Use whichever of the raw or smoothed value indicates *less* activity.
        # The smoother exists to stop noise from faking a state change, but it
        # cuts both ways: it also delays a genuine stop by several seconds, and
        # those are precisely the seconds in which the pipeline pages an engineer
        # about a machine that is visibly winding down. Taking the minimum makes
        # stop-detection immediate while a *restart* still has to wait for the
        # smoothed value to climb - hysteresis kept exactly where it is useful.
        vib = self._quiet_value(reading.asset_id, SensorType.VIBRATION)
        press = self._quiet_value(reading.asset_id, SensorType.PRESSURE)

        # Corroboration: two *independent* channels both say the machine is not
        # doing work - the shaft is below running speed and the process is
        # unpressurised. Noise cannot fake that agreement, so no confirmation
        # delay is needed. Requiring both is what keeps this safe: a machine
        # spinning normally with collapsed pressure fails the vibration half, so a
        # genuine seal failure is never mistaken for a shutdown and still has to
        # clear the normal dwell before anything is suppressed.
        corroborated_stop = (
            vib is not None
            and press is not None
            and vib < self.thresholds.vibration_running
            and press < self.thresholds.pressure_loaded
        )
        return self._advance(
            reading.asset_id,
            vib,
            press,
            reading.event_time_ms,
            reading.site,
            immediate=corroborated_stop,
        )

    def _quiet_value(self, asset_id: str, sensor_type: SensorType) -> float | None:
        raw = self._raw.get((asset_id, sensor_type))
        smoothed = self._smooth.get((asset_id, sensor_type))
        if raw is None:
            return smoothed
        if smoothed is None:
            return raw
        return min(raw, smoothed)

    def observe(
        self,
        asset_id: str,
        vibration: float | None,
        pressure: float | None,
        event_time_ms: int,
        site: str = "site-unknown",
    ) -> RegimeTransition | None:
        """Feed one window's aggregates (the batch / reporting path)."""
        return self._advance(asset_id, vibration, pressure, event_time_ms, site)

    def _advance(
        self,
        asset_id: str,
        vibration: float | None,
        pressure: float | None,
        event_time_ms: int,
        site: str = "site-unknown",
        immediate: bool = False,
    ) -> RegimeTransition | None:
        """The state machine both entry points share.

        A candidate state must hold for a dwell period before it is accepted,
        which stops a machine sitting on a threshold from flapping. The dwell is
        asymmetric - see :class:`RegimeThresholds`.
        """
        observed = classify(vibration, pressure, self.thresholds)
        current = self._state.get(asset_id)

        if current is None:
            # First observation establishes state immediately - there is nothing
            # to debounce against yet.
            #
            # Note we do NOT start a startup-settling period here even when the
            # asset is already RUNNING. Discovering a machine that is mid-operation
            # (because the job just started, or this asset only just appeared) is
            # not the same event as a machine spinning up from rest: there is no
            # inrush transient to wait out, and pretending otherwise would blind
            # the pipeline for the first 30 seconds after every deployment.
            self._state[asset_id] = observed
            return RegimeTransition(
                asset_id=asset_id,
                previous=OperatingRegime.UNKNOWN,
                current=observed,
                event_time_ms=event_time_ms,
                site=site,
            )

        if observed is current:
            self._candidate.pop(asset_id, None)
            return None

        # Asymmetric dwell: suppressing is cheap to get slightly wrong, resuming
        # alerts is not, so a shutdown is confirmed far faster than a restart. A
        # corroborated collapse across independent channels skips confirmation
        # entirely - waiting would only buy pages about a machine that has stopped.
        accept_now = immediate and not observed.alertable

        # Different from accepted state: start or continue the dwell timer.
        cand = self._candidate.get(asset_id)
        if not accept_now:
            if cand is None or cand[0] is not observed:
                self._candidate[asset_id] = (observed, event_time_ms)
                return None
            required = (
                self.thresholds.min_dwell_ms
                if observed.alertable
                else self.thresholds.stop_dwell_ms
            )
            if event_time_ms - cand[1] < required:
                return None  # not held long enough yet

        # Accept the transition.
        self._candidate.pop(asset_id, None)
        self._state[asset_id] = observed
        if observed is OperatingRegime.RUNNING:
            # Entering load starts the startup settling period.
            self._running_since[asset_id] = event_time_ms
        else:
            self._running_since.pop(asset_id, None)
        return RegimeTransition(
            asset_id=asset_id,
            previous=current,
            current=observed,
            event_time_ms=event_time_ms,
            site=site,
        )

    # -- reporting --------------------------------------------------------
    def utilisation(self, transitions: list[RegimeTransition], end_ms: int) -> dict[str, float]:
        """Fraction of time spent in each regime, from a transition log.

        This is the OEE/utilisation view the transition stream exists to feed.
        """
        if not transitions:
            return {}
        ordered = sorted(transitions, key=lambda t: t.event_time_ms)
        spans: dict[str, float] = {}
        for i, tr in enumerate(ordered):
            stop = ordered[i + 1].event_time_ms if i + 1 < len(ordered) else end_ms
            span = max(0, stop - tr.event_time_ms)
            spans[tr.current.value] = spans.get(tr.current.value, 0.0) + span
        total = sum(spans.values())
        if total <= 0:
            return {}
        return {k: round(v / total, 6) for k, v in sorted(spans.items())}


def means_from_feature_vector(fv) -> dict[str, float]:
    """Pull each sensor's window mean out of a :class:`FeatureVector`.

    Lets the streaming path classify the same windows it scores, without either
    side hard-coding the feature layout.
    """
    lookup = dict(zip(fv.names, fv.values))
    return {st.value: lookup.get(f"{st.value}_mean") for st in SensorType}


def regime_from_feature_vector(fv, thresholds: RegimeThresholds | None = None) -> OperatingRegime:
    """Classify directly from a :class:`pipeline.features.FeatureVector`."""
    means = means_from_feature_vector(fv)
    return classify(
        means.get(SensorType.VIBRATION.value),
        means.get(SensorType.PRESSURE.value),
        thresholds,
    )
