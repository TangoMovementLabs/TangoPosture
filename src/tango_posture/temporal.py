"""Timestamp-driven filtering and hysteresis delegated to MovementCore Stage 9A."""

from __future__ import annotations

import math

from movement_core.temporal import TemporalConfig, TemporalEvaluator, TemporalThreshold

from .config import Config
from .domain import DeviationEvent

_DEFAULT_MAX_EVENTS = 100_000


class Evaluator:
    """Backwards-compatible Community temporal evaluator backed by ``TemporalEvaluator``."""

    def __init__(
        self,
        metric: str,
        baseline: float,
        cfg: Config,
        *,
        bounds: tuple[float, float] | None = None,
        max_events: int = _DEFAULT_MAX_EVENTS,
    ) -> None:
        self.metric, self.baseline, self.cfg = metric, baseline, cfg
        if bounds is not None and (
            not all(math.isfinite(value) for value in bounds) or bounds[0] > bounds[1]
        ):
            raise ValueError("Approved range limits must be finite and ordered")
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be an integer >= 1")
        self.bounds = bounds
        self.max_events = max_events
        self.threshold = getattr(cfg, metric) if bounds is None else None
        core_threshold = (
            TemporalThreshold(entry=self.threshold.entry, clear=self.threshold.clear)
            if self.threshold is not None
            else None
        )
        core_config = TemporalConfig(
            smoothing_seconds=cfg.smoothing,
            max_gap_seconds=cfg.max_gap,
            entry_duration_seconds=cfg.entry_duration,
            clear_duration_seconds=cfg.clear_duration,
            max_events=max_events,
        )
        # Preserve legacy wrapping parity: only threshold mode on angular metrics wraps angles;
        # range/bounds mode receives unwrapped values from measure_targets.
        self._core = TemporalEvaluator(
            metric,
            baseline=baseline,
            config=core_config,
            threshold=core_threshold,
            bounds=bounds,
            angular=(bounds is None and metric != "head_forward"),
            signed_positive_only=(bounds is None and metric == "head_forward"),
        )
        self.smoothed: float | None = None
        self.last_valid: float | None = None
        self.last_timestamp: float | None = None
        self.pending: float | None = None
        self.clearing: float | None = None
        self.event: DeviationEvent | None = None
        self.events: list[DeviationEvent] = []
        self.pending_peak = 0.0

    def close(self, reason: str, reset_filter: bool = False) -> None:
        self._core.close(reason, reset_filter=reset_filter)
        if self.event is not None:
            self.event.end = self.last_valid
            self.event.end_reason = reason
            self.event = None
        self.pending = self.clearing = None
        self.pending_peak = 0.0
        if reset_filter:
            self.smoothed = self.last_valid = None

    def update(self, timestamp: float, raw: float | None) -> dict:
        if (
            isinstance(timestamp, bool)
            or not math.isfinite(timestamp)
            or (self.last_timestamp is not None and timestamp <= self.last_timestamp)
        ):
            raise ValueError("Observation timestamps must be finite and strictly increasing")
        core_raw = (
            None
            if (raw is None or isinstance(raw, bool) or not math.isfinite(raw))
            else float(raw)
        )
        sample = self._core.update(timestamp, core_raw)
        self.last_timestamp = self._core.last_timestamp

        if sample.gap_reset:
            if self.event is not None:
                self.event.end = self.last_valid
                self.event.end_reason = "tracking_lost"
                self.event = None
            self.pending = self.clearing = None
            self.pending_peak = 0.0
            self.last_valid = None

        if sample.raw is None:
            if self.event is not None:
                self.event.end = self.last_valid
                self.event.end_reason = "tracking_lost"
                self.event = None
            self.pending = self.clearing = None
            self.pending_peak = 0.0
            self.smoothed = self._core.smoothed
            return {"raw": None, "smoothed": None, "delta": None, "state": "UNKNOWN"}

        self.smoothed = sample.smoothed
        self.last_valid = timestamp
        assert sample.delta is not None
        if self.bounds is not None:
            magnitude = abs(sample.delta)
            clearing_now = magnitude == 0.0
        else:
            assert self.threshold is not None
            magnitude = sample.delta if self.metric == "head_forward" else abs(sample.delta)
            clearing_now = magnitude < self.threshold.clear

        core_active = self._core.active_event
        if self.event is not None:
            if core_active is None:
                closed = self._core.events[-1]
                self.event.peak_deviation = closed.peak_deviation
                self.event.end = closed.end_timestamp
                self.event.end_reason = closed.end_reason
                self.event = None
                self.pending = None
                self.clearing = None
                self.pending_peak = 0.0
            else:
                self.event.peak_deviation = core_active.peak_deviation
                self.clearing = (
                    (self.clearing if self.clearing is not None else timestamp)
                    if clearing_now
                    else None
                )
        elif core_active is not None:
            self.event = DeviationEvent(
                self.metric,
                core_active.start_timestamp,
                core_active.confirmed_timestamp,
                core_active.peak_deviation,
            )
            self.events.append(self.event)
            if len(self.events) > self.max_events:
                del self.events[: len(self.events) - self.max_events]
            self.pending = None
            self.clearing = None
            self.pending_peak = core_active.peak_deviation
        elif sample.state == "PENDING":
            if self.pending is None:
                self.pending = timestamp
            self.pending_peak = max(self.pending_peak, magnitude)
            self.clearing = None
        else:
            self.pending = None
            self.clearing = None
            self.pending_peak = 0.0

        return {
            "raw": raw,
            "smoothed": sample.smoothed,
            "delta": sample.delta,
            "state": sample.state,
        }
