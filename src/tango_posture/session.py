"""Session lifecycle, SQLite observation buffering, and unified pipeline scoring."""

from __future__ import annotations

import math
from dataclasses import asdict
from uuid import uuid4

from movement_core import (
    FrameAnalysisResult,
    IdentityRecord,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    seconds_to_timestamp_ms,
)
from movement_core import Landmark as CoreLandmark

from .calibration.baseline import utc_now
from .calibration.measurements import view_eligible
from .calibration.models import profile_from_calibration
from .config import Config
from .core_plugin import (
    TangoAnalysisSession,
    core_metric_id,
    create_tango_analysis_session,
)
from .domain import (
    METRICS,
    Calibration,
    DeviationEvent,
    FrameObservation,
    MetricObservation,
    QualityResult,
)
from .reports import summary_dict
from .storage import Storage


class _UnifiedEvaluatorMirror:
    """Read-only compatibility facade exposing unified TemporalEvaluator events & state."""

    def __init__(self, metric: str, bounds: tuple[float, float] | None = None) -> None:
        self.metric = metric
        self.bounds = bounds
        self.smoothed: float | None = None
        self.event: DeviationEvent | None = None
        self.events: list[DeviationEvent] = []


class Session:
    """Single-session scorer unifying Community contracts with MovementCore AnalysisSession."""

    def __init__(
        self,
        ref: Calibration,
        cfg: Config,
        storage: Storage | None,
        timestamp: float,
        source: str,
        versions: dict,
    ) -> None:
        self.id = str(uuid4())
        self.cfg, self.storage = cfg, storage
        self.profile = profile_from_calibration(ref)
        self.ranges = (
            {
                key: (target.lower, target.upper)
                for key, target in self.profile.metrics.items()
                if target.camera_check_passed
            }
            if self.profile
            else None
        )
        if self.ranges == {}:
            raise ValueError(
                "Comparison-only profile: complete the guided camera check before scoring"
            )
        active_metrics: tuple[str, ...] = (
            tuple(self.ranges.keys()) if self.ranges is not None else METRICS
        )
        self.evaluators: dict[str, _UnifiedEvaluatorMirror] = {
            metric: _UnifiedEvaluatorMirror(
                metric,
                self.ranges[metric] if self.ranges is not None else None,
            )
            for metric in active_metrics
        }
        self.analysis_session: TangoAnalysisSession = create_tango_analysis_session(
            cfg,
            calibration=ref,
            temporal_bounds=self.ranges,
            requested_metrics=active_metrics,
            session_id=self.id,
            tracking_enabled=False,
            allow_community_observation=True,
        )
        self.last_analysis_result: FrameAnalysisResult | None = None
        self._event_ids: dict[tuple[str, float, float], str] = {}
        self.rows: list[dict] = []
        self.buffer: list[dict] = []
        self.spans: list[tuple[float, float]] = []
        self.start: float | None = timestamp
        self.pause_start: float | None = None
        self.pause_duration = 0.0
        self.finished = False
        if storage is not None:
            storage.save_calibration(ref)
            storage.start(self.id, ref.id, utc_now(), source, cfg.model_dump(), versions)

    def _effective_qualities(self, observation: MetricObservation) -> dict[str, QualityResult]:
        effective: dict[str, QualityResult] = {}
        for metric in self.evaluators:
            quality = observation.quality[metric]
            if self.profile is not None:
                view = self.profile.metrics[metric].view
                if not view_eligible(view, observation.view_width, self.cfg.max_view_width):
                    quality = QualityResult(
                        False, "Camera view is not comparable to the approved range"
                    )
            effective[metric] = quality
        return effective

    def _sync_events(self) -> None:
        by_metric: dict[str, list[DeviationEvent]] = {metric: [] for metric in self.evaluators}
        active_by_metric: dict[str, DeviationEvent | None] = dict.fromkeys(self.evaluators)
        for ev in self.analysis_session.events():
            from .core_plugin import community_metric_id

            comm = community_metric_id(ev.metric_id)
            if comm not in by_metric:
                continue
            key = (comm, ev.start_timestamp, ev.confirmed_timestamp)
            ev_id = self._event_ids.setdefault(key, str(uuid4()))
            dev = DeviationEvent(
                metric=comm,
                onset=ev.start_timestamp,
                detection=ev.confirmed_timestamp,
                peak_deviation=ev.peak_deviation,
                end=ev.end_timestamp,
                end_reason=ev.end_reason,
                id=ev_id,
            )
            by_metric[comm].append(dev)
            if ev.end_reason is None:
                active_by_metric[comm] = dev
        for metric, mirror in self.evaluators.items():
            mirror.events = by_metric[metric]
            mirror.event = active_by_metric[metric]

    def _step(
        self,
        observation: MetricObservation,
        frame: FrameObservation | None = None,
    ) -> list[dict]:
        if self.start is None or self.finished or self.analysis_session.closed:
            return []
        effective_qualities = self._effective_qualities(observation)
        any_valid = False
        for m, q in effective_qualities.items():
            val = observation.values[m]
            if q.valid and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                any_valid = True
                break
        width = frame.width if frame is not None and frame.width > 0 else self.cfg.width
        height = frame.height if frame is not None and frame.height > 0 else self.cfg.height
        persons: tuple[PersonObservation, ...] = ()
        if frame is not None:
            if len(frame.poses) == 1:
                pose_lms = {
                    name: CoreLandmark(
                        x=float(lm.x),
                        y=float(lm.y),
                        z=float(lm.z) if lm.z is not None else None,
                        visibility=lm.visibility,
                        presence=lm.presence,
                        origin=getattr(lm, "origin", "detected"),
                    )
                    for name, lm in frame.poses[0].items()
                }
                persons = (
                    PersonObservation(
                        landmarks=pose_lms,
                        pose_origin="detected",
                        identity=IdentityRecord(
                            status="legacy_unknown", method="legacy_unverified"
                        ),
                    ),
                )
        elif any_valid:
            persons = (
                PersonObservation(
                    landmarks={"nose": CoreLandmark(0.5, 0.5, 0.0, 1.0, 1.0, origin="detected")},
                    pose_origin="detected",
                    identity=IdentityRecord(status="legacy_unknown", method="legacy_unverified"),
                ),
            )

        envelope = ObservationEnvelope(
            session_id=self.id,
            timestamp_ms=seconds_to_timestamp_ms(observation.timestamp),
            source=ObservationSource(
                provider="community-session",
                model_version="1.0",
                landmark_schema="compat_19",
                width=width,
                height=height,
            ),
            persons=persons,
        )
        res = self.analysis_session.process_observation(
            envelope,
            params={
                "community_observation": observation,
                "community_quality": effective_qualities,
                "side": self.cfg.side,
            },
        )
        self.last_analysis_result = res
        track = res.tracks[0] if res.tracks else None
        rows: list[dict] = []
        for metric, mirror in self.evaluators.items():
            quality = effective_qualities[metric]
            core_id = core_metric_id(metric)
            if track is not None and core_id in track.temporal:
                sample = track.temporal[core_id]
                is_valid = sample.raw is not None and sample.state != "UNKNOWN"
                mirror.smoothed = sample.smoothed
                row = {
                    "timestamp": observation.timestamp,
                    "metric": metric,
                    "raw": sample.raw,
                    "smoothed": sample.smoothed,
                    "delta": sample.delta,
                    "state": sample.state,
                    "quality_state": "VALID" if is_valid else "UNKNOWN",
                    "reason": "" if is_valid else quality.reason,
                }
            else:
                mirror.smoothed = None
                row = {
                    "timestamp": observation.timestamp,
                    "metric": metric,
                    "raw": None,
                    "smoothed": None,
                    "delta": None,
                    "state": "UNKNOWN",
                    "quality_state": "UNKNOWN",
                    "reason": quality.reason,
                }
            rows.append(row)

        self._sync_events()
        self.rows.extend(rows)
        if self.storage is not None:
            self.buffer.extend(rows)
            if len(self.buffer) >= 180:
                self.flush()
        return rows

    def update(self, observation: MetricObservation) -> list[dict]:
        """Score a pre-measured observation through the unified MovementCore session."""
        return self._step(observation)

    def observe_frame(
        self, frame: FrameObservation, observation: MetricObservation
    ) -> list[dict]:
        """Score a captured/live frame through the unified MovementCore session."""
        return self._step(observation, frame=frame)

    def flush(self) -> None:
        if self.buffer and self.storage is not None:
            self.storage.observations(self.id, self.buffer)
            self.buffer.clear()

    def pause(self, timestamp: float) -> None:
        if self.start is not None:
            self.spans.append((self.start, timestamp))
            self.start = None
            self.pause_start = timestamp
            self.analysis_session.pause("paused")
            self._sync_events()
            for mirror in self.evaluators.values():
                mirror.smoothed = None
            self.flush()

    def resume(self, timestamp: float) -> None:
        if self.pause_start is not None:
            self.pause_duration += timestamp - self.pause_start
            self.pause_start = None
            self.start = timestamp

    def finish(
        self, timestamp: float, status: str = "completed", performance: dict | None = None
    ) -> dict:
        if self.finished:
            raise ValueError("Session already finished")
        if self.start is not None:
            self.spans.append((self.start, timestamp))
        if self.pause_start is not None:
            self.pause_duration += timestamp - self.pause_start
        if not self.analysis_session.closed:
            self.analysis_session.close()
        self._sync_events()
        events = [asdict(e) for v in self.evaluators.values() for e in v.events]
        summary = summary_dict(
            self.rows,
            events,
            self.spans,
            self.pause_duration,
            self.cfg,
            ranges=self.ranges,
        )
        if self.profile is not None:
            summary["units"] = {key: value.unit for key, value in self.profile.metrics.items()}
            summary["approved_ranges"] = {
                key: value.model_dump(mode="json") for key, value in self.profile.metrics.items()
            }
            summary["unavailable_for_scoring"] = [
                key for key, target in self.profile.metrics.items() if not target.camera_check_passed
            ]
            summary["measurement_version"] = self.profile.measurement_version
        summary["performance"] = performance or {}
        summary["thresholds_label"] = (
            "user-approved ranges; not technique standards"
            if self.profile
            else "experimental engineering defaults; not technique standards"
        )
        self.flush()
        if self.storage is not None:
            self.storage.finish(self.id, utc_now(), status, summary, events)
        self.finished = True
        return summary
