"""Community MetricPlugin and Stage 9A AnalysisSession adapter for Tango Posture."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

from movement_core import (
    BUILTIN_METRIC_IDS,
    AnalysisSession,
    FrameAnalysisResult,
    IdentityRecord,
    MetricDefinition,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricPlugin,
    MetricRegistry,
    MetricValidityPolicy,
    MetricValue,
    PipelineConfig,
    QualityResult,
    TemporalConfig,
    TemporalEvent,
    TemporalSample,
    TemporalThreshold,
    TrackAnalysisResult,
    TrackAnchor,
    TrackingConfig,
    apply_metric_plugins,
    create_default_registry,
    infer_pose_origin,
    ingest_observation,
)
from movement_core.pose.protocols import PoseProvider

from .config import Config
from .domain import METRIC_VERSION, METRICS, Calibration, Landmark
from .geometry import (
    axis_curve_alignment,
    head_horizontal_alignment,
    knee_bend_alignment,
    knee_geometry_kwargs,
    shoulder_geometry_kwargs,
    shoulder_tension_alignment,
    torso_axis_alignment,
)
from .quality import reliable

if TYPE_CHECKING:
    from .domain import MetricObservation

TANGO_PLUGIN_ID = "tango_posture.metrics"
TANGO_PLUGIN_METRICS: tuple[str, ...] = (
    "tango_head_pitch",
    "tango_shoulder_clearance",
    "tango_hip_offset",
    "tango_knee_flexion",
    "tango_torso_axis_tilt",
)
RANGE_TO_CORE_METRIC: dict[str, str] = {
    "head_forward": "head_forward",
    "head_inclination": "head_inclination",
    "trunk_inclination": "trunk_inclination",
    "head_pitch": "tango_head_pitch",
    "shoulder_clearance": "tango_shoulder_clearance",
    "hip_offset": "tango_hip_offset",
    "knee_flexion": "tango_knee_flexion",
    "torso_axis_tilt": "tango_torso_axis_tilt",
}
CORE_TO_COMMUNITY_METRIC: dict[str, str] = {
    core_id: comm_id for comm_id, core_id in RANGE_TO_CORE_METRIC.items()
}


def core_metric_id(community_metric: str) -> str:
    """Map a Community range/metric name onto its MovementCore or Tango plugin metric ID."""
    return RANGE_TO_CORE_METRIC.get(community_metric, community_metric)


def community_metric_id(core_metric: str) -> str:
    """Map a MovementCore or Tango plugin metric ID back to its Community metric name."""
    return CORE_TO_COMMUNITY_METRIC.get(core_metric, core_metric)


def _extract_reliable_pose(ctx: MetricEvaluationContext) -> dict[str, Landmark]:
    pose: dict[str, Landmark] = {}
    for name, point in ctx.pose.items():
        origin = getattr(point, "origin", "detected")
        if origin in ("propagated", "display_interpolated"):
            continue
        if reliable(point, ctx.confidence):
            pose[name] = point
    return pose


def _make_unavailable(defn: MetricDefinition, ctx: MetricEvaluationContext, reason: str) -> MetricValue:
    return MetricValue(
        metric_id=defn.metric_id,
        version=defn.version,
        unit=defn.unit,
        value=None,
        quality=QualityResult(False, reason),
        landmark_set_used=ctx.selected_landmark_set,
        pose_origin=ctx.pose_origin,
    )


def _make_valid(defn: MetricDefinition, ctx: MetricEvaluationContext, value: float) -> MetricValue:
    return MetricValue(
        metric_id=defn.metric_id,
        version=defn.version,
        unit=defn.unit,
        value=float(value),
        quality=QualityResult(True),
        landmark_set_used=ctx.selected_landmark_set,
        pose_origin=ctx.pose_origin,
    )


def _override_from_observation(
    defn: MetricDefinition,
    ctx: MetricEvaluationContext,
    comm_name: str,
) -> MetricValue | None:
    """Return Community pre-qualified value/quality when explicitly provided by Session."""
    obs: MetricObservation | None = ctx.params.get("community_observation")
    if obs is None:
        return None
    override_quality = ctx.params.get("community_quality")
    q = (
        override_quality.get(comm_name)
        if isinstance(override_quality, Mapping)
        else obs.quality.get(comm_name)
    )
    if q is None:
        q = obs.quality.get(comm_name)
    val = obs.values.get(comm_name)
    if (
        q is None
        or not q.valid
        or val is None
        or isinstance(val, bool)
        or not math.isfinite(float(val))
    ):
        reason = q.reason if q is not None and q.reason else "Required landmarks unavailable"
        return _make_unavailable(defn, ctx, reason)
    return _make_valid(defn, ctx, float(val))


class TangoPostureMetricPlugin:
    """External Stage 8 MetricPlugin registering Tango domain posture range metrics."""

    def __init__(self, cfg: Config | None = None) -> None:
        self._cfg = cfg if cfg is not None else Config()

    @property
    def plugin_id(self) -> str:
        return TANGO_PLUGIN_ID

    @property
    def version(self) -> str:
        return METRIC_VERSION

    def register_metrics(self, registry: MetricRegistry) -> None:
        """Register Tango posture range metrics onto a session-owned MetricRegistry."""
        policy = MetricValidityPolicy(confidence=self._cfg.confidence, allow_propagated=False)
        shoulder_kwargs = shoulder_geometry_kwargs(self._cfg)
        knee_kwargs = knee_geometry_kwargs(self._cfg)
        default_side: Literal["left", "right"] = cast(Literal["left", "right"], self._cfg.side)

        head_pitch_def = MetricDefinition(
            metric_id="tango_head_pitch",
            version=METRIC_VERSION,
            unit="degrees",
            description="Tango ear-to-nose horizontal head pitch angle in degrees.",
            validity_policy=policy,
        )
        shoulder_clearance_def = MetricDefinition(
            metric_id="tango_shoulder_clearance",
            version=METRIC_VERSION,
            unit="normalized_clearance",
            description="Tango rigid-scale normalized ear-to-shoulder vertical clearance.",
            validity_policy=policy,
        )
        hip_offset_def = MetricDefinition(
            metric_id="tango_hip_offset",
            version=METRIC_VERSION,
            unit="axis_lengths",
            description="Tango hip offset relative to the ankle-to-head spinal axis.",
            validity_policy=policy,
        )
        knee_flexion_def = MetricDefinition(
            metric_id="tango_knee_flexion",
            version=METRIC_VERSION,
            unit="degrees",
            description="Tango least-bent reliably visible knee flexion angle in degrees.",
            validity_policy=policy,
        )
        torso_tilt_def = MetricDefinition(
            metric_id="tango_torso_axis_tilt",
            version=METRIC_VERSION,
            unit="degrees",
            description="Unsigned Tango torso axis tilt magnitude in degrees.",
            validity_policy=policy,
        )

        def _compute_head_pitch(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
            if (ov := _override_from_observation(head_pitch_def, ctx, "head_pitch")) is not None:
                return ov
            pose = _extract_reliable_pose(ctx)
            res = head_horizontal_alignment(pose, ctx.width, ctx.height)
            if res is None or not isinstance(res[0], (int, float)) or not math.isfinite(res[0]):
                return _make_unavailable(head_pitch_def, ctx, "Required landmarks unavailable")
            return _make_valid(head_pitch_def, ctx, float(res[0]))

        def _compute_shoulder_clearance(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
            if (
                ov := _override_from_observation(
                    shoulder_clearance_def, ctx, "shoulder_clearance"
                )
            ) is not None:
                return ov
            pose = _extract_reliable_pose(ctx)
            res = shoulder_tension_alignment(pose, ctx.width, ctx.height, **shoulder_kwargs)
            if res is None or not isinstance(res[1], (int, float)) or not math.isfinite(res[1]):
                return _make_unavailable(
                    shoulder_clearance_def, ctx, "Required landmarks unavailable"
                )
            return _make_valid(shoulder_clearance_def, ctx, float(res[1]))

        def _compute_hip_offset(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
            if (ov := _override_from_observation(hip_offset_def, ctx, "hip_offset")) is not None:
                return ov
            pose = _extract_reliable_pose(ctx)
            side = ctx.params.get("side", default_side)
            res = axis_curve_alignment(pose, ctx.width, ctx.height, ctx.facing, side)
            if res is None or not isinstance(res[1], (int, float)) or not math.isfinite(res[1]):
                return _make_unavailable(hip_offset_def, ctx, "Required landmarks unavailable")
            return _make_valid(hip_offset_def, ctx, float(res[1]))

        def _compute_knee_flexion(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
            if (
                ov := _override_from_observation(knee_flexion_def, ctx, "knee_flexion")
            ) is not None:
                return ov
            pose = _extract_reliable_pose(ctx)
            side = ctx.params.get("side", default_side)
            res = knee_bend_alignment(pose, ctx.width, ctx.height, side, **knee_kwargs)
            if res is None or not isinstance(res[0], (int, float)) or not math.isfinite(res[0]):
                return _make_unavailable(knee_flexion_def, ctx, "Required landmarks unavailable")
            return _make_valid(knee_flexion_def, ctx, float(res[0]))

        def _compute_torso_tilt(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
            if (
                ov := _override_from_observation(torso_tilt_def, ctx, "torso_axis_tilt")
            ) is not None:
                return ov
            pose = _extract_reliable_pose(ctx)
            res = torso_axis_alignment(pose, ctx.width, ctx.height, ctx.confidence)
            if res is None or not isinstance(res[0], (int, float)) or not math.isfinite(res[0]):
                return _make_unavailable(torso_tilt_def, ctx, "Required landmarks unavailable")
            return _make_valid(torso_tilt_def, ctx, abs(float(res[0])))

        registry.register(head_pitch_def, _compute_head_pitch)
        registry.register(shoulder_clearance_def, _compute_shoulder_clearance)
        registry.register(hip_offset_def, _compute_hip_offset)
        registry.register(knee_flexion_def, _compute_knee_flexion)
        registry.register(torso_tilt_def, _compute_torso_tilt)


def _register_community_observation_fallbacks(registry: MetricRegistry, cfg: Config) -> None:
    """Allow Session to feed pre-qualified Community MetricObservation values through Core."""
    fallback_reg = create_default_registry()
    units = {"head_forward": "torso_lengths", "head_inclination": "degrees", "trunk_inclination": "degrees"}
    for mid, unit in units.items():
        defn = MetricDefinition(
            metric_id=mid,
            version=METRIC_VERSION,
            unit=unit,
            description=f"Session-aware wrapper for {mid}.",
            validity_policy=MetricValidityPolicy(confidence=cfg.confidence, allow_propagated=False),
        )

        def _make_compute(metric_name: str, metric_def: MetricDefinition) -> Any:
            def _compute(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
                if (ov := _override_from_observation(metric_def, ctx, metric_name)) is not None:
                    return ov
                res = fallback_reg.execute(
                    MetricExecutionConfig(
                        requested_metrics=(metric_name,),
                        confidence=ctx.confidence,
                        facing=ctx.facing,
                    ),
                    ctx.pose,
                    ctx.width,
                    ctx.height,
                    pose_origin=ctx.pose_origin,
                    world_pose=ctx.world_pose,
                    coordinate_system=ctx.coordinate_system,
                    params=ctx.params,
                )
                return res.results[metric_name]

            return _compute

        registry.register(defn, _make_compute(mid, defn), overwrite=True)


class TangoAnalysisSession(AnalysisSession):
    """Thin Community AnalysisSession preserving default ``side``, pause resets, and continuous ts."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        registry: MetricRegistry,
        provider: PoseProvider | None = None,
        default_side: Literal["left", "right"] = "left",
    ) -> None:
        super().__init__(config, registry=registry, provider=provider)
        self._default_side: Literal["left", "right"] = default_side
        self._segment_index: int = 0
        self._prior_events: list[tuple[int, tuple[str, str, str | int], TemporalEvent]] = []
        self._prior_history: deque[FrameAnalysisResult] = deque(maxlen=config.max_history)
        self._min_next_timestamp: float | None = None

    @property
    def history(self) -> tuple[FrameAnalysisResult, ...]:
        """Return bounded frames recorded across active and paused segments."""
        combined = (*self._prior_history, *super().history)
        return combined[-self.config.max_history :]

    def _current_keyed_events(self) -> list[tuple[int, tuple[str, str, str | int], TemporalEvent]]:
        items: list[tuple[int, tuple[str, str, str | int], TemporalEvent]] = [
            (self._segment_index, eval_key, ev) for eval_key, ev in self._archived_events
        ]
        for eval_key, eval_map in self._evaluators.items():
            for evaluator in eval_map.values():
                for ev in evaluator.events:
                    items.append((self._segment_index, eval_key, ev))
        return items

    def _bounded_keyed_events(
        self, items: list[tuple[int, tuple[str, str, str | int], TemporalEvent]]
    ) -> list[tuple[int, tuple[str, str, str | int], TemporalEvent]]:
        counts: dict[tuple[int, tuple[str, str, str | int], str], int] = {}
        kept_rev: list[tuple[int, tuple[str, str, str | int], TemporalEvent]] = []
        total_cap = max(
            self.config.max_history * 4,
            1000,
            *(t_cfg.max_events for t_cfg in self.config.temporal_configs.values()),
        )
        for seg_id, eval_key, ev in reversed(items):
            cap = self.config.temporal_configs.get(ev.metric_id, TemporalConfig()).max_events
            bucket_seg = seg_id if eval_key[0] == "tracker" else -1
            bucket = (bucket_seg, eval_key, ev.metric_id)
            seen = counts.get(bucket, 0)
            if seen < cap:
                counts[bucket] = seen + 1
                kept_rev.append((seg_id, eval_key, ev))
                if len(kept_rev) >= total_cap:
                    break
        kept_rev.reverse()
        return kept_rev

    def events(
        self,
        track_id: str | None = None,
        *,
        track_namespace: str | None = None,
    ) -> tuple[TemporalEvent, ...]:
        """Return bounded completed and active events across paused and active segments."""
        combined = self._bounded_keyed_events(
            [*self._prior_events, *self._current_keyed_events()]
        )
        out: list[TemporalEvent] = []
        for _seg_id, (kind, ns, key_val), ev in combined:
            if track_id is not None and (kind not in ("ext", "tracker") or key_val != track_id):
                continue
            if track_namespace is not None and ns != track_namespace:
                continue
            out.append(ev)
        return tuple(out)

    def pause(self, reason: str = "paused") -> None:
        """Close open temporal events as paused, retain bounded history, and reset filter state."""
        if self.closed:
            return
        open_keys = {
            (eval_key, ev.metric_id, ev.start_timestamp, ev.confirmed_timestamp)
            for eval_key, eval_map in self._evaluators.items()
            for ev_obj in eval_map.values()
            if (ev := ev_obj.active_event) is not None
        }
        prior_hist = list(super().history)
        prev_ts = self._last_timestamp
        if prev_ts is not None and (
            self._min_next_timestamp is None or prev_ts > self._min_next_timestamp
        ):
            self._min_next_timestamp = prev_ts

        saved_provider = self._provider
        self._provider = None
        try:
            super().close()
            closed_items: list[tuple[int, tuple[str, str, str | int], TemporalEvent]] = []
            for seg_id, eval_key, ev in self._current_keyed_events():
                if (
                    (eval_key, ev.metric_id, ev.start_timestamp, ev.confirmed_timestamp)
                    in open_keys
                    and ev.end_reason == "session_ended"
                ):
                    closed_items.append((seg_id, eval_key, replace(ev, end_reason=reason)))
                else:
                    closed_items.append((seg_id, eval_key, ev))
            self._prior_events = self._bounded_keyed_events(
                [*self._prior_events, *closed_items]
            )
            self._prior_history.extend(prior_hist)
            self._segment_index += 1
        finally:
            super().__init__(
                self.config,
                registry=self.registry,
                provider=saved_provider,
                anchors=self._initial_anchors,
            )

    def reset(self) -> None:
        self._segment_index = 0
        self._prior_events.clear()
        self._prior_history.clear()
        self._min_next_timestamp = None
        super().reset()

    def _merge_params(self, params: Mapping[str, Any] | None) -> dict[str, Any]:
        merged: dict[str, Any] = {"side": self._default_side}
        if params is not None:
            merged.update(params)
        return merged

    def process_continuous_observation(
        self,
        timestamp: float,
        width: int,
        height: int,
        poses: Sequence[Mapping[str, Landmark]],
        *,
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        """Process one continuous-float timestamped observation without ms quantization."""
        if self._closed:
            raise RuntimeError("AnalysisSession is closed")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int | float):
            raise TypeError("timestamp must be a finite float")
        ts = float(timestamp)
        if not math.isfinite(ts):
            raise ValueError("Observation timestamps must be finite and strictly increasing")
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError("width must be an int >= 1")
        if isinstance(height, bool) or not isinstance(height, int) or height < 1:
            raise ValueError("height must be an int >= 1")
        if self._cancelled:
            return FrameAnalysisResult(
                session_id=self.config.session_id,
                frame_index=self._frame_index,
                timestamp=ts,
                width=width,
                height=height,
                tracks=(),
                lost_track_ids=(),
                cancelled=True,
                error="cancelled",
            )
        if (self._last_timestamp is not None and ts <= self._last_timestamp) or (
            self._min_next_timestamp is not None and ts <= self._min_next_timestamp
        ):
            raise ValueError("Observation timestamps must be finite and strictly increasing")

        merged_params = self._merge_params(params)
        items: list[tuple[tuple[str, str, str | int], Mapping[str, Landmark]]] = [
            (("slot", "", idx), pose) for idx, pose in enumerate(poses)
        ]
        observed_keys: set[tuple[str, str, str | int]] = {eval_key for eval_key, _ in items}
        for eval_key, eval_map in list(self._evaluators.items()):
            if eval_key not in observed_keys:
                for evaluator in eval_map.values():
                    evaluator.update(ts, None)

        mcfg = self.config.metric_config
        track_results: list[TrackAnalysisResult] = []
        for eval_key, pose in items:
            pose_origin = infer_pose_origin(pose)
            display_only = pose_origin == "display_interpolated"
            metric_res = self._registry.execute(
                self._plan,
                pose,
                width,
                height,
                facing=mcfg.facing,
                confidence=mcfg.confidence,
                pose_origin=None,
                coordinate_system="image_normalized",
                params=merged_params,
                include_intermediates=mcfg.include_intermediates,
                allow_propagated=mcfg.allow_propagated,
            )
            eval_map = self._ensure_evaluators(eval_key)
            temporal_out: dict[str, TemporalSample] = {}
            for mid, evaluator in eval_map.items():
                metric_val = metric_res.results.get(mid)
                val = metric_val.value if metric_val is not None else None
                raw_val: float | None = (
                    float(val)
                    if (
                        not display_only
                        and metric_val is not None
                        and metric_val.quality.valid
                        and isinstance(val, int | float)
                        and not isinstance(val, bool)
                    )
                    else None
                )
                temporal_out[mid] = evaluator.update(ts, raw_val)
            track_results.append(
                TrackAnalysisResult(
                    track_id=None,
                    slot=None,
                    identity=IdentityRecord(
                        status="legacy_unknown", method="legacy_unverified"
                    ),
                    pose_origin=pose_origin,
                    metrics=metric_res,
                    temporal=MappingProxyType(temporal_out),
                    display_only=display_only,
                )
            )

        self._last_timestamp = ts
        frame_result = FrameAnalysisResult(
            session_id=self.config.session_id,
            frame_index=self._frame_index,
            timestamp=ts,
            width=width,
            height=height,
            tracks=tuple(track_results),
            lost_track_ids=(),
            cancelled=False,
            error=None,
        )
        self._frame_index += 1
        self._history.append(frame_result)
        return frame_result

    def process_observation(
        self,
        observation: Any,
        *,
        anchors: Iterable[TrackAnchor] = (),
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        if (
            not self.closed
            and not self.cancelled
            and self._min_next_timestamp is not None
        ):
            ts = ingest_observation(observation, session_id=self.config.session_id).timestamp_seconds
            if ts <= self._min_next_timestamp:
                raise ValueError("Observation timestamps must be finite and strictly increasing")
        return super().process_observation(
            observation,
            anchors=anchors,
            params=self._merge_params(params),
        )

    def process_sequence(
        self,
        observations: Iterable[Any],
        *,
        anchors_by_frame: Mapping[int, Iterable[TrackAnchor]] | None = None,
        params: Mapping[str, Any] | None = None,
        cancel_check: Any = None,
    ) -> Iterator[FrameAnalysisResult]:
        return super().process_sequence(
            observations,
            anchors_by_frame=anchors_by_frame,
            params=self._merge_params(params),
            cancel_check=cancel_check,
        )


def create_tango_registry(
    cfg: Config | None = None,
    *,
    allow_community_observation: bool = False,
) -> MetricRegistry:
    """Build a fresh session-scoped MetricRegistry with built-ins + Tango plugin metrics."""
    eff_cfg = cfg if cfg is not None else Config()
    registry = create_default_registry()
    plugin: MetricPlugin = TangoPostureMetricPlugin(eff_cfg)
    apply_metric_plugins(registry, [plugin])
    if allow_community_observation:
        _register_community_observation_fallbacks(registry, eff_cfg)
    return registry


def create_tango_analysis_session(
    cfg: Config | None = None,
    *,
    provider: PoseProvider | None = None,
    calibration: Calibration | None = None,
    temporal_bounds: Mapping[str, tuple[float, float]] | None = None,
    requested_metrics: Sequence[str] | None = None,
    session_id: str = "tango-session",
    tracking_enabled: bool = True,
    owns_provider: bool = False,
    max_history: int = 256,
    allow_community_observation: bool = False,
) -> TangoAnalysisSession:
    """Create a local-only MovementCore AnalysisSession configured for Tango Posture.

    Threshold mode wraps cyclic metrics (``head_inclination``, ``trunk_inclination``) across
    ``±180`` deg; explicit ``temporal_bounds`` evaluate linear values identically to
    ``tango_posture.temporal.Evaluator(..., bounds=...)``, assuming any cyclic range profile
    inputs are pre-unwrapped around their approved range midpoint when passed via
    range-scoring helpers.
    """
    eff_cfg = cfg if cfg is not None else Config()
    if requested_metrics is not None:
        req_tuple = tuple(dict.fromkeys(core_metric_id(mid) for mid in requested_metrics))
    else:
        req_tuple = tuple(dict.fromkeys((*BUILTIN_METRIC_IDS, *TANGO_PLUGIN_METRICS)))

    t_cfg = TemporalConfig(
        smoothing_seconds=eff_cfg.smoothing,
        max_gap_seconds=eff_cfg.max_gap,
        entry_duration_seconds=eff_cfg.entry_duration,
        clear_duration_seconds=eff_cfg.clear_duration,
        max_events=100_000,
    )
    temporal_configs = {mid: t_cfg for mid in req_tuple}
    temporal_thresholds: dict[str, TemporalThreshold] = {}
    for mid in METRICS:
        if mid in req_tuple:
            thresh = getattr(eff_cfg, mid)
            temporal_thresholds[mid] = TemporalThreshold(entry=thresh.entry, clear=thresh.clear)

    temporal_baselines: dict[str, float] = {}
    if calibration is not None:
        for mid, base_val in calibration.baseline.items():
            mapped = core_metric_id(mid)
            if (
                mapped in req_tuple
                and isinstance(base_val, (int, float))
                and not isinstance(base_val, bool)
                and math.isfinite(base_val)
            ):
                temporal_baselines[mapped] = float(base_val)

    eff_bounds: dict[str, tuple[float, float]] = {}
    if temporal_bounds is not None:
        for mid, lim in temporal_bounds.items():
            mapped = core_metric_id(mid)
            if mapped in req_tuple:
                eff_bounds[mapped] = (float(lim[0]), float(lim[1]))

    # Preserve Community parity: bounded mode scores linear values, whereas threshold mode wraps
    # cyclic ±180 deg metrics (`head_inclination`, `trunk_inclination`).
    angular_metrics = frozenset(
        mid for mid in ("head_inclination", "trunk_inclination") if mid not in eff_bounds
    )

    eff_facing: Literal["right", "left"] = cast(Literal["right", "left"], eff_cfg.facing)
    eff_side: Literal["left", "right"] = cast(Literal["left", "right"], eff_cfg.side)
    pipeline_cfg = PipelineConfig(
        session_id=session_id,
        metric_config=MetricExecutionConfig(
            requested_metrics=req_tuple,
            confidence=eff_cfg.confidence,
            facing=eff_facing,
            allow_propagated=False,
        ),
        tracking_config=TrackingConfig() if tracking_enabled else None,
        temporal_configs=temporal_configs,
        temporal_thresholds={
            mid: th for mid, th in temporal_thresholds.items() if mid not in eff_bounds
        },
        temporal_bounds=eff_bounds,
        temporal_baselines=temporal_baselines,
        angular_metrics=angular_metrics,
        signed_positive_metrics=frozenset({"head_forward"}),
        max_history=max_history,
        owns_provider=owns_provider,
    )
    return TangoAnalysisSession(
        pipeline_cfg,
        registry=create_tango_registry(
            eff_cfg,
            allow_community_observation=allow_community_observation,
        ),
        provider=provider,
        default_side=eff_side,
    )
