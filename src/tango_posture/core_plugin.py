"""Community MetricPlugin and Stage 9A AnalysisSession adapter for Tango Posture."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Self, cast

from movement_core import (
    BUILTIN_METRIC_IDS,
    AnalysisSession,
    FrameAnalysisResult,
    MetricDefinition,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricExecutionPlan,
    MetricPlugin,
    MetricRegistry,
    MetricValidityPolicy,
    MetricValue,
    PipelineConfig,
    QualityResult,
    TemporalConfig,
    TemporalEvent,
    TemporalThreshold,
    TrackAnchor,
    TrackingConfig,
    apply_metric_plugins,
    create_default_registry,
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


class TangoAnalysisSession:
    """Thin composition-based Community session delegating lifecycle, metrics, and temporal state to Rust."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        registry: MetricRegistry,
        provider: PoseProvider | None = None,
        anchors: Iterable[TrackAnchor] = (),
        default_side: Literal["left", "right"] = "left",
    ) -> None:
        self._session = AnalysisSession(
            config,
            registry=registry,
            provider=provider,
            anchors=anchors,
        )
        self._default_side: Literal["left", "right"] = default_side

    @property
    def core_session(self) -> AnalysisSession:
        """Return the underlying Rust-backed ``movement_core.AnalysisSession``."""
        return self._session

    @property
    def config(self) -> PipelineConfig:
        return self._session.config

    @property
    def registry(self) -> MetricRegistry:
        return self._session.registry

    @property
    def plan(self) -> MetricExecutionPlan:
        return self._session.plan

    @property
    def closed(self) -> bool:
        return self._session.closed

    @property
    def cancelled(self) -> bool:
        return self._session.cancelled

    @property
    def frame_index(self) -> int:
        return self._session.frame_index

    @property
    def segment_index(self) -> int:
        return self._session.segment_index

    @property
    def last_timestamp(self) -> float | None:
        return self._session.last_timestamp

    @property
    def history(self) -> tuple[FrameAnalysisResult, ...]:
        """Return bounded frames recorded across active and paused segments."""
        return self._session.history

    def events(
        self,
        track_id: str | None = None,
        *,
        track_namespace: str | None = None,
    ) -> tuple[TemporalEvent, ...]:
        """Return bounded completed and active events across paused and active segments."""
        return self._session.events(track_id=track_id, track_namespace=track_namespace)

    def events_with_metadata(
        self,
        track_id: str | None = None,
        *,
        track_namespace: str | None = None,
    ) -> tuple[tuple[int, str, str, str | int | None, TemporalEvent], ...]:
        """Return bounded keyed temporal events ``(segment_index, kind, namespace, key, event)``."""
        return self._session.events_with_metadata(
            track_id=track_id, track_namespace=track_namespace
        )

    def cancel(self) -> None:
        self._session.cancel()

    def pause(self, reason: str = "paused") -> None:
        """Close active temporal events cleanly, archive bounded state, and start a new segment."""
        self._session.pause(reason)

    def reset(self) -> None:
        self._session.reset()

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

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
        return self._session.process_continuous_observation(
            timestamp,
            width,
            height,
            poses,
            params=self._merge_params(params),
        )

    def process_observation(
        self,
        observation: Any,
        *,
        anchors: Iterable[TrackAnchor] = (),
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        return self._session.process_observation(
            observation,
            anchors=anchors,
            params=self._merge_params(params),
        )

    def process_frame(
        self,
        image: Any,
        timestamp: float,
        *,
        anchors: Iterable[TrackAnchor] = (),
        params: Mapping[str, Any] | None = None,
    ) -> FrameAnalysisResult:
        return self._session.process_frame(
            image,
            timestamp,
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
        return self._session.process_sequence(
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
