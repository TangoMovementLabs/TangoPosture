"""Community MetricPlugin and Stage 9A AnalysisSession adapter for Tango Posture."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal, cast

from movement_core import (
    BUILTIN_METRIC_IDS,
    AnalysisSession,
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
    TemporalThreshold,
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

TANGO_PLUGIN_ID = "tango_posture.metrics"
TANGO_PLUGIN_METRICS: tuple[str, ...] = (
    "tango_head_pitch",
    "tango_shoulder_clearance",
    "tango_hip_offset",
    "tango_knee_flexion",
    "tango_torso_axis_tilt",
)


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
            pose = _extract_reliable_pose(ctx)
            res = head_horizontal_alignment(pose, ctx.width, ctx.height)
            if res is None or not isinstance(res[0], (int, float)) or not math.isfinite(res[0]):
                return _make_unavailable(head_pitch_def, ctx, "Required landmarks unavailable")
            return _make_valid(head_pitch_def, ctx, float(res[0]))

        def _compute_shoulder_clearance(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
            pose = _extract_reliable_pose(ctx)
            res = shoulder_tension_alignment(pose, ctx.width, ctx.height, **shoulder_kwargs)
            if res is None or not isinstance(res[1], (int, float)) or not math.isfinite(res[1]):
                return _make_unavailable(
                    shoulder_clearance_def, ctx, "Required landmarks unavailable"
                )
            return _make_valid(shoulder_clearance_def, ctx, float(res[1]))

        def _compute_hip_offset(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
            pose = _extract_reliable_pose(ctx)
            side = ctx.params.get("side", default_side)
            res = axis_curve_alignment(pose, ctx.width, ctx.height, ctx.facing, side)
            if res is None or not isinstance(res[1], (int, float)) or not math.isfinite(res[1]):
                return _make_unavailable(hip_offset_def, ctx, "Required landmarks unavailable")
            return _make_valid(hip_offset_def, ctx, float(res[1]))

        def _compute_knee_flexion(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
            pose = _extract_reliable_pose(ctx)
            side = ctx.params.get("side", default_side)
            res = knee_bend_alignment(pose, ctx.width, ctx.height, side, **knee_kwargs)
            if res is None or not isinstance(res[0], (int, float)) or not math.isfinite(res[0]):
                return _make_unavailable(knee_flexion_def, ctx, "Required landmarks unavailable")
            return _make_valid(knee_flexion_def, ctx, float(res[0]))

        def _compute_torso_tilt(ctx: MetricEvaluationContext, _deps: object) -> MetricValue:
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


def create_tango_registry(cfg: Config | None = None) -> MetricRegistry:
    """Build a fresh session-scoped MetricRegistry with built-ins + Tango plugin metrics."""
    registry = create_default_registry()
    plugin: MetricPlugin = TangoPostureMetricPlugin(cfg)
    apply_metric_plugins(registry, [plugin])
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
) -> AnalysisSession:
    """Create a local-only MovementCore AnalysisSession configured for Tango Posture."""
    eff_cfg = cfg if cfg is not None else Config()
    if requested_metrics is not None:
        req_tuple = tuple(dict.fromkeys(requested_metrics))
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
            if (
                mid in req_tuple
                and isinstance(base_val, (int, float))
                and not isinstance(base_val, bool)
                and math.isfinite(base_val)
            ):
                temporal_baselines[mid] = float(base_val)

    eff_bounds: dict[str, tuple[float, float]] = {}
    if temporal_bounds is not None:
        for mid, lim in temporal_bounds.items():
            if mid in req_tuple:
                eff_bounds[mid] = (float(lim[0]), float(lim[1]))

    eff_facing: Literal["right", "left"] = cast(Literal["right", "left"], eff_cfg.facing)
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
        angular_metrics=frozenset({"head_inclination", "trunk_inclination"}),
        signed_positive_metrics=frozenset({"head_forward"}),
        max_history=max_history,
        owns_provider=owns_provider,
    )
    return AnalysisSession(
        pipeline_cfg,
        registry=create_tango_registry(eff_cfg),
        provider=provider,
    )
