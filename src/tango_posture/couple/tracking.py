"""Two-dancer 1-to-1 gated identity tracking adapter backed by ``movement_core.tracking``."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from movement_core.tracking import (
    CORE_LANDMARKS,
    TrackAnchor,
    TrackCandidate,
    TrackingConfig,
    canonical_xy,
    track_sequence,
)
from movement_core.tracking import (
    extract_pose_candidate as _mc_extract_pose_candidate,
)
from movement_core.tracking import (
    filter_and_deduplicate_poses as _mc_filter_and_deduplicate_poses,
)

from ..config import Config
from ..domain import (
    FrameObservation,
    Landmark,
    PoseOrigin,
    normalize_pose_origin,
)
from ..pose.constants import NAMES
from ..quality import reliable
from .models import (
    CandidatePreview,
    DancerAnchor,
    PairedFrameSample,
    PoseOriginPolicy,
    SampleQualityStatus,
    TrackedDancerSample,
)

__all__ = [
    "CORE_LANDMARKS",
    "CoupleTrackingOutput",
    "PoseCandidate",
    "canonical_xy",
    "extract_pose_candidate",
    "extract_single_target_observations",
    "filter_and_deduplicate_poses",
    "resolve_close_embrace_frame_poses",
    "track_couple_frames",
]


@dataclass
class PoseCandidate:
    """Extracted anatomical features for a single pose detection within one frame."""

    pose_index: int
    pose: dict[str, Landmark]
    world_pose: dict[str, Landmark] | None
    hip_norm: tuple[float, float] | None
    hip_px: tuple[float, float] | None
    shoulder_px: tuple[float, float] | None
    torso_length_px: float | None
    hip_eligible: bool
    torso_eligible: bool
    head_eligible: bool
    bbox: tuple[float, float, float, float]
    confidence: float
    pose_origin: PoseOrigin = "detected"


def _origin_is_measurement_eligible(origin: PoseOrigin, policy: str) -> bool:
    if origin in ("detected", "crop_detected"):
        return True
    if origin == "propagated":
        return policy == "allow_propagated_estimates"
    return False


def _to_pose_candidate(cand: TrackCandidate) -> PoseCandidate:
    return PoseCandidate(
        pose_index=cand.detection_index,
        pose=dict(cand.landmarks),
        world_pose=dict(cand.world_landmarks) if cand.world_landmarks is not None else None,
        hip_norm=cand.hip_norm,
        hip_px=cand.hip_px,
        shoulder_px=cand.shoulder_px,
        torso_length_px=cand.torso_length_px,
        hip_eligible=cand.hip_eligible,
        torso_eligible=cand.torso_eligible,
        head_eligible=cand.head_eligible,
        bbox=cand.bbox,
        confidence=cand.confidence,
        pose_origin=cand.pose_origin,
    )


def extract_pose_candidate(
    pose_index: int,
    pose: dict[str, Landmark],
    world_pose: dict[str, Landmark] | None,
    width: int,
    height: int,
    cfg: Config,
    *,
    pose_origin: PoseOrigin | None = None,
) -> PoseCandidate:
    """Extract canonical pixel features and eligibility flags for one pose."""
    return _to_pose_candidate(
        _mc_extract_pose_candidate(
            pose_index,
            pose,
            width,
            height,
            world_landmarks=world_pose,
            pose_origin=pose_origin,
            confidence=float(cfg.confidence),
            min_torso_fraction=float(cfg.min_torso),
        )
    )


def filter_and_deduplicate_poses(
    obs: FrameObservation,
    cfg: Config,
    analysis_region: dict[str, float] | None = None,
) -> list[PoseCandidate]:
    """Filter poses by analysis region and suppress near-exact duplicate detections."""
    cands = _mc_filter_and_deduplicate_poses(
        obs,
        confidence=float(cfg.confidence),
        min_torso_fraction=float(cfg.min_torso),
        duplicate_max_distance_torso_lengths=float(
            cfg.dancer_analysis.duplicate_pose_max_distance_torso_lengths
        ),
        analysis_region=analysis_region,
    )
    return [_to_pose_candidate(c) for c in cands]


def _make_sample(
    timestamp: float,
    frame_index: int,
    cand: PoseCandidate,
    *,
    innovation: float | None = None,
    margin: float | None = None,
    pose_origin_policy: PoseOriginPolicy = "measured_only",
) -> TrackedDancerSample:
    pose_origin = cand.pose_origin
    lm_origins: dict[str, PoseOrigin] = {
        name: normalize_pose_origin(getattr(lm, "origin", pose_origin), pose_origin)
        for name, lm in cand.pose.items()
    }
    allowed = _origin_is_measurement_eligible(pose_origin, pose_origin_policy)
    eff_torso = bool(cand.torso_eligible and allowed)
    eff_hip = bool(cand.hip_eligible and allowed)
    eff_head = bool(cand.head_eligible and allowed)
    if pose_origin == "propagated":
        status: SampleQualityStatus = "estimated" if (allowed and (eff_hip or eff_torso)) else "unavailable"
    elif pose_origin in ("detected", "crop_detected"):
        status = "measured" if eff_torso else ("estimated" if eff_hip else "unavailable")
    else:
        status = "unavailable"
    return TrackedDancerSample(
        timestamp=timestamp,
        frame_index=frame_index,
        pose_index=cand.pose_index,
        raw_pose=dict(cand.pose),
        display_pose=dict(cand.pose),
        world_pose=dict(cand.world_pose) if cand.world_pose is not None else None,
        hip_px=cand.hip_px,
        shoulder_px=cand.shoulder_px,
        torso_length_px=cand.torso_length_px,
        torso_eligible=eff_torso,
        hip_eligible=eff_hip,
        head_eligible=eff_head,
        view_usable=eff_torso,
        interpolated_display=False,
        innovation_torso_lengths=innovation,
        assignment_margin_torso_lengths=margin,
        quality_status=status,
        pose_origin=pose_origin,
        landmark_origins=lm_origins,
    )


def _fixed_scale_for_track(
    samples: list[TrackedDancerSample | None],
    baseline_passages: list[tuple[float, float]] | None,
) -> float | None:
    torso_samples = [
        s
        for s in samples
        if s is not None
        and s.torso_eligible
        and s.torso_length_px is not None
        and s.pose_origin in ("detected", "crop_detected")
    ]
    if not torso_samples:
        torso_samples = [
            s for s in samples if s is not None and s.torso_eligible and s.torso_length_px is not None
        ]
    if not torso_samples:
        return None
    if baseline_passages:
        base_vals = [
            float(s.torso_length_px)
            for s in torso_samples
            if s.torso_length_px is not None
            and any(t0 <= s.timestamp <= t1 for t0, t1 in baseline_passages)
        ]
        if len(base_vals) >= 3:
            return float(np.median(base_vals))
    return float(np.median([float(s.torso_length_px) for s in torso_samples if s.torso_length_px is not None]))


def _enforce_fixed_scale_eligibility(
    sample: TrackedDancerSample | None,
    fixed_scale_px: float | None,
    *,
    min_ratio: float = 0.45,
    max_ratio: float = 2.20,
) -> TrackedDancerSample | None:
    if sample is None or not sample.torso_eligible or sample.torso_length_px is None or fixed_scale_px is None:
        return sample
    ratio = sample.torso_length_px / max(1e-6, fixed_scale_px)
    if float(min_ratio) <= ratio <= float(max_ratio):
        return sample
    return replace(
        sample,
        torso_eligible=False,
        view_usable=False,
        quality_status="estimated" if sample.hip_eligible else "unavailable",
    )


@dataclass
class CoupleTrackingOutput:
    """Tracked timeline for A and B plus fixed scales and identity break diagnostics."""

    frames: list[PairedFrameSample]
    fixed_scale_a_px: float | None
    fixed_scale_b_px: float | None
    fixed_pair_scale_px: float | None
    diagnostics: list[dict[str, Any]]
    candidate_previews: list[CandidatePreview]


def track_couple_frames(
    observations: list[tuple[int, FrameObservation]],
    cfg: Config,
    *,
    analysis_region: dict[str, float] | None = None,
    anchors: list[DancerAnchor] | None = None,
    baseline_passages: list[tuple[float, float]] | None = None,
    pose_origin_policy: PoseOriginPolicy | None = None,
) -> CoupleTrackingOutput:
    """Track Dancer A and Dancer B with 1-to-1 gated association across frames."""
    sorted_obs = sorted(observations, key=lambda item: (item[1].timestamp, item[0]))
    if not sorted_obs:
        return CoupleTrackingOutput([], None, None, None, [], [])

    da_cfg = cfg.dancer_analysis
    origin_policy: PoseOriginPolicy = (
        pose_origin_policy
        if pose_origin_policy in ("measured_only", "allow_propagated_estimates")
        else da_cfg.pose_origin_policy
    )
    max_innov = float(da_cfg.identity_max_innovation_torso_lengths)
    margin_min = float(da_cfg.identity_margin_torso_lengths)
    max_gap = float(da_cfg.max_observation_gap_s)
    shot_cut_max_gap = float(da_cfg.shot_cut_max_frame_gap_s)
    cfg_jump = float(da_cfg.shot_cut_jump_torso_lengths)
    shot_cut_min_disp = (
        max(cfg_jump, 2.0 * max_innov)
        if abs(cfg_jump - 1.50) <= 1e-9
        else cfg_jump
    )
    mc_cfg = TrackingConfig(
        confidence=float(cfg.confidence),
        min_torso_fraction=float(cfg.min_torso),
        duplicate_max_distance_torso_lengths=float(
            da_cfg.duplicate_pose_max_distance_torso_lengths
        ),
        max_innovation_torso_lengths=max_innov,
        min_margin_torso_lengths=margin_min,
        max_observation_gap_s=max_gap,
        velocity_ema_alpha=0.5,
        velocity_max_dt_s=0.60,
        scale_window=15,
        scale_weight=0.35,
        shot_cut_max_frame_gap_s=shot_cut_max_gap,
        shot_cut_jump_torso_lengths=shot_cut_min_disp,
        shot_cut_jump_fraction=0.60,
        max_tracks=2,
        max_history_frames=None,
        allow_unanchored_post_cut_rebind=False,
    )
    mc_anchors = [
        TrackAnchor(
            slot=a.dancer_id,
            timestamp=float(a.timestamp),
            frame_index=a.frame_index,
            hip_xy=a.hip_xy,
            pose_index=a.pose_index,
        )
        for a in (anchors or [])
    ]
    mc_result = track_sequence(
        sorted_obs,
        session_id="couple-tracking",
        config=mc_cfg,
        anchors=mc_anchors,
        analysis_region=analysis_region,
    )

    diagnostics: list[dict[str, Any]] = [dict(d) for d in mc_result.diagnostics]
    paired_frames: list[PairedFrameSample] = []
    for tf in mc_result.frames:
        obs_a = next((tr for tr in tf.tracks if tr.slot == "A"), None)
        obs_b = next((tr for tr in tf.tracks if tr.slot == "B"), None)
        sample_a = (
            _make_sample(
                tf.timestamp,
                tf.frame_index,
                _to_pose_candidate(obs_a.candidate),
                innovation=obs_a.innovation,
                margin=obs_a.margin,
                pose_origin_policy=origin_policy,
            )
            if obs_a is not None
            else None
        )
        sample_b = (
            _make_sample(
                tf.timestamp,
                tf.frame_index,
                _to_pose_candidate(obs_b.candidate),
                innovation=obs_b.innovation,
                margin=obs_b.margin,
                pose_origin_policy=origin_policy,
            )
            if obs_b is not None
            else None
        )
        paired_frames.append(
            PairedFrameSample(
                timestamp=tf.timestamp,
                frame_index=tf.frame_index,
                width=tf.width,
                height=tf.height,
                dancer_a=sample_a,
                dancer_b=sample_b,
                pair_torso_eligible=bool(
                    sample_a is not None
                    and sample_a.torso_eligible
                    and sample_b is not None
                    and sample_b.torso_eligible
                ),
                pair_hip_eligible=bool(
                    sample_a is not None
                    and sample_a.hip_eligible
                    and sample_b is not None
                    and sample_b.hip_eligible
                ),
                shot_cut=tf.shot_cut,
                identity_break=tf.identity_break,
            )
        )

    fixed_a = _fixed_scale_for_track([f.dancer_a for f in paired_frames], baseline_passages)
    fixed_b = _fixed_scale_for_track([f.dancer_b for f in paired_frames], baseline_passages)
    fixed_pair = (
        0.5 * (fixed_a + fixed_b)
        if fixed_a is not None and fixed_b is not None
        else (fixed_a or fixed_b)
    )

    min_scale_ratio = float(da_cfg.fixed_scale_min_ratio)
    max_scale_ratio = float(da_cfg.fixed_scale_max_ratio)
    adjusted_frames: list[PairedFrameSample] = []
    for pf in paired_frames:
        adj_a = _enforce_fixed_scale_eligibility(
            pf.dancer_a, fixed_a, min_ratio=min_scale_ratio, max_ratio=max_scale_ratio
        )
        adj_b = _enforce_fixed_scale_eligibility(
            pf.dancer_b, fixed_b, min_ratio=min_scale_ratio, max_ratio=max_scale_ratio
        )
        adjusted_frames.append(
            PairedFrameSample(
                timestamp=pf.timestamp,
                frame_index=pf.frame_index,
                width=pf.width,
                height=pf.height,
                dancer_a=adj_a,
                dancer_b=adj_b,
                pair_torso_eligible=bool(adj_a and adj_a.torso_eligible and adj_b and adj_b.torso_eligible),
                pair_hip_eligible=bool(adj_a and adj_a.hip_eligible and adj_b and adj_b.hip_eligible),
                shot_cut=pf.shot_cut,
                identity_break=pf.identity_break,
            )
        )

    previews: list[CandidatePreview] = []
    for did, getter in (("A", lambda p: p.dancer_a), ("B", lambda p: p.dancer_b)):
        samples_d = [getter(p) for p in adjusted_frames if getter(p) is not None and getter(p).hip_px is not None]
        if samples_d:
            rep = next((s for s in samples_d if s.torso_eligible), samples_d[0])
            w = max(1, adjusted_frames[0].width - 1)
            h = max(1, adjusted_frames[0].height - 1)
            assert rep.hip_px is not None
            hip_norm = (rep.hip_px[0] / w, -rep.hip_px[1] / h)
            sh_norm = (
                (rep.shoulder_px[0] / w, -rep.shoulder_px[1] / h)
                if rep.shoulder_px is not None
                else None
            )
            previews.append(
                CandidatePreview(
                    candidate_id=did,
                    pose_index=rep.pose_index or 0,
                    timestamp=rep.timestamp,
                    frame_index=rep.frame_index,
                    hip_xy=hip_norm,
                    shoulder_xy=sh_norm,
                    torso_length_px=rep.torso_length_px,
                    bbox=(
                        max(0.0, hip_norm[0] - 0.12),
                        max(0.0, hip_norm[1] - 0.28),
                        min(1.0, hip_norm[0] + 0.12),
                        min(1.0, hip_norm[1] + 0.28),
                    ),
                    eligible_duration_s=0.0,
                    coverage=len(samples_d) / max(1, len(adjusted_frames)),
                )
            )

    return CoupleTrackingOutput(
        frames=adjusted_frames,
        fixed_scale_a_px=fixed_a,
        fixed_scale_b_px=fixed_b,
        fixed_pair_scale_px=fixed_pair,
        diagnostics=diagnostics,
        candidate_previews=previews,
    )


def extract_single_target_observations(
    observations: list[tuple[int, FrameObservation]],
    cfg: Config,
    *,
    anchor: DancerAnchor | None = None,
    analysis_region: dict[str, float] | None = None,
) -> list[tuple[int, FrameObservation]]:
    """Filter multi-person observations down to one tracked primary dancer for Single mode."""
    anchors = [DancerAnchor(
        dancer_id="A",
        timestamp=anchor.timestamp,
        frame_index=anchor.frame_index,
        hip_xy=anchor.hip_xy,
        pose_index=anchor.pose_index,
    )] if anchor is not None else None

    if (
        anchors is None
        and analysis_region is None
        and all(len(obs.poses) <= 1 for _, obs in observations)
    ):
        # Preserve strictly single-pose clips untouched when no manual anchors or region were given.
        return list(observations)

    tracked = track_couple_frames(observations, cfg, analysis_region=analysis_region, anchors=anchors)
    use_b = False
    if anchor is not None and anchor.dancer_id == "B":
        use_b = True
    elif anchor is None:
        count_a = sum(1 for pf in tracked.frames if pf.dancer_a is not None and pf.dancer_a.torso_eligible)
        count_b = sum(1 for pf in tracked.frames if pf.dancer_b is not None and pf.dancer_b.torso_eligible)
        use_b = count_b > count_a

    obs_by_key = {(idx, obs.timestamp): obs for idx, obs in observations}
    out: list[tuple[int, FrameObservation]] = []
    for pf in tracked.frames:
        chosen = pf.dancer_b if use_b else pf.dancer_a
        orig = obs_by_key.get((pf.frame_index, pf.timestamp))
        width = orig.width if orig is not None else pf.width
        height = orig.height if orig is not None else pf.height
        if chosen is not None and chosen.raw_pose is not None:
            worlds = [chosen.world_pose] if chosen.world_pose is not None else []
            out.append(
                (
                    pf.frame_index,
                    FrameObservation(
                        pf.timestamp,
                        width,
                        height,
                        [chosen.raw_pose],
                        worlds,
                        [chosen.pose_origin],
                    ),
                )
            )
        else:
            out.append((pf.frame_index, FrameObservation(pf.timestamp, width, height, [], [])))
    return out


def _pose_torso_mid_norm(pose: dict[str, Landmark], conf: float) -> tuple[float, float] | None:
    keys = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    pts = [pose.get(k) for k in keys]
    if not all(reliable(p, conf) and p is not None for p in pts):
        return None
    valid_pts = [p for p in pts if p is not None]
    return (
        sum(float(p.x) for p in valid_pts) / 4.0,
        sum(float(p.y) for p in valid_pts) / 4.0,
    )


def _translate_pose(
    pose: dict[str, Landmark],
    dx: float,
    dy: float,
    *,
    origin: PoseOrigin = "propagated",
) -> dict[str, Landmark]:
    return {
        name: replace(lm, x=float(lm.x) + dx, y=float(lm.y) + dy, origin=origin)
        for name, lm in pose.items()
    }


def _wide_ankle_span_for_pair(pose: dict[str, Landmark], confidence: float) -> bool:
    lh, rh = pose.get("left_hip"), pose.get("right_hip")
    la, ra = pose.get("left_ankle"), pose.get("right_ankle")
    if not (reliable(lh, confidence) and reliable(rh, confidence) and lh is not None and rh is not None):
        return False
    if not (reliable(la, confidence) and reliable(ra, confidence) and la is not None and ra is not None):
        return False
    hip_span = max(0.02, abs(float(la.x) * 0.0 + float(lh.x) - float(rh.x)))
    ankle_span = abs(float(la.x) - float(ra.x))
    return ankle_span > 1.45 * hip_span


def _mp_landmarks_to_pose(
    landmarks: Any,
    *,
    crop_x0: float = 0.0,
    crop_y0: float = 0.0,
    crop_w: float = 1.0,
    crop_h: float = 1.0,
    origin: PoseOrigin = "crop_detected",
) -> dict[str, Landmark]:
    return {
        name: Landmark(
            crop_x0 + float(landmarks[i].x) * crop_w,
            crop_y0 + float(landmarks[i].y) * crop_h,
            float(landmarks[i].visibility),
            float(landmarks[i].presence),
            float(getattr(landmarks[i], "z", 0.0) or 0.0),
            origin=origin,
        )
        for name, i in NAMES.items()
    }


def _pose_head_x(pose: dict[str, Landmark], conf: float) -> float | None:
    nose = pose.get("nose")
    if reliable(nose, conf) and nose is not None:
        return float(nose.x)
    ears = [pose.get(k) for k in ("left_ear", "right_ear")]
    rel = [float(e.x) for e in ears if reliable(e, conf) and e is not None]
    if rel:
        return sum(rel) / len(rel)
    return None


def resolve_close_embrace_frame_poses(
    image: np.ndarray,
    primary_pose: dict[str, Landmark],
    detector: Any,
    width: int,
    height: int,
    cfg: Config,
) -> list[dict[str, Landmark]]:
    """Split a merged close-embrace single detection into left/right dancer poses when valid.

    In close embrace, MediaPipe's single-stage detector can merge both bodies into one pose.
    This helper crops tightly around the primary detection (eliminating mirror reflections or
    distant bystanders) and masks the right/left half of the torso midline before running
    ``detector`` in IMAGE mode, accepting two poses only when strict anatomical gates pass.
    """
    import cv2
    import mediapipe as mp

    conf = float(cfg.confidence)
    l_sh, r_sh = primary_pose.get("left_shoulder"), primary_pose.get("right_shoulder")
    l_hip, r_hip = primary_pose.get("left_hip"), primary_pose.get("right_hip")
    if not (
        reliable(l_sh, conf) and reliable(r_sh, conf) and reliable(l_hip, conf) and reliable(r_hip, conf)
        and l_sh is not None and r_sh is not None and l_hip is not None and r_hip is not None
    ):
        return [primary_pose]

    sh_x = 0.5 * (float(l_sh.x) + float(r_sh.x))
    sh_y = 0.5 * (float(l_sh.y) + float(r_sh.y))
    hip_x = 0.5 * (float(l_hip.x) + float(r_hip.x))
    hip_y = 0.5 * (float(l_hip.y) + float(r_hip.y))
    torso_px = math.hypot((sh_x - hip_x) * width, (sh_y - hip_y) * height)
    min_torso_px = max(12.0, 0.5 * float(cfg.min_torso) * max(1, height))
    if not math.isfinite(torso_px) or torso_px < min_torso_px:
        return [primary_pose]

    cx = 0.5 * (sh_x + hip_x)
    ys = [
        float(lm.y)
        for lm in primary_pose.values()
        if math.isfinite(lm.y) and (lm.visibility is None or lm.visibility >= 0.4)
    ]
    top_y = max(0.0, (min(ys) if ys else min(sh_y, hip_y)) - 0.08)
    bot_y = min(1.0, (max(ys) if ys else max(sh_y, hip_y)) + 0.05)

    # Crop tightly around the embrace cluster so mirrors / distant passers-by cannot leak into masked runs.
    roi_half_x = max(0.14, 1.8 * torso_px / max(1, width))
    cx0 = max(0.0, cx - roi_half_x)
    cx1 = min(1.0, cx + roi_half_x)
    px0, px1 = int(cx0 * width), math.ceil(cx1 * width)
    py0, py1 = int(top_y * height), math.ceil(bot_y * height)
    if px1 - px0 < 32 or py1 - py0 < 48:
        return [primary_pose]

    crop_rgb = cv2.cvtColor(image[py0:py1, px0:px1], cv2.COLOR_BGR2RGB)
    cw = max(1, px1 - px0)
    ch = max(1, py1 - py0)
    crop_x0 = px0 / max(1, width)
    crop_y0 = py0 / max(1, height)
    crop_w = cw / max(1, width)
    crop_h = ch / max(1, height)

    mid_crop_x = max(2, min(cw - 2, round(((cx - crop_x0) / max(1e-6, crop_w)) * cw)))
    span_px = max(12, round((1.3 * torso_px / max(1, width)) * width))

    m_left = crop_rgb.copy()
    m_left[:, min(cw, mid_crop_x + 2):min(cw, mid_crop_x + span_px)] = 128
    rl = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=m_left))

    m_right = crop_rgb.copy()
    m_right[:, max(0, mid_crop_x - span_px):max(0, mid_crop_x - 2)] = 128
    rr = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=m_right))

    if not getattr(rl, "pose_landmarks", None) or not getattr(rr, "pose_landmarks", None):
        return [primary_pose]

    pose_l = _mp_landmarks_to_pose(rl.pose_landmarks[0], crop_x0=crop_x0, crop_y0=crop_y0, crop_w=crop_w, crop_h=crop_h)
    pose_r = _mp_landmarks_to_pose(rr.pose_landmarks[0], crop_x0=crop_x0, crop_y0=crop_y0, crop_w=crop_w, crop_h=crop_h)

    cand_l = extract_pose_candidate(0, pose_l, None, width, height, cfg)
    cand_r = extract_pose_candidate(1, pose_r, None, width, height, cfg)
    if (
        not cand_l.torso_eligible
        or not cand_r.torso_eligible
        or cand_l.hip_norm is None
        or cand_r.hip_norm is None
        or cand_l.hip_px is None
        or cand_r.hip_px is None
        or cand_l.shoulder_px is None
        or cand_r.shoulder_px is None
        or cand_l.torso_length_px is None
        or cand_r.torso_length_px is None
    ):
        return [primary_pose]

    hlx = cand_l.hip_norm[0]
    hrx = cand_r.hip_norm[0]
    if not (hlx < cx < hrx):
        return [primary_pose]

    mean_tl = 0.5 * (cand_l.torso_length_px + cand_r.torso_length_px)
    if mean_tl < 1.0:
        return [primary_pose]
    ratio = cand_l.torso_length_px / cand_r.torso_length_px
    if not (0.72 <= ratio <= 1.38):
        return [primary_pose]

    hip_sep_tl = (cand_r.hip_px[0] - cand_l.hip_px[0]) / mean_tl
    sh_sep_tl = (cand_r.shoulder_px[0] - cand_l.shoulder_px[0]) / mean_tl
    if not (0.38 <= hip_sep_tl <= 1.45 and 0.32 <= sh_sep_tl <= 1.45):
        return [primary_pose]

    tilt_l = abs(math.degrees(math.atan2(cand_l.shoulder_px[0] - cand_l.hip_px[0], cand_l.shoulder_px[1] - cand_l.hip_px[1])))
    tilt_r = abs(math.degrees(math.atan2(cand_r.shoulder_px[0] - cand_r.hip_px[0], cand_r.shoulder_px[1] - cand_r.hip_px[1])))
    max_tilt_deg = float(cfg.dancer_analysis.close_embrace_max_tilt_deg)
    if tilt_l > max_tilt_deg or tilt_r > max_tilt_deg:
        return [primary_pose]

    head_lx = _pose_head_x(pose_l, conf)
    head_rx = _pose_head_x(pose_r, conf)
    if (
        head_lx is not None
        and head_rx is not None
        and abs(head_rx - head_lx) * width < 0.015 * mean_tl
        and hip_sep_tl < 0.44
    ):
        return [primary_pose]

    return [pose_l, pose_r]
