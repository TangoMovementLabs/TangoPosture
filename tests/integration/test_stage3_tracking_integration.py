"""Integration tests verifying Stage 3 tracking delegation and identity safety in Community."""

from __future__ import annotations

import math

import movement_core.tracking as mc_tracking
import pytest

from tango_posture.config import Config
from tango_posture.couple.models import DancerAnchor
from tango_posture.couple.tracking import (
    CORE_LANDMARKS,
    canonical_xy,
    track_couple_frames,
)
from tango_posture.domain import FrameObservation, Landmark


def _pose(
    cx: float,
    cy: float = 0.50,
    *,
    shoulder_w: float = 0.08,
    torso_h: float = 0.24,
) -> dict[str, Landmark]:
    sy = cy - torso_h * 0.5
    hy = cy + torso_h * 0.5
    return {
        "nose": Landmark(cx, sy - 0.08, 0.98, 0.98),
        "left_ear": Landmark(cx - 0.02, sy - 0.08, 0.96, 0.96),
        "right_ear": Landmark(cx + 0.02, sy - 0.08, 0.96, 0.96),
        "left_shoulder": Landmark(cx - shoulder_w * 0.5, sy, 0.98, 0.98),
        "right_shoulder": Landmark(cx + shoulder_w * 0.5, sy, 0.98, 0.98),
        "left_hip": Landmark(cx - shoulder_w * 0.45, hy, 0.98, 0.98),
        "right_hip": Landmark(cx + shoulder_w * 0.45, hy, 0.98, 0.98),
        "left_knee": Landmark(cx - 0.03, hy + 0.14, 0.95, 0.95),
        "right_knee": Landmark(cx + 0.03, hy + 0.14, 0.95, 0.95),
        "left_ankle": Landmark(cx - 0.03, hy + 0.28, 0.94, 0.94),
        "right_ankle": Landmark(cx + 0.03, hy + 0.28, 0.94, 0.94),
    }


def test_community_tracking_delegates_to_movement_core(monkeypatch: pytest.MonkeyPatch) -> None:
    assert CORE_LANDMARKS is mc_tracking.CORE_LANDMARKS
    assert canonical_xy is mc_tracking.canonical_xy

    called_configs: list[mc_tracking.TrackingConfig | None] = []
    real_track_sequence = mc_tracking.track_sequence

    def _spy_track_sequence(*args, **kwargs):
        called_configs.append(kwargs.get("config"))
        return real_track_sequence(*args, **kwargs)

    monkeypatch.setattr("tango_posture.couple.tracking.track_sequence", _spy_track_sequence)
    cfg = Config()
    obs_list = [
        (0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)])),
        (1, FrameObservation(0.1, 640, 480, [_pose(0.32), _pose(0.68)])),
    ]
    res = track_couple_frames(obs_list, cfg)
    assert len(res.frames) == 2
    assert len(called_configs) == 1
    assert called_configs[0] is not None
    assert called_configs[0].allow_unanchored_post_cut_rebind is False


def test_shot_cut_prevents_silent_swap_and_sole_b_to_a_rebind() -> None:
    cfg = Config()
    obs_swap: list[tuple[int, FrameObservation]] = []
    for i in range(11):
        frac = i / 10.0
        obs_swap.append(
            (i, FrameObservation(i * 0.1, 640, 480, [_pose(0.30 + 0.40 * frac), _pose(0.70 - 0.40 * frac)]))
        )
    # After 2.0s shot cut, phys_B is on left (0.28) and phys_A is on right (0.72).
    for j in range(4):
        obs_swap.append(
            (11 + j, FrameObservation(3.0 + j * 0.1, 640, 480, [_pose(0.28), _pose(0.72)]))
        )
    res_swap = track_couple_frames(obs_swap, cfg)
    for pf in res_swap.frames[11:]:
        assert pf.identity_break is True
        assert pf.dancer_a is None
        assert pf.dancer_b is None

    # After shot cut with ONLY physical dancer B surviving, slot A must remain unassigned.
    obs_sole_b = [
        (0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)])),
        (1, FrameObservation(2.5, 640, 480, [_pose(0.70)])),
        (2, FrameObservation(2.6, 640, 480, [_pose(0.70)])),
    ]
    res_sole = track_couple_frames(obs_sole_b, cfg)
    assert res_sole.frames[1].shot_cut is True
    for pf in res_sole.frames[1:]:
        assert pf.identity_break is True
        assert pf.dancer_a is None
        assert pf.dancer_b is None


def test_explicit_anchors_reestablish_slots_after_cut_immediate_and_delayed() -> None:
    cfg = Config()
    obs = [
        (0, FrameObservation(0.0, 640, 480, [_pose(0.30), _pose(0.70)])),
        (1, FrameObservation(2.5, 640, 480, [_pose(0.72), _pose(0.28)])),
        (2, FrameObservation(2.6, 640, 480, [_pose(0.72), _pose(0.28)])),
    ]
    # Immediate anchors on cut frame
    res_imm = track_couple_frames(
        obs,
        cfg,
        anchors=[
            DancerAnchor(dancer_id="A", timestamp=2.5, frame_index=1, pose_index=0),
            DancerAnchor(dancer_id="B", timestamp=2.5, frame_index=1, pose_index=1),
        ],
    )
    assert res_imm.frames[1].shot_cut is True
    assert res_imm.frames[1].identity_break is False
    assert res_imm.frames[1].dancer_a is not None and res_imm.frames[1].dancer_a.pose_index == 0
    assert res_imm.frames[1].dancer_b is not None and res_imm.frames[1].dancer_b.pose_index == 1

    # Delayed anchors applied one frame after cut supersede tentative unanchored tracks cleanly
    res_del = track_couple_frames(
        obs + [(3, FrameObservation(2.7, 640, 480, [_pose(0.72), _pose(0.28)]))],
        cfg,
        anchors=[
            DancerAnchor(dancer_id="A", timestamp=2.6, frame_index=2, pose_index=0),
            DancerAnchor(dancer_id="B", timestamp=2.6, frame_index=2, pose_index=1),
        ],
    )
    assert res_del.frames[1].identity_break is True
    assert res_del.frames[2].identity_break is False
    assert res_del.frames[3].identity_break is False
    assert res_del.frames[3].dancer_a is not None and res_del.frames[3].dancer_a.pose_index == 0
    assert res_del.frames[3].dancer_b is not None and res_del.frames[3].dancer_b.pose_index == 1


def test_permuted_giro_with_four_frame_gap_and_single_feasible_ambiguity() -> None:
    cfg = Config()
    cfg.dancer_analysis.max_observation_gap_s = 0.55
    cfg.dancer_analysis.identity_max_innovation_torso_lengths = 1.65
    obs_giro: list[tuple[int, FrameObservation]] = []
    expected_x: dict[int, tuple[float, float]] = {}
    for i in range(25):
        t = i * 0.08
        theta = math.pi - i * (math.pi / 12.0)
        ax, ay = 0.50 + 0.16 * math.cos(theta), 0.50 + 0.08 * math.sin(theta)
        bx, by = 0.50 - 0.16 * math.cos(theta), 0.50 - 0.08 * math.sin(theta)
        expected_x[i] = (ax * 639.0, bx * 639.0)
        if 7 <= i <= 10:
            obs_giro.append((i, FrameObservation(t, 640, 480, [])))
        else:
            pa, pb = _pose(ax, ay), _pose(bx, by)
            poses = [pb, pa] if i % 2 == 1 else [pa, pb]
            if i == 3:
                poses.append(_pose(ax + 0.004, ay + 0.004))
            obs_giro.append((i, FrameObservation(t, 640, 480, poses)))

    res_giro = track_couple_frames(obs_giro, cfg)
    for pf in res_giro.frames:
        if 7 <= pf.frame_index <= 10:
            assert pf.dancer_a is None and pf.dancer_b is None
            continue
        assert pf.dancer_a is not None and pf.dancer_a.hip_px is not None
        assert pf.dancer_b is not None and pf.dancer_b.hip_px is not None
        exp_a, exp_b = expected_x[pf.frame_index]
        assert abs(pf.dancer_a.hip_px[0] - exp_a) < 1e-6
        assert abs(pf.dancer_b.hip_px[0] - exp_b) < 1e-6

    # Single feasible pair whose swapped raw cost violates min_margin raises identity_break
    ambig_cfg = Config()
    ambig_cfg.dancer_analysis.identity_max_innovation_torso_lengths = 1.65
    ambig_cfg.dancer_analysis.identity_margin_torso_lengths = 0.15
    ambig_cfg.dancer_analysis.shot_cut_jump_torso_lengths = 5.0
    ambig_cfg.dancer_analysis.duplicate_pose_max_distance_torso_lengths = 0.05
    res_ambig = track_couple_frames(
        [
            (0, FrameObservation(0.0, 640, 480, [_pose(0.205), _pose(0.785)])),
            (1, FrameObservation(0.1, 640, 480, [_pose(0.4945), _pose(0.5055)])),
        ],
        ambig_cfg,
    )
    assert res_ambig.frames[1].identity_break is True
    assert res_ambig.frames[1].dancer_a is None
    assert res_ambig.frames[1].dancer_b is None
    assert any(d.get("type") == "ambiguous_identity" for d in res_ambig.diagnostics)
