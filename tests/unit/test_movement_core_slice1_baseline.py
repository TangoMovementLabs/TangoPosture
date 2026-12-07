"""Behavioral baseline characterization tests for MovementCore Slice 1 (CORE-02).

Captures exact discrete contracts, numerical tolerances, missing/degenerate handling,
end-to-end integration parity, and documented pre-existing quirks prior to extracting
Slice 1 (`domain`, `quality`, and pure 2D `geometry` primitives) into MovementCore.
"""

from __future__ import annotations

import csv
import json
import math
import socket
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from tango_posture.calibration.measurements import measure_ranges
from tango_posture.config import Config
from tango_posture.domain import (
    VALID_POSE_ORIGINS,
    FrameObservation,
    Landmark,
    PoseOrigin,
    QualityResult,
    infer_pose_origin,
    normalize_pose_origin,
    tag_pose_origin,
)
from tango_posture.geometry import (
    PoseSmoother,
    calculate,
    pixel,
    torso_axis_alignment,
    wrapped,
)
from tango_posture.metrics import measure
from tango_posture.movement import wrapped_angle_diff
from tango_posture.overlay import draw
from tango_posture.quality import reliable
from tango_posture.session import Session
from tango_posture.storage import Storage

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "movement_core_slice1_golden.json"
GOLDEN: dict[str, Any] = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

GEOM_ABS_TOL = float(GOLDEN["metadata"]["tolerances"]["calculate"]["abs"])
GEOM_REL_TOL = float(GOLDEN["metadata"]["tolerances"]["calculate"]["rel"])
WRAPPED_ABS_TOL = float(GOLDEN["metadata"]["tolerances"]["wrapped"]["abs"])
SESSION_ABS_TOL = float(GOLDEN["metadata"]["tolerances"]["measure_and_session"]["abs"])
SESSION_REL_TOL = float(GOLDEN["metadata"]["tolerances"]["measure_and_session"]["rel"])


def _landmark_from_dict(payload: dict[str, Any] | None) -> Landmark | None:
    if payload is None:
        return None
    return Landmark(
        x=float(payload["x"]),
        y=float(payload["y"]),
        visibility=None if payload.get("visibility") is None else float(payload["visibility"]),
        presence=None if payload.get("presence") is None else float(payload["presence"]),
        z=None if payload.get("z") is None else float(payload["z"]),
        origin=payload.get("origin", "detected"),
    )


def _pose_from_dict(raw_pose: dict[str, dict[str, Any]]) -> dict[str, Landmark]:
    pose: dict[str, Landmark] = {}
    for joint, payload in raw_pose.items():
        lm = _landmark_from_dict(payload)
        assert lm is not None
        pose[joint] = lm
    return pose


def _valid_torso_pose() -> dict[str, Landmark]:
    return {
        "left_shoulder": Landmark(0.45, 0.25, 0.9, 0.9),
        "right_shoulder": Landmark(0.65, 0.25, 0.9, 0.9),
        "left_hip": Landmark(0.35, 0.65, 0.9, 0.9),
        "right_hip": Landmark(0.55, 0.65, 0.9, 0.9),
    }


# ---------------------------------------------------------------------------
# 1. Domain contracts & pose-origin helpers
# ---------------------------------------------------------------------------


def test_pose_origin_constants_and_normalization() -> None:
    assert VALID_POSE_ORIGINS == frozenset(
        {"detected", "crop_detected", "propagated", "display_interpolated"}
    )
    for origin in ("detected", "crop_detected", "propagated", "display_interpolated"):
        assert normalize_pose_origin(origin) == origin
    assert normalize_pose_origin("unknown_origin") == "detected"
    assert normalize_pose_origin(None) == "detected"
    assert normalize_pose_origin(123) == "detected"
    assert normalize_pose_origin("invalid", default="propagated") == "propagated"


def test_landmark_frozen_defaults_and_tag_pose_origin() -> None:
    lm = Landmark(0.25, 0.75)
    assert lm.visibility is None
    assert lm.presence is None
    assert lm.z is None
    assert lm.origin == "detected"
    with pytest.raises(FrozenInstanceError):
        lm.x = 0.5  # type: ignore[misc]

    original = {
        "nose": Landmark(0.5, 0.2, visibility=0.95, presence=0.91, z=-0.12, origin="detected"),
        "left_hip": Landmark(0.45, 0.6, visibility=0.88, presence=0.84, z=0.05, origin="detected"),
    }
    tagged = tag_pose_origin(original, "propagated")
    assert tagged is not original
    assert original["nose"].origin == "detected"
    assert tagged["nose"].origin == "propagated"
    assert tagged["nose"].x == 0.5
    assert tagged["nose"].y == 0.2
    assert tagged["nose"].visibility == 0.95
    assert tagged["nose"].presence == 0.91
    assert tagged["nose"].z == -0.12
    assert tagged["left_hip"].origin == "propagated"


def test_infer_pose_origin_precedence_and_fallbacks() -> None:
    assert infer_pose_origin(None) == "detected"
    assert infer_pose_origin({}) == "detected"
    assert infer_pose_origin({}, default="crop_detected") == "crop_detected"

    pure_interp = {
        "nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="display_interpolated"),
        "left_hip": Landmark(0.5, 0.6, 0.9, 0.9, origin="display_interpolated"),
    }
    assert infer_pose_origin(pure_interp) == "display_interpolated"

    mixed_det_interp = {
        "nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="display_interpolated"),
        "left_hip": Landmark(0.5, 0.6, 0.9, 0.9, origin="detected"),
    }
    assert infer_pose_origin(mixed_det_interp) == "detected"

    mixed_crop_det = {
        "nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="detected"),
        "left_hip": Landmark(0.5, 0.6, 0.9, 0.9, origin="crop_detected"),
    }
    assert infer_pose_origin(mixed_crop_det) == "crop_detected"

    mixed_all = {
        "nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="display_interpolated"),
        "left_shoulder": Landmark(0.45, 0.35, 0.9, 0.9, origin="detected"),
        "right_shoulder": Landmark(0.55, 0.35, 0.9, 0.9, origin="crop_detected"),
        "left_hip": Landmark(0.45, 0.6, 0.9, 0.9, origin="propagated"),
    }
    assert infer_pose_origin(mixed_all) == "propagated"


def test_frame_observation_and_quality_result_contracts() -> None:
    pose_prop = {"nose": Landmark(0.5, 0.2, 0.9, 0.9, origin="propagated")}
    pose_det = {"nose": Landmark(0.6, 0.2, 0.9, 0.9, origin="detected")}
    obs_implicit = FrameObservation(1.25, 640, 480, [pose_prop, pose_det])
    assert obs_implicit.world_poses == []
    assert obs_implicit.pose_origins == []
    assert obs_implicit.pose_origin_at(0) == "propagated"
    assert obs_implicit.pose_origin_at(1) == "detected"
    assert obs_implicit.pose_origin_at(2) == "detected"
    assert obs_implicit.pose_origin_at(-1) == "detected"

    explicit_origins: list[PoseOrigin] = ["crop_detected"]
    obs_explicit = FrameObservation(
        1.5, 640, 480, [pose_prop, pose_det], pose_origins=explicit_origins
    )
    assert obs_explicit.pose_origin_at(0) == "crop_detected"
    assert obs_explicit.pose_origin_at(1) == "detected"

    qr = QualityResult(True)
    assert qr.valid is True
    assert qr.reason == ""
    assert qr.view_width is None
    with pytest.raises(FrozenInstanceError):
        qr.valid = False  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 2. Quality gate (reliable)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", GOLDEN["reliable_cases"], ids=lambda c: c["name"])
def test_reliable_golden_cases(case: dict[str, Any]) -> None:
    lm = _landmark_from_dict(case["landmark"])
    assert reliable(lm, float(case["confidence"])) is case["expected"]


@pytest.mark.parametrize("field", ["x", "y", "visibility", "presence"])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_reliable_rejects_nonfinite_fields(field: str, bad_val: float) -> None:
    kwargs: dict[str, Any] = {"x": 0.5, "y": 0.5, "visibility": 0.9, "presence": 0.9}
    kwargs[field] = bad_val
    assert reliable(Landmark(**kwargs), 0.7) is False


# ---------------------------------------------------------------------------
# 3. Pure 2D geometry (pixel, wrapped, calculate, torso_axis_alignment)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    GOLDEN["pixel_cases"],
    ids=lambda c: f"{c['x']},{c['y']}@{c['width']}x{c['height']}",
)
def test_pixel_golden_cases(case: dict[str, Any]) -> None:
    out = pixel(Landmark(float(case["x"]), float(case["y"]), 0.99, 0.99), case["width"], case["height"])
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float64
    assert out.shape == (2,)
    np.testing.assert_allclose(
        out,
        np.array(case["expected"], dtype=float),
        rtol=float(GOLDEN["metadata"]["tolerances"]["pixel"]["rel"]),
        atol=float(GOLDEN["metadata"]["tolerances"]["pixel"]["abs"]),
    )


@pytest.mark.parametrize("case", GOLDEN["wrapped_cases"], ids=lambda c: str(c["input"]))
def test_wrapped_golden_cases(case: dict[str, Any]) -> None:
    result = wrapped(float(case["input"]))
    assert -180.0 <= result < 180.0
    assert result == pytest.approx(float(case["expected"]), abs=WRAPPED_ABS_TOL)


@pytest.mark.parametrize("case", GOLDEN["calculate_cases"], ids=lambda c: c["name"])
def test_calculate_golden_cases_and_invariance(case: dict[str, Any]) -> None:
    ear = np.array(case["ear"], dtype=float)
    shoulder = np.array(case["shoulder"], dtype=float)
    hip = np.array(case["hip"], dtype=float)
    out = calculate(ear, shoulder, hip, case["facing"])
    assert set(out.keys()) == {"head_forward", "head_inclination", "trunk_inclination"}
    for key, expected_val in case["expected"].items():
        assert out[key] == pytest.approx(expected_val, abs=GEOM_ABS_TOL, rel=GEOM_REL_TOL)

    # Translation and uniform scale invariance
    shifted_scaled = [pt * 2.5 + np.array([-120.0, 340.0]) for pt in (ear, shoulder, hip)]
    out_scaled = calculate(*shifted_scaled, case["facing"])
    for key, val in out.items():
        assert out_scaled[key] == pytest.approx(val, abs=GEOM_ABS_TOL, rel=GEOM_REL_TOL)


@pytest.mark.parametrize(
    "ear,shoulder,hip,match",
    [
        ([0.0, 60.0], [0.0, 0.0], [0.0, 0.0], "Nonfinite or degenerate geometry"),
        ([0.0, 0.0], [0.0, 0.0], [0.0, -200.0], "Degenerate shoulder-to-ear segment"),
        ([float("nan"), 60.0], [0.0, 0.0], [0.0, -200.0], "Nonfinite or degenerate geometry"),
        ([0.0, 60.0], [float("inf"), 0.0], [0.0, -200.0], "Nonfinite or degenerate geometry"),
        ([0.0, 60.0], [0.0, 0.0], [0.0, float("-inf")], "Nonfinite or degenerate geometry"),
    ],
)
def test_calculate_degenerate_and_nonfinite_errors(
    ear: list[float], shoulder: list[float], hip: list[float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        calculate(
            np.array(ear, dtype=float),
            np.array(shoulder, dtype=float),
            np.array(hip, dtype=float),
            "right",
        )


@pytest.mark.parametrize("case", GOLDEN["torso_axis_cases"], ids=lambda c: c["name"])
def test_torso_axis_alignment_golden_cases(case: dict[str, Any]) -> None:
    pose = _pose_from_dict(case["pose"])
    result = torso_axis_alignment(
        pose, int(case["width"]), int(case["height"]), confidence=float(case["confidence"])
    )
    assert result is not None
    tilt, sh_mid, hip_mid = result
    exp = case["expected"]
    assert tilt == pytest.approx(float(exp["tilt_degrees"]), abs=GEOM_ABS_TOL, rel=GEOM_REL_TOL)
    assert sh_mid.x == pytest.approx(float(exp["shoulder_mid"][0]), abs=GEOM_ABS_TOL)
    assert sh_mid.y == pytest.approx(float(exp["shoulder_mid"][1]), abs=GEOM_ABS_TOL)
    assert hip_mid.x == pytest.approx(float(exp["hip_mid"][0]), abs=GEOM_ABS_TOL)
    assert hip_mid.y == pytest.approx(float(exp["hip_mid"][1]), abs=GEOM_ABS_TOL)
    assert sh_mid.visibility is None and sh_mid.presence is None and sh_mid.origin == "detected"
    assert hip_mid.visibility is None and hip_mid.presence is None and hip_mid.origin == "detected"


@pytest.mark.parametrize("width,height", [(0, 480), (1, 480), (640, 0), (640, 1), (-10, 480)])
def test_torso_axis_alignment_invalid_dimensions_return_none(width: int, height: int) -> None:
    assert torso_axis_alignment(_valid_torso_pose(), width, height) is None


def test_torso_axis_alignment_confidence_and_degenerate_boundaries() -> None:
    pose = _valid_torso_pose()
    pose["left_shoulder"] = Landmark(0.45, 0.25, 0.5, 0.5)
    assert torso_axis_alignment(pose, 640, 480, confidence=0.5) is not None
    pose["left_shoulder"] = Landmark(0.45, 0.25, 0.5 - 1e-6, 0.5)
    assert torso_axis_alignment(pose, 640, 480, confidence=0.5) is None

    # Torso pixel length < 1.0 px must return None (never 0.0)
    tiny_pose = {
        "left_shoulder": Landmark(0.5, 0.5, 0.9, 0.9),
        "right_shoulder": Landmark(0.5, 0.5, 0.9, 0.9),
        "left_hip": Landmark(0.5, 0.501, 0.9, 0.9),
        "right_hip": Landmark(0.5, 0.501, 0.9, 0.9),
    }
    assert torso_axis_alignment(tiny_pose, 640, 480) is None


# ---------------------------------------------------------------------------
# 4. End-to-end integration parity (measure, measure_ranges, overlay, Session)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step", GOLDEN["synthetic_sequence"], ids=lambda s: s["name"])
def test_synthetic_sequence_measure_and_ranges_parity(step: dict[str, Any]) -> None:
    poses = [_pose_from_dict(p) for p in step["poses"]]
    frame_obs = FrameObservation(
        float(step["timestamp"]), int(step["width"]), int(step["height"]), poses
    )

    for cfg, key in (
        (Config(), "expected_measure_side"),
        (Config(allow_all_angles=True), "expected_measure_all_angles"),
    ):
        actual = measure(frame_obs, cfg)
        expected = step[key]
        assert actual.timestamp == float(step["timestamp"])
        if expected["view_width"] is None:
            assert actual.view_width is None
        else:
            assert actual.view_width == pytest.approx(
                float(expected["view_width"]), abs=SESSION_ABS_TOL, rel=SESSION_REL_TOL
            )
        for metric, exp_val in expected["values"].items():
            act_val = actual.values[metric]
            if exp_val is None:
                assert act_val is None
            else:
                assert act_val == pytest.approx(
                    float(exp_val), abs=SESSION_ABS_TOL, rel=SESSION_REL_TOL
                )
            exp_q = expected["quality"][metric]
            act_q = actual.quality[metric]
            assert act_q.valid is exp_q["valid"]
            assert act_q.reason == exp_q["reason"]
            if exp_q["view_width"] is None:
                assert act_q.view_width is None
            else:
                assert act_q.view_width == pytest.approx(
                    float(exp_q["view_width"]), abs=SESSION_ABS_TOL, rel=SESSION_REL_TOL
                )

    actual_ranges = measure_ranges(frame_obs, Config())
    exp_ranges = step["expected_measure_ranges_side"]
    for metric, exp_val in exp_ranges["values"].items():
        act_val = actual_ranges.values[metric]
        if exp_val is None:
            assert act_val is None
        else:
            assert act_val == pytest.approx(
                float(exp_val), abs=SESSION_ABS_TOL, rel=SESSION_REL_TOL
            )
        assert actual_ranges.quality[metric].valid is exp_ranges["quality"][metric]["valid"]
        assert actual_ranges.quality[metric].reason == exp_ranges["quality"][metric]["reason"]

    if len(poses) == 1:
        axis = torso_axis_alignment(poses[0], frame_obs.width, frame_obs.height, Config().confidence)
        if axis is not None:
            assert actual_ranges.values["torso_axis_tilt"] == pytest.approx(
                abs(axis[0]), abs=SESSION_ABS_TOL, rel=SESSION_REL_TOL
            )


@pytest.mark.parametrize(
    "timestamp,width,height",
    [
        (0.0, 0, 480),
        (0.0, 640, 0),
        (0.0, -640, 480),
        (float("nan"), 640, 480),
        (float("inf"), 640, 480),
    ],
)
def test_measure_invalid_frame_geometry_or_timestamp(
    timestamp: float, width: int, height: int
) -> None:
    step0 = GOLDEN["synthetic_sequence"][0]
    poses = [_pose_from_dict(p) for p in step0["poses"]]
    obs = FrameObservation(timestamp, width, height, poses)
    result = measure(obs, Config())
    assert all(v is None for v in result.values.values())
    assert all(
        (not q.valid and q.reason == "Invalid frame geometry or timestamp")
        for q in result.quality.values()
    )


def test_overlay_draw_renders_torso_axis_and_handles_occlusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pose = _valid_torso_pose()
    obs = FrameObservation(0.0, 640, 480, [pose])
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    labels: list[str] = []
    real_text = cv2.putText

    def capture_text(img: Any, text: str, *args: Any, **kwargs: Any) -> Any:
        labels.append(text)
        return real_text(img, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_text)
    rendered = draw(image, obs, False, [], "", 0.5, verbose_skeleton=False)
    assert rendered.shape == (940, 960, 3)
    assert "Torso axis: 18.4 deg" in labels

    # Occluded shoulder must hide torso axis identically to show_vertical_axis=False
    occluded = dict(pose)
    del occluded["left_shoulder"]
    obs_occluded = FrameObservation(0.0, 640, 480, [occluded])
    with_axis = draw(image, obs_occluded, False, [], "", 0.5, verbose_skeleton=False)
    without_axis = draw(
        image, obs_occluded, False, [], "", 0.5, verbose_skeleton=False, show_vertical_axis=False
    )
    np.testing.assert_array_equal(with_axis, without_axis)


def test_synthetic_sequence_session_export_determinism(
    tmp_path: Path, reference: Any, cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def blocked(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Network attempted during offline baseline export")

    monkeypatch.setattr(socket.socket, "connect", blocked)

    def run_once(root: Path) -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]]]:
        db = Storage(root)
        try:
            db.save_calibration(reference)
            session = Session(reference, cfg, db, 0.0, "synthetic", {"slice": "core-02"})
            for step in GOLDEN["synthetic_sequence"]:
                poses = [_pose_from_dict(p) for p in step["poses"]]
                obs = FrameObservation(float(step["timestamp"]), step["width"], step["height"], poses)
                session.update(measure(obs, cfg))
            summary = session.finish(2.0)
            out_dir = db.export(session.id, root / "export")
            exported = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            assert exported["summary"] == summary
            with (out_dir / "observations.csv").open(encoding="utf-8") as fh:
                obs_rows = list(csv.DictReader(fh))
            with (out_dir / "events.csv").open(encoding="utf-8") as fh:
                event_rows = list(csv.DictReader(fh))
            return summary, obs_rows, event_rows
        finally:
            db.close()

    sum_a, obs_a, evt_a = run_once(tmp_path / "run_a")
    sum_b, obs_b, evt_b = run_once(tmp_path / "run_b")
    assert sum_a == sum_b
    strip_ids = lambda rows: [{k: v for k, v in r.items() if k not in {"session_id", "id"}} for r in rows]
    assert strip_ids(obs_a) == strip_ids(obs_b)
    assert strip_ids(evt_a) == strip_ids(evt_b)
    assert any(row["state"] == "UNKNOWN" and row["delta"] == "" for row in obs_a)
    assert sum_a["active_duration"] == pytest.approx(2.0, abs=SESSION_ABS_TOL)


# ---------------------------------------------------------------------------
# 5. Observed pre-existing quirks (characterized, NOT endorsed as ideal)
# ---------------------------------------------------------------------------


class TestObservedPreExistingQuirks:
    """Log known baseline quirks without altering behaviour during CORE-02."""

    def test_wrapped_vs_wrapped_angle_diff_endpoint_convention(self) -> None:
        # geometry.wrapped normalizes into [-180, 180) whereas movement.wrapped_angle_diff
        # returns (-180, 180]. Both behaviors are preserved separately for their callers.
        assert wrapped(180.0) == -180.0
        assert wrapped_angle_diff(180.0, 0.0) == 180.0

    def test_pose_smoother_drops_z_and_resets_origin_on_smoothed_landmark(self) -> None:
        # geometry.py:1044 constructs Landmark(sx, sy, sv, sp), dropping z and resetting
        # origin="detected" when smoothing consecutive valid frames.
        smoother = PoseSmoother(smoothing_sec=0.20, max_gap=0.5)
        p0 = [{"nose": Landmark(0.4, 0.4, 0.9, 0.9, z=-0.25, origin="crop_detected")}]
        p1 = [{"nose": Landmark(0.6, 0.6, 0.9, 0.9, z=-0.30, origin="crop_detected")}]
        out0 = smoother.update(p0, 0.0)
        assert out0[0]["nose"].z == -0.25
        assert out0[0]["nose"].origin == "crop_detected"

        out1 = smoother.update(p1, 0.1)
        assert out1[0]["nose"].z is None
        assert out1[0]["nose"].origin == "detected"

    def test_pixel_vs_torso_axis_scaling_conventions(self) -> None:
        # pixel() scales by (width, height), whereas torso_axis_alignment() uses
        # (width - 1, height - 1) to align with overlay.screen_point().
        pt = pixel(Landmark(1.0, 1.0, 0.9, 0.9), 640, 480)
        assert (pt[0], pt[1]) == (640.0, -480.0)
        pose = {
            "left_shoulder": Landmark(0.5, 0.2, 0.9, 0.9),
            "right_shoulder": Landmark(0.5, 0.2, 0.9, 0.9),
            "left_hip": Landmark(0.4, 0.6, 0.9, 0.9),
            "right_hip": Landmark(0.4, 0.6, 0.9, 0.9),
        }
        res = torso_axis_alignment(pose, 640, 480)
        assert res is not None
        expected_deg = math.degrees(math.atan2(0.1 * 639.0, 0.4 * 479.0))
        assert res[0] == pytest.approx(expected_deg, abs=GEOM_ABS_TOL)
