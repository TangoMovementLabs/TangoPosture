"""Integration tests proving TangoPosture routes Slice 1 through MovementCore."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

import cv2
import movement_core
import numpy as np
import pytest

from tango_posture import domain, geometry, quality
from tango_posture.app import runtime_versions
from tango_posture.calibration.measurements import measure_ranges
from tango_posture.config import Config
from tango_posture.metrics import measure
from tango_posture.overlay import draw
from tango_posture.session import Session
from tango_posture.storage import Storage

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "movement_core_slice1_golden.json"
GOLDEN: dict[str, Any] = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_community_facades_bind_identically_to_installed_movement_core() -> None:
    pkg_path = Path(movement_core.__file__).resolve()
    assert "site-packages" in pkg_path.parts
    assert movement_core.__version__ == "0.3.0"
    assert movement_core.CONTRACT_VERSION == "1.0"
    assert movement_core.engine_backend == "rust"
    assert movement_core.native_version == "0.3.0"
    assert Path(movement_core._native.__file__).resolve().is_relative_to(pkg_path.parent)

    assert domain.CONTRACT_VERSION is movement_core.CONTRACT_VERSION
    assert domain.VALID_POSE_ORIGINS is movement_core.VALID_POSE_ORIGINS
    assert domain.Landmark is movement_core.Landmark
    assert domain.FrameObservation is movement_core.FrameObservation
    assert domain.QualityResult is movement_core.QualityResult
    assert domain.normalize_pose_origin is movement_core.normalize_pose_origin
    assert domain.infer_pose_origin is movement_core.infer_pose_origin
    assert domain.tag_pose_origin is movement_core.tag_pose_origin

    assert quality.reliable is movement_core.reliable

    assert geometry.pixel is movement_core.pixel
    assert geometry.wrapped is movement_core.wrapped
    assert geometry.calculate is movement_core.calculate
    assert geometry.torso_axis_alignment is movement_core.torso_axis_alignment


def test_runtime_versions_reports_movement_core() -> None:
    versions = runtime_versions("deadbeef" * 8)
    assert versions["movement-core"] == movement_core.__version__
    assert versions["movement-core"] == "0.3.0"


def test_movement_core_library_only_and_concurrent_host_isolation() -> None:
    dist = distribution("movement-core")
    assert list(dist.entry_points) == []

    requires = list(dist.requires or [])
    base_reqs = [
        req.split(";", 1)[0].strip()
        for req in requires
        if "extra ==" not in req
    ]
    assert len(base_reqs) == 1
    assert base_reqs[0].lower().startswith("numpy")

    pkg_dir = Path(movement_core.__file__).resolve().parent
    assert not (pkg_dir / "__main__.py").exists()

    def run_slice1_kernel(step_idx: int) -> dict[str, Any]:
        step = GOLDEN["synthetic_sequence"][step_idx]
        expected_origin: domain.PoseOrigin = "crop_detected" if step_idx == 4 else "detected"
        raw_pose = {
            joint: movement_core.Landmark(
                x=float(lm["x"]),
                y=float(lm["y"]),
                visibility=float(lm["visibility"]),
                presence=float(lm["presence"]),
            )
            for joint, lm in step["poses"][0].items()
        }
        pose = movement_core.tag_pose_origin(raw_pose, expected_origin)
        width, height = (
            (1280, 720) if step_idx == 4 else (int(step["width"]), int(step["height"]))
        )
        obs = movement_core.FrameObservation(
            timestamp=float(step["timestamp"]),
            width=width,
            height=height,
            poses=[pose],
        )
        ls = obs.poses[0]["left_shoulder"]
        lh = obs.poses[0]["left_hip"]
        le = obs.poses[0]["left_ear"]
        axis = movement_core.torso_axis_alignment(obs.poses[0], obs.width, obs.height, 0.5)
        calc = movement_core.calculate(
            movement_core.pixel(le, obs.width, obs.height),
            movement_core.pixel(ls, obs.width, obs.height),
            movement_core.pixel(lh, obs.width, obs.height),
            "right",
        )
        return {
            "step_idx": step_idx,
            "reliable": movement_core.reliable(ls, 0.5),
            "wrapped": movement_core.wrapped(359.0),
            "tilt": None if axis is None else round(axis[0], 12),
            "head_forward": round(calc["head_forward"], 12),
            "origin": obs.pose_origin_at(0),
        }

    seq_0 = run_slice1_kernel(0)
    seq_4 = run_slice1_kernel(4)
    assert seq_0["head_forward"] != seq_4["head_forward"]
    assert seq_0["origin"] == "detected"
    assert seq_4["origin"] == "crop_detected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        concurrent = list(pool.map(run_slice1_kernel, [0, 4, 0, 4]))
    assert concurrent == [seq_0, seq_4, seq_0, seq_4]
    assert seq_0["reliable"] is True
    assert seq_0["wrapped"] == -1.0

    # Confirm MovementCore does not pull heavyweight vision deps on its own metadata
    forbidden_core_deps = {"mediapipe", "opencv-python", "pyside6", "pydantic", "torch"}
    declared_names = {
        r.split(";")[0].split("<")[0].split(">")[0].split("=")[0].strip().lower()
        for r in base_reqs
    }
    assert not (forbidden_core_deps & declared_names)
    assert "movement_core" in sys.modules


def test_production_paths_consume_movement_core_objects_end_to_end(
    tmp_path: Path, reference: Any, cfg: Config
) -> None:
    db = Storage(tmp_path)
    try:
        db.save_calibration(reference)
        session = Session(reference, cfg, db, 0.0, "synthetic", runtime_versions("test"))
        for step in GOLDEN["synthetic_sequence"]:
            poses = [
                {
                    joint: movement_core.Landmark(
                        x=float(lm["x"]),
                        y=float(lm["y"]),
                        visibility=float(lm["visibility"]),
                        presence=float(lm["presence"]),
                    )
                    for joint, lm in pose_dict.items()
                }
                for pose_dict in step["poses"]
            ]
            obs = movement_core.FrameObservation(
                float(step["timestamp"]),
                int(step["width"]),
                int(step["height"]),
                poses,
            )
            measured = measure(obs, cfg)
            ranges_obs = measure_ranges(obs, cfg)
            expected_side = step["expected_measure_side"]
            for key, exp_val in expected_side["values"].items():
                if exp_val is None:
                    assert measured.values[key] is None
                else:
                    assert measured.values[key] == pytest.approx(float(exp_val), abs=1e-9)
            if len(poses) == 1:
                axis = movement_core.torso_axis_alignment(
                    poses[0], obs.width, obs.height, cfg.confidence
                )
                if axis is not None:
                    assert ranges_obs.values["torso_axis_tilt"] == pytest.approx(
                        abs(axis[0]), abs=1e-9
                    )
            session.update(measured)

        summary = session.finish(2.0)
        export_dir = db.export(session.id, tmp_path / "exports")
        exported = json.loads((export_dir / "summary.json").read_text(encoding="utf-8"))
        assert exported["summary"] == summary

        # Verify overlay rendering uses MovementCore torso_axis_alignment end to end
        step0_pose = {
            joint: movement_core.Landmark(**lm)
            for joint, lm in GOLDEN["synthetic_sequence"][0]["poses"][0].items()
        }
        rendered = draw(
            np.zeros((480, 640, 3), dtype=np.uint8),
            movement_core.FrameObservation(0.0, 640, 480, [step0_pose]),
            False,
            [],
            "",
            cfg.confidence,
            verbose_skeleton=False,
        )
        assert isinstance(rendered, np.ndarray)
        assert rendered.shape == (940, 960, 3)
        assert cv2.countNonZero(cv2.cvtColor(rendered, cv2.COLOR_BGR2GRAY)) > 0
    finally:
        db.close()
