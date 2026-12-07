"""Integration tests verifying Stage 4 optional MediaPipe provider delegation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import movement_core.pose as mc_pose
import numpy as np
import pytest

from tango_posture.models import model_manifest
from tango_posture.pose.constants import CONNECTIONS, NAMES
from tango_posture.pose.mediapipe_backend import MediaPipeEstimator


def _fake_mp_module() -> Any:
    def _lms() -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                x=0.2 + 0.01 * i,
                y=0.1 + 0.02 * i,
                z=-0.04,
                visibility=0.95,
                presence=0.92,
            )
            for i in range(33)
        ]

    class _Delegate:
        CPU = "CPU"
        GPU = "GPU"

    class _RunningMode:
        VIDEO = "VIDEO"
        IMAGE = "IMAGE"

    class _ImageFormat:
        SRGB = "SRGB"

    class _BaseOptions:
        Delegate = _Delegate

        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _Detector:
        def __init__(self) -> None:
            self.closed = False
            self.timestamps: list[int] = []

        def detect_for_video(self, image: Any, ms: int) -> Any:
            self.timestamps.append(ms)
            return SimpleNamespace(
                pose_landmarks=[_lms()],
                pose_world_landmarks=[_lms()],
            )

        def close(self) -> None:
            self.closed = True

    class _Image:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    detector = _Detector()
    return SimpleNamespace(
        Image=_Image,
        ImageFormat=_ImageFormat,
        _detector_instance=detector,
        tasks=SimpleNamespace(
            BaseOptions=_BaseOptions,
            vision=SimpleNamespace(
                RunningMode=_RunningMode,
                PoseLandmarkerOptions=lambda **kwargs: kwargs,
                PoseLandmarker=SimpleNamespace(create_from_options=lambda _opt: detector),
            ),
        ),
    )


def test_pose_constants_delegate_to_movement_core() -> None:
    assert NAMES == mc_pose.MEDIAPIPE_COMPAT_19_INDICES
    assert CONNECTIONS == list(mc_pose.COMPAT_19_SKELETON_CONNECTIONS)


def test_mediapipe_estimator_delegates_to_core_provider_and_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"verified-stage4-lite-weights"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(model_manifest("lite"), "sha256", digest)
    model_file = tmp_path / "pose_landmarker_lite.task"
    model_file.write_bytes(payload)

    fake_mp = _fake_mp_module()
    constructed: list[mc_pose.MediaPipePoseProvider] = []
    real_cls = mc_pose.MediaPipePoseProvider

    def _capture_provider(cfg: mc_pose.PoseProviderConfig) -> mc_pose.MediaPipePoseProvider:
        inst = real_cls(cfg, _mp_module=fake_mp)
        constructed.append(inst)
        return inst

    monkeypatch.setattr("tango_posture.pose.mediapipe_backend.MediaPipePoseProvider", _capture_provider)

    est = MediaPipeEstimator(model_file, variant="lite")
    assert len(constructed) == 1
    assert est.provider is constructed[0]
    assert est.model_hash == digest
    assert est.last_ms == -1
    assert est.detector is fake_mp._detector_instance

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    obs0 = est.estimate(frame, 0.25)
    assert est.last_ms == 250
    assert len(obs0.poses) == 1
    assert set(obs0.poses[0]) == set(NAMES)

    obs1 = est.estimate(frame, 0.25)
    assert est.last_ms == 251
    assert obs1.timestamp == 0.25

    est.close()
    assert fake_mp._detector_instance.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        est.estimate(frame, 0.30)


def test_real_lite_model_inference_and_stage2_envelope_if_available() -> None:
    model_path = Path("models/pose_landmarker_lite.task")
    if not model_path.is_file():
        pytest.skip("Local lite model fixture not present in workspace")

    est = MediaPipeEstimator(model_path, variant="lite")
    try:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        obs = est.estimate(frame, 0.0)
        assert obs.width == 160 and obs.height == 120
        env = est.provider.estimate_envelope(frame, 0.05, session_id="stage4-real-smoke")
        assert env.source.provider == "mediapipe"
        assert env.source.model_hash == est.model_hash
    finally:
        est.close()
