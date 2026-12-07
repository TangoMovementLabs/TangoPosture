"""Thin compatibility wrapper delegating pose inference to ``movement_core.pose``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from movement_core.pose import MediaPipePoseProvider, PoseProviderConfig

from ..domain import FrameObservation
from ..models import ModelVariant, verify


class MediaPipeEstimator:
    """Backwards-compatible MediaPipe estimator backed by ``MediaPipePoseProvider``."""

    def __init__(self, model_path: Path, *, variant: ModelVariant = "lite") -> None:
        self.model_hash = verify(model_path, variant)
        config = PoseProviderConfig(
            provider="mediapipe",
            model_path=model_path,
            variant=variant,
            expected_sha256=self.model_hash,
            verify_checksum=True,
            num_poses=2,
            running_mode="VIDEO",
            delegate="CPU",
            landmark_profile="compat_19",
            color_format="bgr",
        )
        self._provider = MediaPipePoseProvider(config)
        self.mp: Any = self._provider.mp
        self.detector: Any = self._provider.detector

    @property
    def last_ms(self) -> int:
        return self._provider.last_ms

    @property
    def provider(self) -> MediaPipePoseProvider:
        return self._provider

    def estimate(self, image: Any, timestamp: float) -> FrameObservation:
        return self._provider.estimate(image, timestamp)

    def close(self) -> None:
        self._provider.close()
