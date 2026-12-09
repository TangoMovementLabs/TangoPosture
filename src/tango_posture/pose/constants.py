"""MediaPipe Pose landmark mapping re-exported from ``movement_core.pose``."""

from __future__ import annotations

from movement_core.pose import (
    COMPAT_19_SKELETON_CONNECTIONS,
    MEDIAPIPE_COMPAT_19_INDICES,
)

NAMES: dict[str, int] = dict(MEDIAPIPE_COMPAT_19_INDICES)
CONNECTIONS: list[tuple[str, str]] = list(COMPAT_19_SKELETON_CONNECTIONS)

__all__ = ["CONNECTIONS", "NAMES"]
