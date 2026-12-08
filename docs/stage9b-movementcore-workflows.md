# Stage 9B: MovementCore Cutover & Local Workflows

`TangoPostureOpenCommunity` now delegates core tracking, optional MediaPipe pose inference, landmark quality gating, causal/batch temporal filtering, robust baseline/interval calibration, and session pipeline orchestration to **`MovementCore`** (pinned at Stage 9A commit `ed8e5d7dc645994e027c53ffe6838c24d21d8cac`), while retaining Tango domain interpretation, SQLite storage, `.tpc`/`.tp` archives, Markdown reports, overlays, and the PySide6 desktop interface locally.

All analysis runs **100% locally** with **zero video upload**.

---

## Architecture Mapping (Stage 9B)

| Responsibility | Provider / Adapter | Notes |
| --- | --- | --- |
| Pose estimation | `movement_core.pose.MediaPipePoseProvider` via `tango_posture.pose.MediaPipeEstimator` | Monotonic video timestamps, local weights |
| Couple tracking | `movement_core.tracking.SessionTracker` via `tango_posture.engines.dancer_tracking` | Epistemic `PoseOrigin` preservation |
| Temporal hysteresis | `movement_core.temporal.TemporalEvaluator` via `tango_posture.temporal.Evaluator` | Causal exponential smoothing + event lifecycle |
| Baseline & repeatability | `movement_core.calibration` via `tango_posture.calibration.{baseline,statistics}` | Angular-unwrapped median/MAD, passage quantiles |
| Domain metrics plugin | `tango_posture.core_plugin.TangoPostureMetricPlugin` | Registers `tango_*` range metrics on isolated `MetricRegistry` |
| Unified pipeline | `tango_posture.core_plugin.create_tango_analysis_session` | `TangoAnalysisSession` for desktop (`Session.observe_frame`), CLI, or standalone streams |

---

## Local Workflows (Raw Frames & Landmarks-Only)

Raw camera/video frames (`process_frame`) and pre-extracted landmarks (`process_observation` / `process_sequence`) execute the exact same metric DAG and causal temporal evaluator under identical `Config` and `Calibration` settings.

- **Configured default `side`:** `TangoAnalysisSession` automatically applies `cfg.side` (`"left"` or `"right"`) even when `params` is omitted, while still honoring explicit `params={"side": ...}` overrides.
- **Threshold vs bounded modes:** Threshold mode (no `temporal_bounds`) wraps cyclic `±180°` metrics (`head_inclination`, `trunk_inclination`). Explicit `temporal_bounds` evaluate linear values identically to `tango_posture.temporal.Evaluator(..., bounds=...)`; cyclic range profiles unwrap values around their approved range midpoint prior to scoring.

### 1. Local Raw-Frame Workflow (`MediaPipePoseProvider`)

```python
from pathlib import Path
from movement_core.pose import MediaPipePoseProvider, PoseProviderConfig
from tango_posture.config import Config
from tango_posture.core_plugin import create_tango_analysis_session

cfg = Config()
provider = MediaPipePoseProvider(
    PoseProviderConfig(
        model_path=Path(cfg.model_path),
        min_pose_detection_confidence=cfg.confidence,
        color_format="rgb",
    )
)

with create_tango_analysis_session(
    cfg,
    provider=provider,
    owns_provider=True,
    tracking_enabled=True,
) as session:
    for rgb_frame, timestamp in local_frame_iterator:
        result = session.process_frame(rgb_frame, timestamp)
        for track in result.tracks:
            head_fwd = track.temporal["head_forward"]
            print(timestamp, track.track_id, head_fwd.state, head_fwd.delta)
```

### 2. Landmark-Only Workflow (`ObservationEnvelope` / `FrameObservation` Stream)

```python
from tango_posture.config import Config
from tango_posture.core_plugin import create_tango_analysis_session

cfg = Config()
cancel_requested = False

with create_tango_analysis_session(cfg, tracking_enabled=True) as session:
    for result in session.process_sequence(
        landmark_envelopes,
        cancel_check=lambda: cancel_requested,
    ):
        if result.cancelled:
            break
        for track in result.tracks:
            if not track.display_only:
                print(result.timestamp, track.metrics.results["tango_head_pitch"].value)
```

> **Note on Deferred Stages:** Conditional multi-person identity re-ID improvements (**Stages 5–7**) and annotated real-video giro/benchmark evaluation remain deferred pending authorised annotated test recordings.
