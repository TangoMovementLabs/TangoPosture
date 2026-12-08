"""Integration and parity tests for MC-002 v2.0 Stage 9B Community cutover."""

from __future__ import annotations

import inspect
import math
import socket
import urllib.request
from contextlib import closing
from pathlib import Path
from typing import Any, Self

import movement_core
import numpy as np
import pytest
from movement_core import (
    AnalysisSession,
    IdentityRecord,
    MetricExecutionConfig,
    MetricPlugin,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    ProviderCapabilities,
    create_default_registry,
    seconds_to_timestamp_ms,
)
from movement_core import FrameObservation as CoreFrameObservation
from movement_core import Landmark as CoreLandmark

from tango_posture.archive import save_calibration_archive
from tango_posture.calibration.baseline import (
    calibrate,
    load_calibration_file,
    profile,
    save_calibration_file,
)
from tango_posture.calibration.measurements import measure_ranges
from tango_posture.calibration.models import Passage
from tango_posture.calibration.statistics import repeat_check, summarize_examples
from tango_posture.config import Config
from tango_posture.core_plugin import (
    TANGO_PLUGIN_ID,
    TANGO_PLUGIN_METRICS,
    TangoPostureMetricPlugin,
    create_tango_analysis_session,
    create_tango_registry,
)
from tango_posture.domain import METRICS, FrameObservation, Landmark
from tango_posture.metrics import measure
from tango_posture.models import MANIFEST
from tango_posture.reports import summary_dict
from tango_posture.session import Session
from tango_posture.storage import Storage
from tango_posture.temporal import Evaluator


def _full_pose(forward: float = 0.0, width: int = 640, height: int = 480) -> dict[str, Landmark]:
    coords = {
        "nose": (320.0 + forward * 160.0, 65.0),
        "left_ear": (320.0 + forward * 160.0, 100.0),
        "right_ear": (330.0 + forward * 160.0, 100.0),
        "left_shoulder": (320.0, 160.0),
        "right_shoulder": (330.0, 160.0),
        "left_hip": (320.0, 320.0),
        "right_hip": (330.0, 320.0),
        "left_knee": (320.0, 385.0),
        "right_knee": (330.0, 385.0),
        "left_ankle": (320.0, 450.0),
        "right_ankle": (330.0, 450.0),
    }
    return {
        name: Landmark(x / width, y / height, 0.98, 0.98)
        for name, (x, y) in coords.items()
    }


def _to_envelope(
    timestamp: float,
    pose: dict[str, Landmark],
    *,
    width: int = 640,
    height: int = 480,
    pose_origin: str = "detected",
) -> ObservationEnvelope:
    core_pose = {
        k: CoreLandmark(
            x=v.x,
            y=v.y,
            z=v.z,
            visibility=v.visibility,
            presence=v.presence,
            origin=pose_origin,  # type: ignore[arg-type]
        )
        for k, v in pose.items()
    }
    return ObservationEnvelope(
        session_id="tango-parity",
        timestamp_ms=seconds_to_timestamp_ms(timestamp),
        source=ObservationSource(
            provider="synthetic",
            model_version="1.0",
            landmark_schema="compat_19",
            width=width,
            height=height,
        ),
        persons=(
            PersonObservation(
                landmarks=core_pose,
                pose_origin=pose_origin,  # type: ignore[arg-type]
                identity=IdentityRecord(status="legacy_unknown", method="legacy_unverified"),
            ),
        ),
    )


class _SyntheticPoseProvider:
    """Offline synthetic PoseProvider matching PoseProvider protocol with zero network."""

    def __init__(self, frames_by_ts: dict[float, dict[str, Landmark]]) -> None:
        self._frames = frames_by_ts
        self._closed = False
        self._capabilities = ProviderCapabilities(
            provider="mediapipe",
            model_version="1.0",
            landmark_schema="compat_19",
            supported_landmarks=tuple(sorted(next(iter(frames_by_ts.values())).keys())),
            coordinate_systems=("image_normalized",),
            supports_world_landmarks=False,
            supports_multi_person=True,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def model_hash(self) -> str | None:
        return MANIFEST["sha256"]

    @property
    def closed(self) -> bool:
        return self._closed

    def estimate(self, image: Any, timestamp: float) -> CoreFrameObservation:
        h, w = int(image.shape[0]), int(image.shape[1])
        pose = {
            k: CoreLandmark(
                x=v.x,
                y=v.y,
                z=v.z,
                visibility=v.visibility,
                presence=v.presence,
                origin="detected",
            )
            for k, v in self._frames[timestamp].items()
        }
        return CoreFrameObservation(timestamp=timestamp, width=w, height=h, poses=[pose])

    def estimate_envelope(
        self,
        image: Any,
        timestamp: float,
        *,
        session_id: str = "session",
        coordinate_system: str = "image_normalized",
    ) -> ObservationEnvelope:
        assert coordinate_system == "image_normalized"
        h, w = int(image.shape[0]), int(image.shape[1])
        pose = self._frames[timestamp]
        env = _to_envelope(timestamp, pose, width=w, height=h)
        return ObservationEnvelope(
            session_id=session_id,
            timestamp_ms=env.timestamp_ms,
            source=ObservationSource(
                provider="mediapipe",
                model_version="1.0",
                landmark_schema="compat_19",
                width=w,
                height=h,
                model_hash=MANIFEST["sha256"],
            ),
            persons=env.persons,
        )

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def test_temporal_evaluator_delegates_threshold_bounds_and_wrapping() -> None:
    cfg = Config(smoothing=0.25, entry_duration=0.4, clear_duration=0.2, max_gap=0.5)
    ev = Evaluator("head_inclination", 179.0, cfg)
    r0 = ev.update(0.0, 179.0)
    r1 = ev.update(0.25, -179.0)
    assert r0["state"] == "WITHIN_REFERENCE"
    assert r1["delta"] == pytest.approx(2.0 * (1.0 - math.exp(-1.0)))
    assert r1["state"] == "WITHIN_REFERENCE"

    bounded = Evaluator("head_inclination", 0.0, cfg, bounds=(-10.0, 10.0))
    assert bounded.update(0.0, 25.0)["state"] == "PENDING"
    out = bounded.update(0.5, 25.0)
    assert out["state"] == "DEVIATION"
    assert out["delta"] == pytest.approx(15.0)
    assert len(bounded.events) == 1
    first_event = bounded.events[0]
    bounded.close("paused", reset_filter=True)
    assert first_event.end == 0.5
    assert first_event.end_reason == "paused"
    assert bounded.event is None
    assert bounded.smoothed is None


def test_calibration_statistics_and_baseline_delegate_with_legacy_contracts() -> None:
    samples = [(i * 0.1, 1.0 if i < 20 else 8.0 if i < 40 else 1.2 if i < 60 else 8.2) for i in range(80)]
    summary = summarize_examples(samples, [Passage(start=0.0, end=1.9)], max_gap=0.3)
    assert summary["median"] == pytest.approx(1.0)
    assert summary["samples"] == 19
    assert summary["valid_duration"] == pytest.approx(1.8)

    with pytest.raises(ValueError, match="Not enough reliable samples"):
        summarize_examples(samples, [], max_gap=0.3)

    ok, msg = repeat_check(
        samples,
        [
            Passage(start=0.0, end=1.9),
            Passage(start=2.0, end=3.9),
            Passage(start=4.0, end=5.9),
            Passage(start=6.0, end=7.9),
        ],
        max_gap=0.3,
    )
    assert ok is True
    assert "distinguished" in msg.lower()

    fail_ok, fail_msg = repeat_check(samples, [Passage(start=0.0, end=1.0)], max_gap=0.3)
    assert fail_ok is False
    assert "neutral" in fail_msg.lower()


def test_tango_plugin_boundary_and_numerical_parity_with_measure_ranges() -> None:
    cfg = Config()
    plugin = TangoPostureMetricPlugin(cfg)
    assert isinstance(plugin, MetricPlugin)
    assert plugin.plugin_id == TANGO_PLUGIN_ID

    default_reg = create_default_registry()
    tango_reg = create_tango_registry(cfg)
    assert all(mid not in default_reg.list_metrics() for mid in TANGO_PLUGIN_METRICS)
    assert all(mid in tango_reg.list_metrics() for mid in TANGO_PLUGIN_METRICS)

    pose = _full_pose(forward=0.12)
    frame_obs = FrameObservation(0.0, 640, 480, [pose])
    legacy_ranges = measure_ranges(frame_obs, cfg)
    env = _to_envelope(0.0, pose)
    res = tango_reg.evaluate_envelope(
        MetricExecutionConfig(requested_metrics=TANGO_PLUGIN_METRICS, confidence=cfg.confidence, facing=cfg.facing),
        env,
        params={"side": cfg.side},
    )

    mapping = {
        "tango_head_pitch": "head_pitch",
        "tango_shoulder_clearance": "shoulder_clearance",
        "tango_hip_offset": "hip_offset",
        "tango_knee_flexion": "knee_flexion",
        "tango_torso_axis_tilt": "torso_axis_tilt",
    }
    for plugin_id, legacy_id in mapping.items():
        mv = res.results[plugin_id]
        assert mv.quality.valid is True
        assert mv.value == pytest.approx(legacy_ranges.values[legacy_id], rel=1e-12, abs=1e-12)

    # display_interpolated frames must never yield analytical metrics.
    interp_env = _to_envelope(0.1, pose, pose_origin="display_interpolated")
    interp_res = tango_reg.evaluate_envelope(
        MetricExecutionConfig(requested_metrics=TANGO_PLUGIN_METRICS, confidence=cfg.confidence, facing=cfg.facing),
        interp_env,
    )
    for plugin_id in TANGO_PLUGIN_METRICS:
        assert interp_res.results[plugin_id].quality.valid is False
        assert interp_res.results[plugin_id].value is None

    # Enforce strict library boundary: MovementCore never imports tango_posture.
    core_dir = Path(inspect.getfile(movement_core)).parent
    for py_file in core_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "tango_posture" not in text


@pytest.mark.parametrize("tracking_enabled", [False, True])
def test_raw_frame_and_landmark_paths_produce_matching_results_offline(
    monkeypatch: pytest.MonkeyPatch,
    tracking_enabled: bool,
) -> None:
    def _deny_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network access is forbidden during local posture analysis")

    monkeypatch.setattr(urllib.request, "urlopen", _deny_network)
    monkeypatch.setattr(socket, "create_connection", _deny_network)

    cfg = Config(smoothing=0.2, entry_duration=0.4, clear_duration=0.2, max_gap=0.5)
    cal_samples = [measure(FrameObservation(i * 0.1, 640, 480, [_full_pose(0.0)]), cfg) for i in range(121)]
    cal = calibrate(cal_samples, 0.0, cfg, profile(cfg, 640, 480, "synthetic"), MANIFEST["sha256"], "parity")

    timestamps = [round(i * 0.1, 2) for i in range(25)]
    poses_by_ts: dict[float, dict[str, Landmark]] = {}
    for idx, ts in enumerate(timestamps):
        fwd = 0.28 if 4 <= idx <= 16 else 0.0
        poses_by_ts[ts] = _full_pose(forward=fwd)

    envelopes = [_to_envelope(ts, poses_by_ts[ts]) for ts in timestamps]
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    provider = _SyntheticPoseProvider(poses_by_ts)

    raw_session = create_tango_analysis_session(
        cfg,
        provider=provider,
        calibration=cal,
        requested_metrics=(*METRICS, *TANGO_PLUGIN_METRICS),
        session_id="parity-raw",
        tracking_enabled=tracking_enabled,
        owns_provider=True,
    )
    obs_session = create_tango_analysis_session(
        cfg,
        calibration=cal,
        requested_metrics=(*METRICS, *TANGO_PLUGIN_METRICS),
        session_id="parity-obs",
        tracking_enabled=tracking_enabled,
    )
    seq_session = create_tango_analysis_session(
        cfg,
        calibration=cal,
        requested_metrics=(*METRICS, *TANGO_PLUGIN_METRICS),
        session_id="parity-seq",
        tracking_enabled=tracking_enabled,
    )

    assert isinstance(raw_session, AnalysisSession)
    raw_results = [raw_session.process_frame(rgb, ts, params={"side": cfg.side}) for ts in timestamps]
    obs_results = [obs_session.process_observation(env, params={"side": cfg.side}) for env in envelopes]
    seq_results = list(seq_session.process_sequence(envelopes, params={"side": cfg.side}))

    assert len(raw_results) == len(obs_results) == len(seq_results) == len(timestamps)
    for raw_r, obs_r, seq_r in zip(raw_results, obs_results, seq_results, strict=True):
        assert len(raw_r.tracks) == len(obs_r.tracks) == len(seq_r.tracks) == 1
        rt, ot, st = raw_r.tracks[0], obs_r.tracks[0], seq_r.tracks[0]
        for mid in (*METRICS, *TANGO_PLUGIN_METRICS):
            assert rt.metrics.results[mid].value == pytest.approx(ot.metrics.results[mid].value, rel=1e-12, abs=1e-12)
            assert ot.metrics.results[mid].value == pytest.approx(st.metrics.results[mid].value, rel=1e-12, abs=1e-12)
            assert rt.temporal[mid].smoothed == pytest.approx(ot.temporal[mid].smoothed, rel=1e-12, abs=1e-12)
            assert ot.temporal[mid].smoothed == pytest.approx(st.temporal[mid].smoothed, rel=1e-12, abs=1e-12)
            assert rt.temporal[mid].state == ot.temporal[mid].state == st.temporal[mid].state

    raw_events = raw_session.events()
    obs_events = obs_session.events()
    seq_events = seq_session.events()
    assert len(raw_events) >= 1
    assert raw_events == obs_events == seq_events

    raw_session.close()
    assert provider.closed is True

    # Cooperative cancellation stops before pulling subsequent frames.
    pulled: list[int] = []

    def _stream() -> Any:
        for idx, env in enumerate(envelopes):
            pulled.append(idx)
            yield env

    cancel_session = create_tango_analysis_session(cfg, calibration=cal, tracking_enabled=False)
    stopped = list(
        cancel_session.process_sequence(
            _stream(),
            cancel_check=lambda: len(pulled) >= 3,
        )
    )
    assert len(pulled) == 3
    assert stopped[-1].cancelled is True


def test_community_offline_session_storage_archive_and_report_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _deny_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Network access is forbidden during offline archive/report workflow")

    monkeypatch.setattr(urllib.request, "urlopen", _deny_network)
    monkeypatch.setattr(socket, "create_connection", _deny_network)

    cfg = Config(entry_duration=0.4, clear_duration=0.2)
    cal_dir = tmp_path / "calibrations"
    samples = [measure(FrameObservation(i * 0.1, 640, 480, [_full_pose(0.0)]), cfg) for i in range(121)]
    cal = calibrate(samples, 0.0, cfg, profile(cfg, 640, 480, "offline"), MANIFEST["sha256"], "Offline ref")

    cal_json = save_calibration_file(cal, cal_dir)
    dummy_video = tmp_path / "video.mp4"
    dummy_overlay = tmp_path / "overlay.mp4"
    dummy_video.write_bytes(b"offline-video")
    dummy_overlay.write_bytes(b"offline-overlay")
    cal_tpc = cal_dir / "ref.tpc"
    save_calibration_archive(cal_tpc, cal, dummy_video, dummy_overlay, [0.0, 1.0])
    assert cal_json.is_file() and cal_tpc.is_file()
    loaded = load_calibration_file(cal.id[:8], cal_dir)
    assert loaded is not None and loaded.baseline == pytest.approx(cal.baseline)

    data_dir = tmp_path / "data"
    with closing(Storage(data_dir)) as storage:
        session = Session(cal, cfg, storage, 0.0, "offline", {"tango_posture": "0.5.4"})
        for i in range(20):
            ts = round(i * 0.1, 2)
            fwd = 0.25 if 4 <= i <= 14 else 0.0
            obs = measure(FrameObservation(ts, 640, 480, [_full_pose(fwd)]), cfg)
            session.update(obs)
        summary = session.finish(1.9)
        rows = [
            {"timestamp": row["timestamp"], "metric": row["metric"], "delta": row["delta"]}
            for row in storage.db.execute("SELECT timestamp, metric, delta FROM observations").fetchall()
        ]
        events = [
            {
                "metric": row["metric"],
                "onset": row["onset"],
                "detection": row["detection"],
                "end": row["end"],
            }
            for row in storage.db.execute("SELECT metric, onset, detection, end FROM events").fetchall()
        ]

    report_summary = summary_dict(rows, events, [(0.0, 1.9)], 0.0, cfg)
    assert summary["metrics"]["head_forward"]["event_count"] >= 1
    assert report_summary["metrics"]["head_forward"]["event_count"] == summary["metrics"]["head_forward"]["event_count"]
