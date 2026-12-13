"""Integration and parity tests for MC-002 v2.0 Stage 9B Community cutover."""

from __future__ import annotations

import inspect
import math
import socket
import urllib.request
from contextlib import closing
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self

import movement_core
import numpy as np
import pytest
from movement_core import (
    AnalysisSession,
    ContractValidationError,
    IdentityRecord,
    MetricEvaluationContext,
    MetricExecutionConfig,
    MetricPlugin,
    MetricValue,
    ObservationEnvelope,
    ObservationSource,
    PersonObservation,
    PipelineConfig,
    ProviderCapabilities,
    TemporalConfig,
    TemporalThreshold,
    TrackingConfig,
    create_default_registry,
    seconds_to_timestamp_ms,
)
from movement_core import FrameObservation as CoreFrameObservation
from movement_core import Landmark as CoreLandmark
from movement_core.pose import PoseProviderConfig

from tango_posture.app import Application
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
from tango_posture.capture import Captured
from tango_posture.config import Config
from tango_posture.core_plugin import (
    TANGO_PLUGIN_ID,
    TANGO_PLUGIN_METRICS,
    TangoAnalysisSession,
    TangoPostureMetricPlugin,
    create_tango_analysis_session,
    create_tango_registry,
)
from tango_posture.domain import METRICS, FrameObservation, Landmark
from tango_posture.metrics import measure
from tango_posture.models import MANIFEST
from tango_posture.practice import GuiDisplay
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
    session_id: str = "tango-session",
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
        session_id=session_id,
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
    obs_envelopes = [_to_envelope(ts, poses_by_ts[ts], session_id="parity-obs") for ts in timestamps]
    seq_envelopes = [_to_envelope(ts, poses_by_ts[ts], session_id="parity-seq") for ts in timestamps]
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

    assert isinstance(raw_session, TangoAnalysisSession)
    assert not isinstance(raw_session, AnalysisSession)
    assert isinstance(raw_session.core_session, AnalysisSession)
    assert movement_core.engine_backend == "rust"
    raw_results = [raw_session.process_frame(rgb, ts, params={"side": cfg.side}) for ts in timestamps]
    obs_results = [obs_session.process_observation(env, params={"side": cfg.side}) for env in obs_envelopes]
    seq_results = list(seq_session.process_sequence(seq_envelopes, params={"side": cfg.side}))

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


def test_qa_regressions_bounds_side_retention_errors_and_provider_config() -> None:
    # F-03 & F-04: Bounded Evaluator history retention + pending_peak reset on clear.
    cfg = Config(smoothing=0.01, entry_duration=0.4, clear_duration=0.2, max_gap=2.0)
    capped = Evaluator("head_forward", 0.0, cfg, max_events=5)
    for i in range(7):
        base_t = float(i * 2)
        capped.update(base_t, 1.0)
        capped.update(base_t + 0.5, 1.0)
        capped.close("paused")
    assert len(capped.events) == 5
    assert capped.events[0].onset == pytest.approx(4.0)
    assert capped.events[-1].onset == pytest.approx(12.0)

    ev_clear = Evaluator("head_forward", 0.0, cfg)
    for ts, val in ((0.0, 1.0), (0.5, 1.0), (1.0, 0.0), (1.25, 0.0)):
        sample = ev_clear.update(ts, val)
    assert sample["state"] == "WITHIN_REFERENCE"
    assert ev_clear.event is None
    assert ev_clear.pending is None
    assert ev_clear.clearing is None
    assert ev_clear.pending_peak == 0.0

    # F-06: Preserved Community validation error wording.
    samples = [(i * 0.1, 1.0) for i in range(40)]
    with pytest.raises(ValueError, match="Example passages must not overlap"):
        summarize_examples(
            samples,
            [Passage(start=0.0, end=1.0), Passage(start=0.5, end=1.5)],
            max_gap=0.3,
        )
    with pytest.raises(ValueError, match="Acceptable range must have finite, ordered limits"):
        summarize_examples(samples, [Passage(start=0.0, end=1.0)], max_gap=0.3, lower=float("nan"))

    # F-05: Documented PoseProviderConfig kwargs initialize cleanly.
    provider_cfg = PoseProviderConfig(
        model_path=Path(cfg.model_path),
        min_pose_detection_confidence=cfg.confidence,
        color_format="rgb",
    )
    assert provider_cfg.min_pose_detection_confidence == cfg.confidence
    assert provider_cfg.color_format == "rgb"

    # F-01: Explicit bounded mode uses linear scoring matching Community Evaluator across +/-180.
    bounds_cfg = Config(smoothing=0.25, entry_duration=0.4, clear_duration=0.2, max_gap=0.5)
    session_bounds = create_tango_analysis_session(
        bounds_cfg,
        temporal_bounds={"head_inclination": (160.0, 200.0)},
        requested_metrics=("head_inclination",),
        tracking_enabled=False,
    )
    assert "head_inclination" not in session_bounds.config.angular_metrics
    ev_bounds = Evaluator("head_inclination", 0.0, bounds_cfg, bounds=(160.0, 200.0))

    dx = 60.0 * math.tan(math.radians(1.0))
    for ts, ear_dx in ((0.0, dx), (0.25, -dx)):
        pose = _full_pose(0.0)
        pose["left_ear"] = Landmark((320.0 + ear_dx) / 640.0, 220.0 / 480.0, 0.98, 0.98)
        pose["right_ear"] = Landmark((330.0 + ear_dx) / 640.0, 220.0 / 480.0, 0.98, 0.98)
        frame_res = session_bounds.process_observation(_to_envelope(ts, pose))
        track = frame_res.tracks[0]
        raw_val = track.metrics.results["head_inclination"].value
        legacy_row = ev_bounds.update(ts, raw_val)
        core_sample = track.temporal["head_inclination"]
        assert core_sample.smoothed == pytest.approx(legacy_row["smoothed"], rel=1e-12, abs=1e-12)
        assert core_sample.delta == pytest.approx(legacy_row["delta"], rel=1e-12, abs=1e-12)
        assert core_sample.state == legacy_row["state"]

    # F-02: Configured default side applies across process_frame, process_observation, process_sequence.
    right_pose = _full_pose(0.0)
    right_pose["right_ear"] = Landmark(0.60, 0.22, 0.98, 0.98)
    right_cfg = Config(side="right")
    provider = _SyntheticPoseProvider({0.0: right_pose})
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    sess_frame = create_tango_analysis_session(right_cfg, provider=provider, tracking_enabled=False)
    sess_obs = create_tango_analysis_session(right_cfg, tracking_enabled=False)
    sess_seq = create_tango_analysis_session(right_cfg, tracking_enabled=False)

    assert isinstance(sess_frame, TangoAnalysisSession)
    res_frame = sess_frame.process_frame(rgb, 0.0).tracks[0].metrics.results["head_forward"].value
    res_obs = sess_obs.process_observation(_to_envelope(0.0, right_pose)).tracks[0].metrics.results["head_forward"].value
    res_seq = next(iter(sess_seq.process_sequence([_to_envelope(0.0, right_pose)]))).tracks[0].metrics.results["head_forward"].value
    explicit_right = create_tango_analysis_session(Config(side="left"), tracking_enabled=False).process_observation(
        _to_envelope(0.0, right_pose), params={"side": "right"}
    ).tracks[0].metrics.results["head_forward"].value
    override_left = sess_obs.process_observation(
        _to_envelope(0.1, right_pose), params={"side": "left"}
    ).tracks[0].metrics.results["head_forward"].value

    assert res_frame is not None and res_frame > 0.2
    assert res_frame == pytest.approx(res_obs) == pytest.approx(res_seq) == pytest.approx(explicit_right)
    assert override_left == pytest.approx(0.0)


def test_desktop_application_exercises_unified_session_with_overlays_and_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Config(data_dir=str(tmp_path), beat_tracking=False, entry_duration=0.4, clear_duration=0.2)
    monkeypatch.setattr("tango_posture.app.verify", lambda _: MANIFEST["sha256"])

    cal_samples = [measure(FrameObservation(i * 0.1, 640, 480, [_full_pose(0.0)]), cfg) for i in range(121)]
    cal = calibrate(cal_samples, 0.0, cfg, profile(cfg, 640, 480, "video"), MANIFEST["sha256"], "Desktop ref")

    class _FakeCapture:
        dropped = 0
        fallback = False
        fps = 10
        last = -1
        closed = False
        origin = 0

        def __init__(self, count: int) -> None:
            self._idx = 0
            self._count = count

        def read(self) -> Captured | None:
            if self._idx >= self._count:
                return None
            ts = round(self._idx * 0.1, 2)
            self._idx += 1
            return Captured(np.zeros((480, 640, 3), dtype=np.uint8), ts, ts)

        def close(self) -> None:
            self.closed = True

    class _FakeEstimator:
        closed = False

        def estimate(self, image: Any, timestamp: float) -> FrameObservation:
            fwd = 0.28 if 4 <= round(timestamp * 10) <= 15 else 0.0
            return FrameObservation(timestamp, 640, 480, [_full_pose(fwd)])

        def close(self) -> None:
            self.closed = True

    rendered_images: list[tuple[int, ...]] = []

    class _FakeDesktopDisplay(GuiDisplay):
        def __init__(self) -> None:
            super().__init__()
            self._started = False

        def show(self, image: Any) -> None:
            rendered_images.append(tuple(image.shape))
            if not self._started:
                self._started = True
                self.request("s")

    with closing(Storage(tmp_path)) as storage:
        app = Application(
            cfg,
            storage,
            video="fixture.mp4",
            headless=False,
            reference=cal,
            capture=_FakeCapture(25),
            estimator=_FakeEstimator(),
            display=_FakeDesktopDisplay(),
        )
        app.run()
        assert len(rendered_images) == 25
        assert app.session is not None
        assert app.session.analysis_session.closed is True
        assert len(app.session.analysis_session.history) >= 22
        assert app.session.last_analysis_result is not None
        for metric_id in METRICS:
            sample = app.session.last_analysis_result.tracks[0].temporal[metric_id]
            row = next(r for r in app.rows if r["metric"] == metric_id)
            assert sample.smoothed == pytest.approx(row["smoothed"], rel=1e-12, abs=1e-12)
            assert sample.delta == pytest.approx(row["delta"], rel=1e-12, abs=1e-12)
            assert sample.state == row["state"]
        core_events = app.session.analysis_session.events()
        assert len(core_events) >= 1
        db_events = storage.db.execute(
            "SELECT metric, onset, detection, end, end_reason FROM events ORDER BY metric, onset"
        ).fetchall()
        assert sorted(
            (r["metric"], r["onset"], r["detection"], r["end"], r["end_reason"]) for r in db_events
        ) == sorted(
            (e.metric_id, e.start_timestamp, e.confirmed_timestamp, e.end_timestamp, e.end_reason)
            for e in core_events
        )
        obs_count = storage.db.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        assert obs_count > 0


def test_session_pause_resets_unified_hysteresis_and_preserves_completed_events(
    tmp_path: Path,
) -> None:
    cfg = Config(entry_duration=0.4, clear_duration=0.2, max_gap=0.5)
    cal_samples = [measure(FrameObservation(i * 0.1, 640, 480, [_full_pose(0.0)]), cfg) for i in range(121)]
    cal = calibrate(cal_samples, 0.0, cfg, profile(cfg, 640, 480, "offline"), MANIFEST["sha256"], "Pause ref")

    with closing(Storage(tmp_path)) as storage:
        session = Session(cal, cfg, storage, 0.0, "offline", {"tango_posture": "0.5.4"})
        for idx in range(6):
            ts = round(idx * 0.1, 2)
            f = FrameObservation(ts, 640, 480, [_full_pose(0.28)])
            session.observe_frame(f, measure(f, cfg))
        session.pause(0.51)

        paused_events = [e for e in session.analysis_session.events() if e.metric_id == "head_forward"]
        assert len(paused_events) == 1
        assert paused_events[0].end_timestamp == pytest.approx(0.5)
        assert paused_events[0].end_reason == "paused"

        session.resume(0.59)
        for ts in (0.6, 0.7):
            f = FrameObservation(ts, 640, 480, [_full_pose(0.28)])
            rows = session.observe_frame(f, measure(f, cfg))
            hf_row = next(r for r in rows if r["metric"] == "head_forward")
            assert session.last_analysis_result is not None
            hf_core = session.last_analysis_result.tracks[0].temporal["head_forward"]
            assert hf_row["state"] == "PENDING"
            assert hf_core.state == "PENDING"

        for ts in (0.8, 0.9, 1.0):
            f = FrameObservation(ts, 640, 480, [_full_pose(0.28)])
            session.observe_frame(f, measure(f, cfg))
        session.finish(1.0)

        all_hf_events = [e for e in session.analysis_session.events() if e.metric_id == "head_forward"]
        assert len(all_hf_events) == 2
        assert all_hf_events[0].end_reason == "paused"
        assert all_hf_events[1].start_timestamp == pytest.approx(0.6)
        assert all_hf_events[1].confirmed_timestamp == pytest.approx(1.0)
        assert all_hf_events[1].end_reason == "session_ended"

    # Pause on an owned-provider TangoAnalysisSession preserves provider & monotonic timestamps.
    owned_provider = _SyntheticPoseProvider({0.0: _full_pose(0.28), 0.5: _full_pose(0.28)})
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    owned_sess = create_tango_analysis_session(
        cfg,
        provider=owned_provider,
        calibration=cal,
        owns_provider=True,
        tracking_enabled=False,
    )
    owned_sess.process_frame(rgb, 0.0)
    owned_sess.pause("paused")
    assert owned_provider.closed is False
    with pytest.raises(ValueError, match="strictly increasing"):
        owned_sess.process_frame(rgb, 0.0)
    owned_sess.process_frame(rgb, 0.5)
    owned_sess.close()
    assert owned_provider.closed is True


def test_pause_preserves_tracked_event_filters_and_enforces_global_cap() -> None:
    # F-09 part 1: Tracked events remain queryable by track_id and track_namespace across pause.
    cfg = Config(smoothing=0.01, entry_duration=0.4, clear_duration=0.2, max_gap=0.5)
    reg = create_tango_registry(cfg)
    sess = create_tango_analysis_session(cfg, requested_metrics=("head_forward",), tracking_enabled=False)

    def _tracked_env(ts: float, fwd: float) -> ObservationEnvelope:
        pose = _full_pose(fwd)
        core_pose = {
            k: CoreLandmark(x=v.x, y=v.y, z=v.z, visibility=v.visibility, presence=v.presence, origin="detected")
            for k, v in pose.items()
        }
        return ObservationEnvelope(
            session_id="tango-session",
            timestamp_ms=seconds_to_timestamp_ms(ts),
            source=ObservationSource(
                provider="synthetic",
                model_version="1.0",
                landmark_schema="compat_19",
                width=640,
                height=480,
            ),
            persons=(
                PersonObservation(
                    landmarks=core_pose,
                    track_id="t001",
                    pose_origin="detected",
                    identity=IdentityRecord(
                        status="confirmed",
                        track_namespace="tango-parity",
                        method="tracker_match",
                    ),
                ),
            ),
        )

    sess.process_observation(_tracked_env(0.0, 0.28))
    sess.process_observation(_tracked_env(0.5, 0.28))
    assert len(sess.events()) == 1
    assert len(sess.events(track_id="t001")) == 1
    assert len(sess.events(track_namespace="tango-parity")) == 1

    sess.pause("paused")
    after_all = sess.events()
    after_tid = sess.events(track_id="t001")
    after_ns = sess.events(track_namespace="tango-parity")
    assert len(after_all) == 1
    assert after_all == after_tid == after_ns
    assert after_all[0].end_reason == "paused"

    # F-09 part 2: Cross-segment max_events=1 and max_history=2 hold both during & after segment 1.
    capped_cfg = PipelineConfig(
        session_id="capped-pause",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",), confidence=cfg.confidence),
        tracking_config=None,
        temporal_configs={
            "head_forward": TemporalConfig(
                smoothing_seconds=0.01,
                max_gap_seconds=0.5,
                entry_duration_seconds=0.4,
                clear_duration_seconds=0.2,
                max_events=1,
            )
        },
        temporal_thresholds={"head_forward": TemporalThreshold(entry=cfg.head_forward.entry, clear=cfg.head_forward.clear)},
        temporal_baselines={"head_forward": 0.0},
        max_history=2,
    )
    capped = TangoAnalysisSession(capped_cfg, registry=reg)
    capped.process_observation(_to_envelope(0.0, _full_pose(0.28), session_id="capped-pause"))
    capped.process_observation(_to_envelope(0.5, _full_pose(0.28), session_id="capped-pause"))
    capped.pause("paused")
    capped.process_observation(_to_envelope(1.0, _full_pose(0.28), session_id="capped-pause"))
    capped.process_observation(_to_envelope(1.5, _full_pose(0.28), session_id="capped-pause"))

    mid_evs = capped.events()
    assert len(mid_evs) == 1
    assert mid_evs[0].start_timestamp == pytest.approx(1.0)
    assert len(capped.history) == 2

    capped.pause("paused")
    assert len(capped.events()) == 1
    assert capped.events()[0].start_timestamp == pytest.approx(1.0)
    assert len(capped.history) == 2

    # F-09 part 3: Tracker-generated allocations across pause keep distinct event buckets
    # even when SessionTracker restarts at t001 and max_events=1.
    tracker_cfg = PipelineConfig(
        session_id="pause-probe",
        metric_config=MetricExecutionConfig(requested_metrics=("head_forward",), confidence=cfg.confidence),
        tracking_config=TrackingConfig(),
        temporal_configs={
            "head_forward": TemporalConfig(
                smoothing_seconds=0.01,
                max_gap_seconds=0.5,
                entry_duration_seconds=0.4,
                clear_duration_seconds=0.2,
                max_events=1,
            )
        },
        temporal_thresholds={"head_forward": TemporalThreshold(entry=cfg.head_forward.entry, clear=cfg.head_forward.clear)},
        temporal_baselines={"head_forward": 0.0},
    )
    tracked_sess = TangoAnalysisSession(tracker_cfg, registry=reg)

    def _unlabelled_env(ts: float, fwd: float, shift_x: float = 0.0) -> ObservationEnvelope:
        pose = {
            k: Landmark(v.x + shift_x, v.y, v.visibility, v.presence)
            for k, v in _full_pose(fwd).items()
        }
        core_pose = {
            k: CoreLandmark(x=v.x, y=v.y, z=v.z, visibility=v.visibility, presence=v.presence, origin="detected")
            for k, v in pose.items()
        }
        return ObservationEnvelope(
            session_id="pause-probe",
            timestamp_ms=seconds_to_timestamp_ms(ts),
            source=ObservationSource(
                provider="synthetic",
                model_version="1.0",
                landmark_schema="compat_19",
                width=640,
                height=480,
            ),
            persons=(
                PersonObservation(
                    landmarks=core_pose,
                    pose_origin="detected",
                    identity=IdentityRecord(status="legacy_unknown", method="legacy_unverified"),
                ),
            ),
        )

    for ts in (0.0, 0.5, 1.0):
        tracked_sess.process_observation(_unlabelled_env(ts, 0.28, shift_x=0.0))
    first_seg = tracked_sess.events(track_id="t001", track_namespace="pause-probe")
    assert [(e.start_timestamp, e.end_reason) for e in first_seg] == [(0.0, None)]

    tracked_sess.pause("paused")
    for ts in (2.0, 2.5, 3.0):
        tracked_sess.process_observation(_unlabelled_env(ts, 0.28, shift_x=0.15))
    both_segs = tracked_sess.events(track_id="t001", track_namespace="pause-probe")
    assert [(e.start_timestamp, e.end_reason) for e in both_segs] == [
        (0.0, "paused"),
        (2.0, None),
    ]
    tracked_sess.pause("paused")
    archived_both = tracked_sess.events(track_id="t001", track_namespace="pause-probe")
    assert [(e.start_timestamp, e.end_reason) for e in archived_both] == [
        (0.0, "paused"),
        (2.0, "paused"),
    ]


def test_session_preserves_submillisecond_continuous_timestamps(tmp_path: Path) -> None:
    # F-10: Distinct increasing sub-millisecond timestamps must not collide or abort scoring.
    cfg = Config(smoothing=0.25, entry_duration=0.4, clear_duration=0.2, max_gap=0.5)
    cal_samples = [measure(FrameObservation(i * 0.1, 640, 480, [_full_pose(0.0)]), cfg) for i in range(121)]
    cal = calibrate(cal_samples, 0.0, cfg, profile(cfg, 640, 480, "offline"), MANIFEST["sha256"], "Sub-ms ref")

    with closing(Storage(tmp_path)) as storage:
        session = Session(cal, cfg, storage, 0.0, "offline", {"tango_posture": "0.5.4"})
        legacy_eval = Evaluator("head_forward", cal.baseline["head_forward"], cfg)
        for ts in (1.0001, 1.0004):
            f = FrameObservation(ts, 640, 480, [_full_pose(0.28)])
            obs = measure(f, cfg)
            rows = session.observe_frame(f, obs)
            row = next(r for r in rows if r["metric"] == "head_forward")
            expected = legacy_eval.update(ts, obs.values["head_forward"])
            assert row["state"] == "PENDING"
            assert row["smoothed"] == pytest.approx(expected["smoothed"], rel=1e-12, abs=1e-12)
            assert row["delta"] == pytest.approx(expected["delta"], rel=1e-12, abs=1e-12)

        session.pause(1.0005)
        session.resume(1.0006)
        with pytest.raises(ValueError, match="strictly increasing"):
            f_bad = FrameObservation(1.0004, 640, 480, [_full_pose(0.28)])
            session.update(measure(f_bad, cfg))

        f_after = FrameObservation(1.0007, 640, 480, [_full_pose(0.28)])
        rows_after = session.update(measure(f_after, cfg))
        assert next(r for r in rows_after if r["metric"] == "head_forward")["state"] == "PENDING"
        session.finish(1.0008)


def test_stage_r7_composition_rust_backend_and_session_isolation() -> None:
    import tango_posture.core_plugin as core_plugin_mod

    assert not issubclass(TangoAnalysisSession, AnalysisSession)
    plugin_src = Path(core_plugin_mod.__file__).read_text(encoding="utf-8")
    for forbidden_priv in (
        "self._archived_events",
        "self._evaluators",
        "self._ensure_evaluators",
        "self._last_timestamp",
        "self._initial_anchors",
        "self._frame_index",
        "self._history",
        "self._prior_events",
        "self._prior_history",
    ):
        assert forbidden_priv not in plugin_src

    cfg = Config()
    sess = create_tango_analysis_session(cfg, session_id="r7-sess", tracking_enabled=True)
    native = movement_core._backend.load_native()
    assert movement_core.engine_backend == "rust"
    assert isinstance(sess.core_session._native, native.NativeAnalysisSession)

    # §6.2 strict session isolation: wrong session_id envelope is rejected atomically.
    wrong_env = _to_envelope(0.0, _full_pose(0.2), session_id="wrong-sess")
    with pytest.raises(ContractValidationError, match="session_id"):
        sess.process_observation(wrong_env)
    assert sess.frame_index == 0
    assert sess.last_timestamp is None
    assert sess.history == ()

    # Read-only callback mappings preserve opaque community_observation identity.
    opaque_token = object()
    reg = create_tango_registry(cfg)
    seen: list[tuple[bool, bool, bool, bool]] = []
    orig_compute = reg._callbacks["tango_head_pitch"]

    def _inspecting_cb(ctx: MetricEvaluationContext, deps: MappingProxyType[str, MetricValue]) -> MetricValue:
        seen.append(
            (
                isinstance(ctx.pose, MappingProxyType),
                isinstance(ctx.params, MappingProxyType),
                isinstance(deps, MappingProxyType),
                ctx.params.get("opaque_sentinel") is opaque_token,
            )
        )
        return orig_compute(ctx, deps)

    reg._callbacks["tango_head_pitch"] = _inspecting_cb  # type: ignore[assignment]
    plugin_sess = TangoAnalysisSession(
        PipelineConfig(
            session_id="r7-cb",
            metric_config=MetricExecutionConfig(requested_metrics=("tango_head_pitch",)),
        ),
        registry=reg,
    )
    plugin_sess.process_continuous_observation(
        0.0, 640, 480, [], params={"opaque_sentinel": opaque_token}
    )
    plugin_sess.process_observation(
        _to_envelope(0.1, _full_pose(0.05), session_id="r7-cb"),
        params={"opaque_sentinel": opaque_token},
    )
    assert seen == [(True, True, True, True)]
