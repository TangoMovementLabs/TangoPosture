"""Unit tests for reference video import, YouTube provenance, virtual clip decoding,
soundtrack analysis, relinking, and teacher-vs-practice comparison.
"""

from __future__ import annotations

import hashlib
import io
import math
import shutil
import wave
from itertools import count
from pathlib import Path

import cv2
import numpy as np
import pytest

from tango_posture.config import Config
from tango_posture.domain import FrameObservation, Landmark
from tango_posture.models import analysis_model_path, model_manifest
from tango_posture.references.coach import coach_notes_for_frame, render_coach_frame_overlay
from tango_posture.references.companions import load_report_coach_data, load_report_movement_data
from tango_posture.references.comparison import compare_clips, relink_report_video
from tango_posture.references.constants import (
    MAX_IMPORT_RANGE_SECONDS,
    SOUNDTRACK_SAMPLE_RATE,
    SOUNDTRACK_SOURCE_LABEL,
)
from tango_posture.references.downloads import (
    _download_with_subprocess,
    download_facebook_reel,
    download_youtube_video,
    imports_directory,
)
from tango_posture.references.errors import ImportCancelledError
from tango_posture.references.links import (
    YouTubeClockAlignment,
    YouTubeSourceLink,
    build_youtube_open_url,
    parse_facebook_reel_url,
    parse_youtube_url,
)
from tango_posture.references.pipeline import analyse_imported_clip
from tango_posture.references.soundtrack import (
    analyse_video_soundtrack,
    decode_video_audio_segment,
)
from tango_posture.references.video import (
    iter_virtual_clip_frames,
    probe_import_video,
    validate_clip_range,
)
from tango_posture.review import read_report


def test_review_skeleton_uses_same_frame_measurements_instead_of_lagging_display_pose(monkeypatch):
    seen = {}
    data = {"width": 160, "height": 120, "frames": {
        "5": {"timestamp": 0.5, "poses": [{"nose": [0.2, 0.3, 0, 1, 1]}],
              "measurement_poses": [{"nose": [0.8, 0.3, 0, 1, 1]}]},
    }}

    def render(image, observation, *args, **kwargs):
        seen["observation"] = observation
        return image

    monkeypatch.setattr("tango_posture.references.coach.draw", render)
    render_coach_frame_overlay(np.zeros((120, 160, 3), np.uint8), data, 5, Config())
    assert seen["observation"].timestamp == 0.5
    assert seen["observation"].poses[0]["nose"].x == 0.8
    assert data["frames"]["5"]["poses"][0]["nose"][0] == 0.2


def _write_test_video(
    path: Path,
    *,
    fps: float = 10.0,
    duration_seconds: float = 6.0,
    width: int = 160,
    height: int = 120,
) -> Path:
    total_frames = round(fps * duration_seconds)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter.fourcc(*"MJPG"), fps, (width, height)
    )
    assert writer.isOpened()
    for idx in range(total_frames):
        val = int((idx * 7) % 250)
        frame = np.full((height, width, 3), val, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.mark.parametrize("variant", ["lite", "full", "heavy"])
def test_offline_analysis_dispatches_selected_model_and_records_its_identity(
    tmp_path, monkeypatch, variant,
):
    monkeypatch.chdir(tmp_path)
    video = _write_test_video(tmp_path / "clip.avi", duration_seconds=0.3)
    payload = f"{variant} analysis weights".encode()
    digest = hashlib.sha256(payload).hexdigest()
    manifest = model_manifest(variant)
    monkeypatch.setitem(manifest, "sha256", digest)
    downloads, loaded, progress = [], [], []

    def download(url, **kwargs):
        downloads.append(url)
        return io.BytesIO(payload)

    class Estimator:
        def __init__(self, path, *, variant):
            loaded.append((path, variant))

        def estimate(self, image, timestamp):
            return FrameObservation(timestamp, image.shape[1], image.shape[0], [])

        def close(self):
            pass

    monkeypatch.setattr("urllib.request.urlopen", download)
    monkeypatch.setattr("tango_posture.references.pipeline.MediaPipeEstimator", Estimator)
    cfg = Config(
        model_path=str(tmp_path / "live_lite.task"), data_dir=str(tmp_path / "data"),
        analysis_model=variant, beat_tracking=False,
    )
    result = analyse_imported_clip(
        video_path=video, cfg=cfg, selected_out=0.3,
        progress_callback=lambda current, total, message: progress.append(message),
    )
    assert loaded == [(analysis_model_path(cfg), variant)]
    assert downloads == [manifest["source_url"]]
    assert result.coach_data["model_hash"] == digest
    assert result.coach_data["model_variant"] == variant
    report = result.report_path.read_text(encoding="utf-8")
    assert f"| Pose Model | MediaPipe Pose Landmarker {variant.capitalize()} |" in report
    assert f"| Pose Model Version | `{manifest['version']}` |" in report
    assert f"| Pose Model SHA-256 | `{digest}` |" in report
    assert any(f"frames with {variant.capitalize()}" in message for message in progress)
    if variant != "lite":
        assert not (tmp_path / "live_lite.task").exists()


def test_incompatible_analysis_model_rejects_calibration_before_download(tmp_path, monkeypatch, reference):
    video = _write_test_video(tmp_path / "clip.avi", duration_seconds=0.3)

    def forbidden(*args, **kwargs):
        raise AssertionError("An incompatible calibration must be rejected before downloading")

    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    with pytest.raises(ValueError, match="model"):
        analyse_imported_clip(
            video_path=video, cfg=Config(data_dir=str(tmp_path), analysis_model="heavy"),
            selected_out=0.3, analysis_mode="posture", reference=reference,
        )


def _make_pose_for_time(
    t: float,
    *,
    pivot_window: tuple[float, float] | None = (2.0, 2.6),
    step_at: float | None = 3.2,
    crop_feet: bool = False,
    unstable: bool = False,
) -> tuple[list[dict[str, Landmark]], list[dict[str, Landmark]]]:
    jitter = 0.08 * math.sin(t * 17.0) if unstable else 0.0
    yaw_rad = 0.0
    if pivot_window is not None and pivot_window[0] <= t <= pivot_window[1]:
        frac = (t - pivot_window[0]) / max(1e-6, pivot_window[1] - pivot_window[0])
        yaw_rad = math.radians(95.0 * frac)
    elif pivot_window is not None and t > pivot_window[1]:
        yaw_rad = math.radians(95.0)

    step_shift = 0.0
    if step_at is not None:
        if t < step_at - 0.2:
            step_shift = 0.0
        elif t <= step_at:
            step_shift = 0.12 * ((t - (step_at - 0.2)) / 0.2)
        else:
            step_shift = 0.12

    foot_conf = 0.10 if crop_feet else 0.95
    foot_y = 1.15 if crop_feet else 0.88
    ankle_conf = 0.92
    ankle_y = 0.88

    span_2d = max(0.06, 0.09 * abs(math.cos(yaw_rad)) + 0.06)
    pose_2d: dict[str, Landmark] = {
        "nose": Landmark(0.52 + jitter, 0.18, 0.96, 0.96, 0.0),
        "left_ear": Landmark(0.49 + jitter, 0.19, 0.95, 0.95, 0.0),
        "right_ear": Landmark(0.51 + jitter, 0.19, 0.95, 0.95, 0.0),
        "left_shoulder": Landmark(0.50 - span_2d + jitter, 0.30, 0.96, 0.96, 0.0),
        "right_shoulder": Landmark(0.50 + span_2d, 0.30, 0.96, 0.96, 0.0),
        "left_elbow": Landmark(0.42, 0.38, 0.92, 0.92, 0.0),
        "right_elbow": Landmark(0.58, 0.38, 0.92, 0.92, 0.0),
        "left_wrist": Landmark(0.38, 0.30, 0.92, 0.92, 0.0),
        "right_wrist": Landmark(0.60, 0.38, 0.92, 0.92, 0.0),
        "left_hip": Landmark(0.50 - span_2d, 0.54, 0.96, 0.96, 0.0),
        "right_hip": Landmark(0.50 + span_2d, 0.54, 0.96, 0.96, 0.0),
        "left_knee": Landmark(0.47, 0.71, 0.94, 0.94, 0.0),
        "right_knee": Landmark(0.53 + step_shift * 0.5, 0.71, 0.94, 0.94, 0.0),
        "left_ankle": Landmark(0.46, ankle_y, ankle_conf, ankle_conf, 0.0),
        "right_ankle": Landmark(0.54 + step_shift, ankle_y, ankle_conf, ankle_conf, 0.0),
        "left_heel": Landmark(0.44, foot_y + 0.02, foot_conf, foot_conf, 0.0),
        "right_heel": Landmark(0.52 + step_shift, foot_y + 0.02, foot_conf, foot_conf, 0.0),
        "left_foot_index": Landmark(0.50, foot_y + 0.02, foot_conf, foot_conf, 0.0),
        "right_foot_index": Landmark(
            0.58 + step_shift, foot_y + 0.02, foot_conf, foot_conf, 0.0
        ),
    }
    dx_3d = 0.14 * math.cos(yaw_rad)
    dz_3d = 0.14 * math.sin(yaw_rad)
    world_pose: dict[str, Landmark] = {
        **pose_2d,
        "left_hip": Landmark(-dx_3d, 0.0, 0.96, 0.96, -dz_3d),
        "right_hip": Landmark(dx_3d, 0.0, 0.96, 0.96, dz_3d),
    }
    return ([pose_2d], [world_pose])


class _SyntheticEstimator:
    def __init__(
        self,
        *,
        pivot_window: tuple[float, float] | None = (2.0, 2.6),
        step_at: float | None = 3.2,
        crop_feet: bool = False,
        multi_person: bool = False,
        unstable: bool = False,
    ) -> None:
        self.pivot_window = pivot_window
        self.step_at = step_at
        self.crop_feet = crop_feet
        self.multi_person = multi_person
        self.unstable = unstable

    def estimate(self, image: np.ndarray, timestamp: float) -> FrameObservation:
        h, w = int(image.shape[0]), int(image.shape[1])
        poses, world_poses = _make_pose_for_time(
            timestamp,
            pivot_window=self.pivot_window,
            step_at=self.step_at,
            crop_feet=self.crop_feet,
            unstable=self.unstable,
        )
        if self.multi_person:
            poses = [poses[0], poses[0]]
            world_poses = [world_poses[0], world_poses[0]]
        return FrameObservation(
            timestamp=timestamp,
            width=w,
            height=h,
            poses=poses,
            world_poses=world_poses,
        )

    def close(self) -> None:
        pass


def test_youtube_url_validation_and_canonicalisation():
    # Standard watch URL with tracking & playlist params
    link = parse_youtube_url(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL123&si=track99&t=1m30s"
    )
    assert link is not None
    assert link.video_id == "dQw4w9WgXcQ"
    assert link.canonical_url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert link.anchor_seconds == pytest.approx(90.0)
    assert build_youtube_open_url(link) == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=90s"

    # Short youtu.be link and mobile Shorts link
    short = parse_youtube_url("https://youtu.be/abcDEF123_-?start=42")
    assert short is not None
    assert short.video_id == "abcDEF123_-"
    assert short.canonical_url == "https://www.youtube.com/watch?v=abcDEF123_-"
    assert short.anchor_seconds == pytest.approx(42.0)

    shorts = parse_youtube_url("https://m.youtube.com/shorts/xyz98765432?feature=share")
    assert shorts is not None
    assert shorts.video_id == "xyz98765432"
    assert shorts.canonical_url == "https://www.youtube.com/watch?v=xyz98765432"
    assert shorts.anchor_seconds is None

    # Reject non-HTTPS, lookalike domains, embedded credentials, and bad IDs
    for invalid in (
        "http://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://notyoutube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com.evil.example/watch?v=dQw4w9WgXcQ",
        "https://user:pass@www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=-5",
    ):
        with pytest.raises(ValueError):
            parse_youtube_url(invalid)


def test_facebook_reel_url_validation_and_canonicalisation():
    reel = parse_facebook_reel_url("https://www.facebook.com/reel/123456789012345/")
    assert reel is not None
    assert reel.reel_id == "123456789012345"
    assert reel.canonical_url == "https://www.facebook.com/reel/123456789012345/"

    reels = parse_facebook_reel_url("https://m.facebook.com/reels/987654321?mibextid=share")
    assert reels is not None
    assert reels.canonical_url == "https://www.facebook.com/reel/987654321/"

    shared = parse_facebook_reel_url("https://www.facebook.com/share/r/AbCdEf_123/?mibextid=share")
    assert shared is not None
    assert shared.canonical_url == "https://www.facebook.com/share/r/AbCdEf_123/"

    for invalid in (
        "http://www.facebook.com/reel/123456789012345/",
        "https://facebook.com.evil.example/reel/123456789012345/",
        "https://user:pass@www.facebook.com/reel/123456789012345/",
        "https://www.facebook.com/watch/?v=123456789012345",
        "https://www.facebook.com/reel/not-a-number/",
        "https://www.facebook.com:8443/reel/123456789012345/",
    ):
        with pytest.raises(ValueError):
            parse_facebook_reel_url(invalid)


def test_youtube_independent_clock_alignment():
    alignment = YouTubeClockAlignment(
        local_source_seconds=12.0,
        youtube_seconds=45.0,
        confirmed_same_edit=True,
        source_sha256="sha-original",
        youtube_video_id="dQw4w9WgXcQ",
    )
    assert alignment.youtube_timestamp_at(
        15.5,
        source_sha256="sha-original",
        youtube_video_id="dQw4w9WgXcQ",
        clip_in=10.0,
        clip_out=20.0,
    ) == pytest.approx(48.5)

    # Outside clip bounds -> None
    assert (
        alignment.youtube_timestamp_at(
            25.0,
            source_sha256="sha-original",
            youtube_video_id="dQw4w9WgXcQ",
            clip_in=10.0,
            clip_out=20.0,
        )
        is None
    )
    # Changed file SHA or YouTube video ID -> invalidated
    assert (
        alignment.youtube_timestamp_at(
            15.0,
            source_sha256="sha-different",
            youtube_video_id="dQw4w9WgXcQ",
            clip_in=10.0,
            clip_out=20.0,
        )
        is None
    )
    assert (
        alignment.youtube_timestamp_at(
            15.0,
            source_sha256="sha-original",
            youtube_video_id="otherVideo1",
            clip_in=10.0,
            clip_out=20.0,
        )
        is None
    )


@pytest.mark.parametrize("duration,fps_label", [(0.0, "N/A"), (0.002, "500.0 FPS")])
def test_import_processing_fps_handles_timer_resolution(tmp_path, monkeypatch, duration, fps_label):
    ticks = count(0.0, duration)
    monkeypatch.setattr('tango_posture.references.pipeline.time.perf_counter', lambda: next(ticks))
    video_path = _write_test_video(tmp_path / "short.avi", duration_seconds=1.0)
    result = analyse_imported_clip(
        video_path=video_path,
        cfg=Config(data_dir=str(tmp_path / "data")),
        report_dir=tmp_path / "reports",
        selected_in=0.0,
        selected_out=1.0,
        analysis_mode="movement",
        analyse_soundtrack=False,
        estimator_factory=_SyntheticEstimator,
    )
    report = result.report_path.read_text(encoding="utf-8")
    assert f"| Runtime Throughput & Latency | `{fps_label}`" in report


def test_virtual_clip_range_decoding_and_limits(tmp_path):
    video_path = _write_test_video(tmp_path / "teacher.avi", fps=10.0, duration_seconds=6.0)
    orig_bytes = video_path.read_bytes()
    probe = probe_import_video(video_path)
    assert probe.frame_count == 60
    assert probe.duration_seconds == pytest.approx(6.0, abs=0.2)

    # Accept exact 5-minute (300s) range and reject range > MAX_IMPORT_RANGE_SECONDS or out <= in
    assert MAX_IMPORT_RANGE_SECONDS == 300.0
    with pytest.raises(ValueError, match="greater than in-point"):
        validate_clip_range(probe, 3.0, 2.0)
    fake_long_probe = probe.__class__(
        path=probe.path,
        size_bytes=probe.size_bytes,
        duration_seconds=600.0,
        fps=probe.fps,
        frame_count=6000,
        width=probe.width,
        height=probe.height,
    )
    assert validate_clip_range(fake_long_probe, 10.0, 10.0 + MAX_IMPORT_RANGE_SECONDS) == (
        10.0,
        310.0,
    )
    with pytest.raises(ValueError, match="exceeds maximum allowed duration"):
        validate_clip_range(fake_long_probe, 10.0, 10.0 + MAX_IMPORT_RANGE_SECONDS + 5.0)

    # Decode sub-range [1.5, 3.5) and verify half-open interval & coordinate mapping
    frames = list(iter_virtual_clip_frames(video_path, 1.5, 3.5, probe=probe))
    assert len(frames) == 20
    assert frames[0].source_time == pytest.approx(1.5, abs=0.05)
    assert frames[0].clip_time == pytest.approx(0.0, abs=0.05)
    assert frames[-1].source_time < 3.5
    for f in frames:
        assert f.clip_time == pytest.approx(f.source_time - 1.5, abs=1e-6)
    # Original file is completely untouched
    assert video_path.read_bytes() == orig_bytes


def test_soundtrack_decode_enforces_five_minute_range_and_timeout(tmp_path, monkeypatch):
    video_path = _write_test_video(tmp_path / "long_clip.avi", fps=10.0, duration_seconds=1.0)
    monkeypatch.setattr("tango_posture.references.soundtrack.shutil.which", lambda name: name)
    monkeypatch.setattr(
        "tango_posture.references.soundtrack._probe_audio_stream_offset",
        lambda path, ffprobe: (True, 0.0, ""),
    )

    samples_over, _offset_over, err_over = decode_video_audio_segment(
        video_path, 0.0, MAX_IMPORT_RANGE_SECONDS + 2.0
    )
    assert samples_over is None
    assert "invalid" in err_over.lower()

    captured: dict[str, object] = {}

    class _FakeProc:
        returncode = 0
        stdout = np.zeros(16, dtype=np.float32).tobytes()
        stderr = b""

    def fake_run(cmd, **kwargs):
        captured["timeout"] = kwargs.get("timeout")
        return _FakeProc()

    monkeypatch.setattr("tango_posture.references.soundtrack.subprocess.run", fake_run)
    samples_ok, offset_ok, err_ok = decode_video_audio_segment(
        video_path, 0.0, MAX_IMPORT_RANGE_SECONDS
    )
    assert samples_ok is not None
    assert samples_ok.size == 16
    assert offset_ok == 0.0
    assert err_ok == ""
    assert float(captured["timeout"]) >= 60.0


def test_movement_import_never_builds_fallback_coaching(tmp_path, monkeypatch):
    video_path = _write_test_video(tmp_path / "clip.avi", duration_seconds=0.5)

    def forbidden(*args, **kwargs):
        raise AssertionError("Movement import must not build threshold-based coaching")

    monkeypatch.setattr("tango_posture.references.pipeline._build_coach_frame_entry", forbidden)
    result = analyse_imported_clip(
        video_path=video_path,
        cfg=Config(data_dir=str(tmp_path / "data")),
        selected_out=0.5,
        estimator_factory=_SyntheticEstimator,
    )
    assert result.coach_data["frames"]
    assert all(entry["measurement_poses"] for entry in result.coach_data["frames"].values())
    assert not result.coach_data["settings_coaching"]


def test_offline_import_movement_and_posture_modes_and_calibration_exclusion(tmp_path):
    video_path = _write_test_video(tmp_path / "clip.avi", fps=15.0, duration_seconds=6.0)
    cfg = Config(
        data_dir=str(tmp_path / "data"),
        allow_all_angles=True,
        calibration_duration=2.0,
        calibration_valid_duration=1.5,
        calibration_samples=15,
    )

    # 1. Movement review mode (uncalibrated) with YouTube link
    res_mov = analyse_imported_clip(
        video_path=video_path,
        cfg=cfg,
        report_dir=tmp_path / "reports",
        selected_in=1.0,
        selected_out=5.0,
        title="Milonga Turn Study",
        youtube_url="https://youtu.be/dQw4w9WgXcQ?t=30",
        analysis_mode="movement",
        estimator_factory=lambda: _SyntheticEstimator(pivot_window=(2.0, 2.6), step_at=3.2),
    )
    assert res_mov.report_path.is_file()
    assert res_mov.metadata_path.is_file()
    assert res_mov.movement_path.is_file()
    assert res_mov.coverage["pivots"].status == "detected"
    assert res_mov.coverage["steps"].status == "detected"
    assert res_mov.coverage["posture"].status == "disabled"
    assert res_mov.coverage["posture"].event_count == 0
    assert all(
        "message" not in entry and "alerts" not in entry and "measurement_poses" in entry
        for entry in res_mov.coach_data["frames"].values()
    )
    # Exported markdown omits full absolute local path
    md_text = res_mov.report_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in md_text
    assert "https://www.youtube.com/watch?v=dQw4w9WgXcQ" in md_text
    assert all(text not in md_text for text in (
        "BAD HEAD ALIGNMENT", "LOWER YOUR SHOULDERS", "BEND YOUR KNEES",
        "Confirmed Axis Curvature Alerts",
    ))

    # 2. Reference-relative posture review with calibration interval [0.5, 2.5) inside [0.5, 5.5)
    res_posture = analyse_imported_clip(
        video_path=video_path,
        cfg=cfg,
        report_dir=tmp_path / "reports",
        selected_in=0.5,
        selected_out=5.5,
        title="Calibrated Study",
        analysis_mode="posture",
        calibration_interval=(0.5, 2.5),
        estimator_factory=lambda: _SyntheticEstimator(pivot_window=(3.2, 3.8), step_at=4.2),
    )
    assert res_posture.reference is not None
    record = read_report(res_posture.report_path)
    assert record.is_imported_reference
    assert record.clip_range == pytest.approx((0.5, 5.5))

    # 3. Unstable calibration interval is rejected with a clear reason
    with pytest.raises(ValueError, match="Calibration rejected"):
        analyse_imported_clip(
            video_path=video_path,
            cfg=cfg,
            report_dir=tmp_path / "reports",
            selected_in=0.5,
            selected_out=5.5,
            analysis_mode="posture",
            calibration_interval=(0.5, 2.5),
            estimator_factory=lambda: _SyntheticEstimator(unstable=True),
        )


def test_poor_footage_reports_not_enough_evidence_without_fabricating_events(tmp_path):
    video_path = _write_test_video(tmp_path / "cropped.avi", fps=15.0, duration_seconds=4.0)
    cfg = Config(data_dir=str(tmp_path / "data"), allow_all_angles=True)

    # Cropped feet -> steps family reports not_enough_evidence with 0 events
    res_cropped = analyse_imported_clip(
        video_path=video_path,
        cfg=cfg,
        report_dir=tmp_path / "reports",
        selected_in=0.0,
        selected_out=4.0,
        analysis_mode="movement",
        estimator_factory=lambda: _SyntheticEstimator(crop_feet=True, pivot_window=None, step_at=None),
    )
    assert res_cropped.coverage["steps"].status == "not_enough_evidence"
    assert res_cropped.coverage["steps"].event_count == 0
    assert res_cropped.coverage["pivots"].status == "no_events_detected"

    # Multi-person footage -> posture is disabled, pivots and steps lack evidence.
    res_multi = analyse_imported_clip(
        video_path=video_path,
        cfg=cfg,
        report_dir=tmp_path / "reports",
        selected_in=0.0,
        selected_out=4.0,
        analysis_mode="movement",
        estimator_factory=lambda: _SyntheticEstimator(multi_person=True),
    )
    assert res_multi.coverage["posture"].status == "disabled"
    assert res_multi.coverage["pivots"].status == "not_enough_evidence"
    assert res_multi.coverage["steps"].status == "not_enough_evidence"


def test_reopen_and_relink_verifies_sha256_identity(tmp_path):
    video_path = _write_test_video(tmp_path / "original.avi", fps=15.0, duration_seconds=4.0)
    cfg = Config(data_dir=str(tmp_path / "data"), allow_all_angles=True)
    res = analyse_imported_clip(
        video_path=video_path,
        cfg=cfg,
        report_dir=tmp_path / "reports",
        selected_in=0.5,
        selected_out=3.5,
        youtube_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        youtube_alignment=YouTubeClockAlignment(
            local_source_seconds=1.0,
            youtube_seconds=20.0,
            confirmed_same_edit=True,
            source_sha256="",  # will be set below via relink test
            youtube_video_id="dQw4w9WgXcQ",
        ),
        analysis_mode="movement",
        estimator_factory=_SyntheticEstimator,
    )

    # Move the video file to a new directory
    moved_dir = tmp_path / "moved"
    moved_dir.mkdir()
    moved_video = moved_dir / "relocated_teacher.avi"
    shutil.move(str(video_path), str(moved_video))

    record = read_report(res.report_path)
    outcome_same = relink_report_video(record, moved_video)
    assert outcome_same.exact_match is True
    reloaded = read_report(res.report_path)
    assert reloaded.recorded_video == moved_video.resolve()
    assert load_report_movement_data(reloaded) is not None

    # Relinking to a different/edited video clears stale overlays and alignments
    edited_video = _write_test_video(tmp_path / "edited.avi", fps=15.0, duration_seconds=3.0)
    outcome_diff = relink_report_video(reloaded, edited_video)
    assert outcome_diff.exact_match is False
    reloaded_diff = read_report(res.report_path)
    assert reloaded_diff.relinked_content_changed is True
    assert load_report_movement_data(reloaded_diff) is None
    assert reloaded_diff.youtube_alignment is None


def test_video_soundtrack_analysis_silent_vs_rhythmic(tmp_path):
    video_path = _write_test_video(tmp_path / "musical.avi", fps=15.0, duration_seconds=6.0)
    wav_path = video_path.with_suffix(".wav")
    frame_times = [(i, i / 15.0, i / 15.0) for i in range(90)]
    cfg = Config(tango_bpm=120.0, beat_analysis_seconds=1.5)

    # 1. Silent WAV -> no fake clock beats
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SOUNDTRACK_SAMPLE_RATE)
        wf.writeframes(np.zeros(SOUNDTRACK_SAMPLE_RATE * 6, dtype=np.int16).tobytes())

    silent_res = analyse_video_soundtrack(
        video_path, 0.0, 6.0, frame_times, cfg, enabled=True
    )
    assert silent_res.available is True
    assert silent_res.counted_beats == 0
    assert silent_res.status == "no_events_detected"

    # 2. Rhythmic 120 BPM pulse train (every 0.5s) -> detected beats with "Video soundtrack" source
    sr = SOUNDTRACK_SAMPLE_RATE
    t = np.arange(sr * 6, dtype=np.float64) / sr
    signal = np.zeros_like(t)
    for beat_sec in np.arange(0.25, 5.8, 0.5):
        mask = (t >= beat_sec) & (t < beat_sec + 0.05)
        signal[mask] = 0.85 * np.sin(2.0 * np.pi * 110.0 * (t[mask] - beat_sec))
    pcm16 = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    beat_res = analyse_video_soundtrack(
        video_path, 0.0, 6.0, frame_times, cfg, enabled=True
    )
    assert beat_res.available is True
    assert beat_res.status == "detected"
    assert beat_res.source == SOUNDTRACK_SOURCE_LABEL
    assert beat_res.counted_beats >= 4
    assert beat_res.estimated_bpm is not None


def test_teacher_vs_practice_comparison_anchors_and_bounds(tmp_path):
    teacher_vid = _write_test_video(tmp_path / "teacher.avi", fps=15.0, duration_seconds=6.0)
    practice_vid = _write_test_video(tmp_path / "practice.avi", fps=15.0, duration_seconds=5.0)
    cfg_teacher = Config(data_dir=str(tmp_path / "data"), side="left", facing="right", allow_all_angles=True)
    cfg_practice = Config(data_dir=str(tmp_path / "data"), side="right", facing="left", allow_all_angles=True)

    teacher_res = analyse_imported_clip(
        video_path=teacher_vid,
        cfg=cfg_teacher,
        report_dir=tmp_path / "reports",
        selected_in=1.0,
        selected_out=5.0,
        title="Teacher Example",
        analysis_mode="movement",
        estimator_factory=lambda: _SyntheticEstimator(pivot_window=(2.5, 3.1), step_at=3.4),
    )
    practice_res = analyse_imported_clip(
        video_path=practice_vid,
        cfg=cfg_practice,
        report_dir=tmp_path / "reports",
        selected_in=0.0,
        selected_out=4.0,
        title="My Practice",
        analysis_mode="movement",
        estimator_factory=lambda: _SyntheticEstimator(pivot_window=(1.7, 2.3), step_at=2.6),
    )

    teacher_rec = read_report(teacher_res.report_path)
    practice_rec = read_report(practice_res.report_path)

    # Teacher pivot is at source_time=2.5s (clip_time=1.5s); practice pivot is at source_time=1.7s (clip_time=1.7s)
    # Set both anchors at clip_time=1.5s so practice pivot is +200ms relative to teacher anchor
    cmp = compare_clips(
        teacher_rec,
        practice_rec,
        anchor_left_clip_time=1.5,
        anchor_right_clip_time=1.5,
    )
    assert cmp.pivot_comparison["supported"] is True
    assert cmp.pivot_comparison["direction_match"] is True
    assert cmp.pivot_comparison["delta_onset_ms"] == pytest.approx(200.0, abs=80.0)
    assert cmp.step_comparison["supported"] is True
    assert any("Camera view differs" in w for w in cmp.comparability_warnings)

    # Verify boundary clamping when seeking past clip bounds
    sync_point = cmp.sync_at_offset(
        10.0, left_in=1.0, left_out=5.0, right_in=0.0, right_out=4.0
    )
    assert sync_point.left_at_boundary is True
    assert sync_point.right_at_boundary is True
    assert sync_point.left_clip_time == pytest.approx(4.0)
    assert sync_point.right_clip_time == pytest.approx(4.0)


def test_direct_youtube_download_caching_and_full_open_coach_analysis(tmp_path, monkeypatch):
    cfg = Config(data_dir=str(tmp_path / "data"), side="left", facing="right", allow_all_angles=True)
    calls: list[tuple[str, Path]] = []

    def _fake_downloader(canonical_url: str, target_path: Path) -> Path:
        calls.append((canonical_url, target_path))
        return _write_test_video(target_path, fps=15.0, duration_seconds=5.0)

    # 1. Direct download validates URL, writes youtube_<id>.mp4, and reuses cached file on repeat
    imp_dir = imports_directory(cfg.data_dir)
    downloaded_path, link = download_youtube_video(
        "https://youtu.be/dQw4w9WgXcQ?t=1",
        imp_dir,
        downloader=_fake_downloader,
    )
    assert len(calls) == 1
    assert calls[0][0] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert downloaded_path.name == "youtube_dQw4w9WgXcQ.mp4"
    assert link.video_id == "dQw4w9WgXcQ"
    assert link.anchor_seconds == pytest.approx(1.0)

    cached_path, _ = download_youtube_video(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        imp_dir,
        downloader=_fake_downloader,
    )
    assert cached_path == downloaded_path
    assert len(calls) == 1  # Reused cached file without invoking downloader again

    # Cancellation check before download
    with pytest.raises(ImportCancelledError):
        download_youtube_video(
            "https://youtu.be/oHg5SJYRHA0",
            imp_dir,
            cancel_check=lambda: True,
            downloader=_fake_downloader,
        )

    # Missing yt-dlp surfaces clear actionable error when no downloader is available
    monkeypatch.setattr('tango_posture.references.downloads._find_ytdlp_command', lambda: None)
    monkeypatch.setitem(__import__("sys").modules, "yt_dlp", None)
    with pytest.raises(ValueError, match="Cannot download from YouTube: 'yt-dlp' is not installed"):
        download_youtube_video("https://youtu.be/oHg5SJYRHA0", imp_dir)

    # 2. One-step analyse_imported_clip from YouTube URL (blank video_path)
    res = analyse_imported_clip(
        video_path="",
        youtube_url="https://youtu.be/9bZkp7q19f0?t=1",
        cfg=cfg,
        report_dir=tmp_path / "reports",
        title="YouTube Direct Study",
        analysis_mode="movement",
        analyse_soundtrack=True,
        estimator_factory=lambda: _SyntheticEstimator(pivot_window=(2.0, 2.7), step_at=3.2),
        youtube_downloader=_fake_downloader,
    )
    assert res.video_path.name == "youtube_9bZkp7q19f0.mp4"
    assert res.selected_in == pytest.approx(1.0)
    assert res.selected_out == pytest.approx(5.0)
    assert res.youtube_alignment is not None
    assert res.youtube_alignment.confirmed_same_edit is True
    assert res.youtube_alignment.local_source_seconds == pytest.approx(1.0)
    assert res.youtube_alignment.youtube_seconds == pytest.approx(1.0)
    assert res.coach_path is not None and res.coach_path.is_file()

    # 3. Verify report Section 3.4, coach companion data, overlay rendering, and notes
    rec = read_report(res.report_path)
    assert "### 3.4 Movement Analysis (Pivots & Step Placements Timeline)" in rec.markdown
    assert "#### Pivots" in rec.markdown
    assert "#### Step Placements" in rec.markdown
    assert rec.recording_seconds(2.5, 15.0) == pytest.approx(2.5)
    assert rec.recording_seconds(2.5, 15.0, "Overlay") == pytest.approx(1.5)

    coach_data = load_report_coach_data(rec)
    assert coach_data is not None
    first_frame_idx = int(next(iter(coach_data["frames"].keys())))
    raw_img = np.full((120, 160, 3), 40, dtype=np.uint8)
    rendered = render_coach_frame_overlay(raw_img, coach_data, first_frame_idx, cfg)
    assert rendered.shape[0] >= 120 and rendered.shape[1] >= 960
    assert not np.array_equal(cv2.resize(raw_img, (rendered.shape[1], rendered.shape[0])), rendered)

    notes = coach_notes_for_frame(coach_data, first_frame_idx)
    assert notes is not None
    joined = "\n".join(notes)
    assert "Clip Movement Totals:" in joined
    assert "Role:" not in joined and "Torso axis:" not in joined


def test_facebook_reel_download_uses_validated_cache_and_injected_downloader(tmp_path):
    cfg = Config(data_dir=str(tmp_path / "data"))
    calls: list[tuple[str, Path]] = []

    def fake_downloader(canonical_url: str, target_path: Path) -> Path:
        calls.append((canonical_url, target_path))
        return _write_test_video(target_path, fps=10, duration_seconds=2.0)

    output_dir = imports_directory(cfg.data_dir)
    url = "https://m.facebook.com/reels/123456789012345?mibextid=share"
    video_path, link = download_facebook_reel(url, output_dir, downloader=fake_downloader)
    assert video_path.name == "facebook_reel_123456789012345.mp4"
    assert link.reel_id == "123456789012345"
    assert calls[0][0] == "https://www.facebook.com/reel/123456789012345/"

    cached_path, _ = download_facebook_reel(url, output_dir, downloader=fake_downloader)
    assert cached_path == video_path
    assert len(calls) == 1


def test_ytdlp_subprocess_uses_ssl_cert_file_not_unsupported_ca_option(tmp_path, monkeypatch):
    import tango_posture.references.downloads as reference_import

    ca_bundle = tmp_path / "ca-bundle.pem"
    ca_bundle.write_text("trusted test certificate bundle")
    monkeypatch.setattr(reference_import, "_trusted_ca_bundle", lambda: ca_bundle)
    captured: dict = {}

    class Process:
        returncode = 0

        def wait(self, timeout=None):
            return self.returncode

        def poll(self):
            return self.returncode

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs["env"]
        return Process()

    monkeypatch.setattr(reference_import.subprocess, "Popen", fake_popen)
    link = YouTubeSourceLink(
        canonical_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        video_id="dQw4w9WgXcQ",
    )

    _download_with_subprocess(
        ["yt-dlp"],
        link,
        tmp_path / "youtube_dQw4w9WgXcQ.mp4",
        None,
        "youtube_dQw4w9WgXcQ",
        "YouTube",
    )

    assert "--ca-certificate" not in captured["command"]
    assert captured["env"]["SSL_CERT_FILE"] == str(ca_bundle)


def test_facebook_reel_url_runs_import_pipeline_and_saves_provenance(tmp_path):
    cfg = Config(data_dir=str(tmp_path / "data"), allow_all_angles=True)

    def fake_downloader(_url: str, target_path: Path) -> Path:
        return _write_test_video(target_path, fps=15, duration_seconds=4.0)

    result = analyse_imported_clip(
        video_path="",
        facebook_url="https://www.facebook.com/reel/123456789012345/",
        cfg=cfg,
        report_dir=tmp_path / "reports",
        analysis_mode="movement",
        analyse_soundtrack=False,
        estimator_factory=_SyntheticEstimator,
        facebook_downloader=fake_downloader,
    )

    assert result.video_path.name == "facebook_reel_123456789012345.mp4"
    assert result.facebook_reel is not None
    assert result.facebook_reel.reel_id == "123456789012345"
    record = read_report(result.report_path)
    assert record.facebook_reel is not None
    assert record.facebook_reel["canonical_url"] == result.facebook_reel.canonical_url
    assert record.youtube_link is None
    assert result.coach_data is not None and result.coach_data["frames"]
