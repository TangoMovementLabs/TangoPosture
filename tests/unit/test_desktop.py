import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from tango_posture import desktop


def test_desktop_uses_user_data_and_bundled_model(monkeypatch, tmp_path):
    from tango_posture import desktop_qt

    user_data = tmp_path / "Application Support" / "TangoPosture"
    model = tmp_path / "installed app" / "model.task"
    captured = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["TangoPosture"])
    monkeypatch.setattr(desktop, "data_directory", lambda: user_data)
    monkeypatch.setattr(desktop, "bundled_model", lambda: model)

    def launch(cfg):
        captured["cwd"] = Path.cwd()
        captured["model"] = cfg.model_path
        captured["data"] = cfg.data_dir
        return 0

    monkeypatch.setattr(desktop_qt, "launch_qt", launch)
    assert desktop.main() == 0
    assert captured == {"cwd": user_data, "model": str(model), "data": "data"}


def test_desktop_reloads_saved_settings_from_application_directory(monkeypatch, tmp_path):
    from tango_posture import desktop_qt

    user_data = tmp_path / "application"
    user_data.mkdir()
    (user_data / "settings.toml").write_text('analysis_model = "heavy"\ntango_bpm = 135\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["TangoPosture"])
    monkeypatch.setattr(desktop, "data_directory", lambda: user_data)
    captured = []
    monkeypatch.setattr(desktop_qt, "launch_qt", lambda cfg: captured.append(cfg) or 0)
    assert desktop.main() == 0
    assert captured[0].analysis_model == "heavy"
    assert captured[0].tango_bpm == 135


def test_default_desktop_starts_without_tk(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", """
import importlib.abc
import sys

class NoTk(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("tkinter", "_tkinter"):
            raise ImportError("Tk is unavailable")

sys.meta_path.insert(0, NoTk())
from PySide6.QtCore import QTimer
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication
from tango_posture.cli import main
from tango_posture.desktop_qt import main as desktop_main
from tango_posture.desktop_qt.theme import COLOR_BASE, COLOR_TEXT_PRIMARY

desktop_main.discover_cameras = lambda *_args, **_kwargs: []
app = QApplication(["TangoPosture", "-platform", "offscreen"])
timer = QTimer()
timer.setInterval(250)
timer.timeout.connect(lambda: app.exit(0))
timer.start()
result = main([])
assert app.palette().color(QPalette.ColorRole.Base).name().lower() == COLOR_BASE.lower()
assert app.palette().color(QPalette.ColorRole.Text).name().lower() == COLOR_TEXT_PRIMARY.lower()
if sys.platform == "win32":
    assert app.style().objectName() == "fusion"
assert "tkinter" not in sys.modules
assert "_tkinter" not in sys.modules
raise SystemExit(result)
"""],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_desktop_rejects_unexpected_arguments(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["TangoPosture", "--invalid"])
    with pytest.raises(ValueError, match="does not accept"):
        desktop.main()


def test_windows_desktop_data_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert desktop.data_directory() == tmp_path / "TangoPosture"


def test_macos_desktop_data_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert desktop.data_directory() == tmp_path / "Library" / "Application Support" / "TangoPosture"


def test_linux_desktop_data_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert desktop.data_directory() == tmp_path / ".local" / "share" / "TangoPosture"

    custom_xdg = tmp_path / "custom-xdg"
    monkeypatch.setenv("XDG_DATA_HOME", str(custom_xdg))
    assert desktop.data_directory() == custom_xdg / "TangoPosture"


@pytest.mark.parametrize("fails", [False, True])
def test_packaged_entry_logs_smoke_test_result(monkeypatch, tmp_path, fails):
    log = tmp_path / "smoke.log"
    monkeypatch.setenv("TANGOPOSTURE_SMOKE_LOG", str(log))
    monkeypatch.setattr(sys, "argv", ["TangoPosture", "--smoke-test"])
    stdout, stderr = sys.stdout, sys.stderr

    def main():
        print("Checking packaged dependencies")
        if fails:
            raise RuntimeError("Missing packaged native library")
        print("Desktop smoke test passed")
        return 0

    monkeypatch.setattr(desktop, "main", main)
    entry = Path(__file__).resolve().parents[2] / "scripts" / "desktop_entry.py"
    namespace = runpy.run_path(str(entry))
    assert namespace["run"]() == (1 if fails else 0)
    content = log.read_text(encoding="utf-8")
    assert "Checking packaged dependencies" in content
    if fails:
        assert "Traceback" in content and "Missing packaged native library" in content
        assert "Desktop smoke test passed" not in content
    else:
        assert "Desktop smoke test passed" in content
    assert sys.stdout is stdout and sys.stderr is stderr


def test_packaged_entry_preserves_normal_launch_errors(monkeypatch, tmp_path):
    log = tmp_path / "smoke.log"
    monkeypatch.setenv("TANGOPOSTURE_SMOKE_LOG", str(log))
    monkeypatch.setattr(sys, "argv", ["TangoPosture"])

    def main():
        raise RuntimeError("Normal launch failed")

    monkeypatch.setattr(desktop, "main", main)
    entry = Path(__file__).resolve().parents[2] / "scripts" / "desktop_entry.py"
    namespace = runpy.run_path(str(entry))
    with pytest.raises(RuntimeError, match="Normal launch failed"):
        namespace["run"]()
    assert not log.exists()


def test_verify_candidate_wheel_digest_and_bundle_binary_match(tmp_path):
    import hashlib
    import importlib.util
    import zipfile

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "verify_candidate_wheel.py"
    spec = importlib.util.spec_from_file_location("verify_candidate_wheel", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    native_bytes = b"MZ-synthetic-native-extension"
    native_sha = hashlib.sha256(native_bytes).hexdigest().upper()
    whl_path = tmp_path / "movement_core-0.2.0-cp311-abi3-win_amd64.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr("movement_core/__init__.py", b"__version__ = '0.2.0'\n")
        zf.writestr("movement_core/_native.pyd", native_bytes)
    wheel_sha = hashlib.sha256(whl_path.read_bytes()).hexdigest().upper()

    got_wheel_sha, member, got_native_sha = mod.verify_wheel_digest(whl_path, wheel_sha)
    assert got_wheel_sha == wheel_sha
    assert member == "movement_core/_native.pyd"
    assert got_native_sha == native_sha

    with pytest.raises(ValueError, match="Candidate wheel SHA-256 mismatch"):
        mod.verify_wheel_digest(whl_path, "0" * 64)

    dist_pkg = tmp_path / "dist" / "TangoPosture" / "_internal" / "movement_core"
    dist_pkg.mkdir(parents=True)
    (dist_pkg / "_native.pyd").write_bytes(native_bytes)
    bundled_path, bundled_sha = mod.verify_bundle_native(tmp_path / "dist" / "TangoPosture", native_sha)
    assert bundled_path == dist_pkg / "_native.pyd"
    assert bundled_sha == native_sha

    (dist_pkg / "_native.pyd").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Packaged bundle native extension SHA-256 mismatch"):
        mod.verify_bundle_native(tmp_path / "dist" / "TangoPosture", native_sha)
