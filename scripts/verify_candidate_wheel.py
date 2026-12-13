"""Verify digest and binary provenance of an immutable MovementCore candidate wheel."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

_NATIVE_PREFIX = "movement_core/_native"


def sha256_file(path: Path) -> str:
    """Return uppercase hexadecimal SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _is_native_member(name: str) -> bool:
    return name.startswith(_NATIVE_PREFIX) and name.endswith((".pyd", ".so"))


def wheel_native_member_sha256(wheel_path: Path) -> tuple[str, str]:
    """Return ``(zip_member_name, uppercase_sha256)`` for ``movement_core._native`` in a wheel."""
    with zipfile.ZipFile(wheel_path, "r") as zf:
        matches = [name for name in zf.namelist() if _is_native_member(name)]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly 1 movement_core native extension in {wheel_path}, found {matches}"
            )
        member = matches[0]
        digest = hashlib.sha256()
        with zf.open(member, "r") as src:
            for chunk in iter(lambda: src.read(65536), b""):
                digest.update(chunk)
        return member, digest.hexdigest().upper()


def verify_wheel_digest(wheel_path: Path, expected_sha256: str) -> tuple[str, str, str]:
    """Validate ``wheel_path`` against ``expected_sha256`` and inspect its native extension."""
    actual_wheel = sha256_file(wheel_path)
    expected_norm = expected_sha256.strip().upper()
    if actual_wheel != expected_norm:
        raise ValueError(
            f"Candidate wheel SHA-256 mismatch: actual={actual_wheel}, expected={expected_norm}"
        )
    member, member_sha = wheel_native_member_sha256(wheel_path)
    return actual_wheel, member, member_sha


def _find_native_file(root_dir: Path) -> Path:
    candidates = sorted(
        p
        for p in root_dir.rglob("_native*")
        if p.is_file() and (p.suffix in (".pyd", ".so")) and p.parent.name == "movement_core"
    )
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly 1 movement_core native file under {root_dir}, found {candidates}"
        )
    return candidates[0]


def verify_installed_native(pkg_or_env_dir: Path, expected_native_sha256: str) -> tuple[Path, str]:
    """Verify the installed ``movement_core._native`` file matches ``expected_native_sha256``."""
    native_path = (
        pkg_or_env_dir
        if pkg_or_env_dir.is_file()
        else _find_native_file(pkg_or_env_dir)
    )
    actual = sha256_file(native_path)
    expected_norm = expected_native_sha256.strip().upper()
    if actual != expected_norm:
        raise ValueError(
            f"Installed native extension SHA-256 mismatch: actual={actual}, expected={expected_norm}"
        )
    return native_path, actual


def verify_bundle_native(dist_dir: Path, expected_native_sha256: str) -> tuple[Path, str]:
    """Verify the PyInstaller-bundled ``movement_core._native`` matches ``expected_native_sha256``."""
    native_path = _find_native_file(dist_dir)
    actual = sha256_file(native_path)
    expected_norm = expected_native_sha256.strip().upper()
    if actual != expected_norm:
        raise ValueError(
            f"Packaged bundle native extension SHA-256 mismatch: actual={actual}, expected={expected_norm}"
        )
    return native_path, actual


def _cmd_install(args: argparse.Namespace) -> int:
    wheel_path = Path(args.wheel).resolve()
    wheel_sha, member, native_sha = verify_wheel_digest(wheel_path, args.expected_wheel_sha256)
    py_exe = Path(args.python).resolve()
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--offline",
            "--no-deps",
            "--reinstall",
            "--python",
            str(py_exe),
            str(wheel_path),
        ],
        check=True,
    )
    probe = subprocess.run(
        [
            str(py_exe),
            "-I",
            "-c",
            "import movement_core; print(movement_core._native.__file__)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    installed_path = Path(probe.stdout.strip()).resolve()
    _, installed_sha = verify_installed_native(installed_path, native_sha)
    print(
        json.dumps(
            {
                "wheel": str(wheel_path),
                "wheel_sha256": wheel_sha,
                "wheel_member": member,
                "native_sha256": native_sha,
                "installed_native": str(installed_path),
                "installed_native_sha256": installed_sha,
            }
        )
    )
    return 0


def _cmd_verify_bundle(args: argparse.Namespace) -> int:
    wheel_path = Path(args.wheel).resolve()
    wheel_sha, member, native_sha = verify_wheel_digest(wheel_path, args.expected_wheel_sha256)
    dist_dir = Path(args.dist_dir).resolve()
    bundled_path, bundled_sha = verify_bundle_native(dist_dir, native_sha)
    print(
        json.dumps(
            {
                "wheel": str(wheel_path),
                "wheel_sha256": wheel_sha,
                "wheel_member": member,
                "native_sha256": native_sha,
                "bundled_native": str(bundled_path),
                "bundled_native_sha256": bundled_sha,
            }
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_inst = sub.add_parser("install")
    p_inst.add_argument("--wheel", required=True)
    p_inst.add_argument("--expected-wheel-sha256", required=True)
    p_inst.add_argument("--python", default=sys.executable)
    p_inst.set_defaults(func=_cmd_install)

    p_bundle = sub.add_parser("verify-bundle")
    p_bundle.add_argument("--wheel", required=True)
    p_bundle.add_argument("--expected-wheel-sha256", required=True)
    p_bundle.add_argument("--dist-dir", required=True)
    p_bundle.set_defaults(func=_cmd_verify_bundle)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
