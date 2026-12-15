# MC-RUST-001 Stage R7 — TangoPostureOpenCommunity Cutover Candidate Report

> **Stage:** `R7 — Community Cutover Candidate`
>
> **Specification:** `MC-RUST-001` (`MovementCore_Rust_Migration_and_TangoPosture_Integration_Spec_v1.0.md`, Sections 7.2, 8, 9, 11, 12, and 15)
>
> **Owner:** Antigravity (`AI-003`) | **Independent QA:** Codex (`AI-004`) | **Decision Owner:** Founder
>
> **Status:** Complete locally on `feat/mc-rust-r7-community-cutover` (awaiting Codex QA and Founder approval before merge; `main` untouched)

---

## 1. Stage R7 Scope & Cutover Changes

1. **Pinned Verified `MovementCore` Rust Candidate (`pyproject.toml`, `uv.lock`):**
   - Pinned `movement-core[mediapipe]` to `TangoMovementLabs/MovementCore@d49b44ac460b0f0d328659d8444532ba9e101519` (`v0.2.0`, Stage R6 merged `develop` HEAD) and refreshed `uv.lock` (`movement-core==0.2.0` compiled with PyO3 `abi3-py311`).
   - Added `scripts/verify_candidate_wheel.py` (`install` and `verify-bundle` subcommands, covered by `tests/unit/test_desktop.py`) to verify the immutable candidate wheel SHA-256 (`1497FA544F060774C1A67ADB950DBE5207658DAA71EF16630B7F5376B64A497F`), install it offline without modifying the locked Git pin, and confirm bit-for-bit SHA-256 parity (`4A1D9FC182A5FE94169FBD357F25A490E49529DDBB785649D1D7E3307F73DAD3`) across the wheel member (`movement_core/_native.pyd`), the installed `.venv` extension, and the packaged PyInstaller bundle (`dist/TangoPosture/_internal/movement_core/_native.pyd`).
2. **Pure Composition Refactor (`src/tango_posture/core_plugin.py`):**
   - Replaced `class TangoAnalysisSession(AnalysisSession):` subclassing with pure composition (`class TangoAnalysisSession:` wrapping `self._session = AnalysisSession(...)`).
   - Eliminated all 12 private-state couplings (`_archived_events`, `_evaluators`, `_ensure_evaluators`, `_last_timestamp`, `_provider`, `_initial_anchors`, `_closed`, `_cancelled`, `_frame_index`, `_registry`, `_plan`, `_history`) and duplicated Python temporal/continuous/pause loops.
   - Delegated public properties (`core_session`, `config`, `registry`, `plan`, `closed`, `cancelled`, `frame_index`, `segment_index`, `last_timestamp`, `history`), lifecycle (`cancel`, `pause`, `reset`, `close`, `__enter__`, `__exit__`), event queries (`events`, `events_with_metadata`), and execution paths (`process_observation`, `process_continuous_observation`, `process_frame`, `process_sequence`) while preserving `default_side` parameter injection and `TangoPostureMetricPlugin` callbacks.
3. **Packaged Desktop & CI Readiness (`scripts/TangoPosture.spec`, `src/tango_posture/desktop.py`, `.github/workflows/desktop-release.yml`):**
   - Added `collect_all("movement_core")` in `scripts/TangoPosture.spec` so PyInstaller bundles `movement_core._native` across Windows, macOS, and Linux.
   - Strengthened `tango_posture.desktop.smoke_test()` to assert `movement_core.engine_backend == "rust"` and execute a live native `TangoAnalysisSession.process_continuous_observation(...)` step inside packaged desktop verification.
   - Added `dtolnay/rust-toolchain@stable` to both `checks` and `build` jobs in `.github/workflows/desktop-release.yml` while `movement-core` is pinned by Git SHA prior to Stage R8 wheel publication, and added `tango-posture models fetch --output models/pose_landmarker_lite.task` in `checks` so real-inference integration tests execute in CI instead of skipping.
4. **Integration & Contract Alignment (`tests/integration/test_movement_core_integration.py`, `tests/integration/test_stage9b_community_cutover.py`):**
   - Updated expected `movement-core` distribution metadata version from `0.1.0` to `0.2.0` and added explicit assertions proving native Rust backend execution (`engine_backend == "rust"`, `native_version == "0.2.0"`, `_native` loaded inside installed package).
   - Aligned synthetic `ObservationEnvelope.session_id` fixtures with §6.2 strict session isolation and added `test_stage_r7_composition_rust_backend_and_session_isolation()` verifying pure composition, atomic cross-session rejection, and read-only `MappingProxyType` callback views preserving opaque `params` identity.

---

## 2. Observed Verification Evidence

| Check | Command | Exit Code | Observed Result |
|---|---|---|---|
| Python lint | `.venv\Scripts\ruff.exe check src tests scripts/verify_candidate_wheel.py` | `0` | `PASSED` (`All checks passed!`) |
| Python typecheck | `.venv\Scripts\mypy.exe src scripts/verify_candidate_wheel.py` | `0` | `PASSED` (`no issues found in 122 source files`) |
| Unit suite | `.venv\Scripts\pytest.exe -q tests/unit` | `0` | `PASSED` (`448 passed`) |
| Integration suite | `.venv\Scripts\pytest.exe -q tests/integration` | `0` | `PASSED` (`68 passed`, including real `pose_landmarker_lite.task` inference & Stage R7 composition/isolation tests) |
| Headless Qt suite (main) | `.venv\Scripts\pytest.exe -q tests/qt --ignore=tests/qt/test_theme.py` | `0` | `PASSED` (`201 passed`) |
| Headless Qt theme suite | `.venv\Scripts\pytest.exe -q tests/qt/test_theme.py` | `0` | `PASSED` (`6 passed`) |
| Candidate wheel install + provenance | `python scripts/verify_candidate_wheel.py install` + `verify-bundle` | `0` | `PASSED` (wheel `1497FA544F060774C1A67ADB950DBE5207658DAA71EF16630B7F5376B64A497F`; member, `.venv`, and bundle `_native.pyd` all match `4A1D9FC182A5FE94169FBD357F25A490E49529DDBB785649D1D7E3307F73DAD3`) |
| Standalone desktop smoke test | `TangoPosture.exe --smoke-test` (`PYTHONPATH=""`, stripped `PATH` without `.cargo\bin`/`.venv`) | `0` | `PASSED` (`Checking native MovementCore backend (rust 0.2.0)`, `Running blank-frame inference`, `Desktop smoke test passed`) |

- **Combined pytest count:** **`723 passed; 0 failed; 0 skipped`** (`448` unit + `68` integration + `201` Qt + `6` Qt theme).
- **Note on single-process Windows Qt run:** On Windows 11 (`10.0.26300.0`, PySide6 `6.10.1`), `tests/qt/test_theme.py::test_tabs_render_with_dark_surfaces_and_wcag_contrast` calls `QApplication.setStyle("windows11")` six times over all live/closed top-level widgets still retained in the process, causing an unrelated ~41s repolish stall when run in the same Python process immediately after 54+ shell/wizard windows. Running `tests/qt/test_theme.py` cleanly in its own process passes all 6 tests in `1.78s` (`exit 0`).

---

## 3. Stage R7 Handover Record

~~~yaml
stage: R7
owner: Antigravity
qa: Codex
input_commits:
  - "TangoMovementLabs/MovementCore@d49b44ac460b0f0d328659d8444532ba9e101519 (develop after PR #17)"
  - "TangoMovementLabs/TangoPostureOpenCommunity@93e1223ec4ea657c15b5d90e004ac655a0cef12b (develop)"
output_commits:
  - "Branch feat/mc-rust-r7-community-cutover (exact commit SHA recorded in PR & QA handover)"
pull_requests: []
tests_run:
  - ".venv/Scripts/ruff.exe check src tests scripts/verify_candidate_wheel.py (exit 0)"
  - ".venv/Scripts/mypy.exe src scripts/verify_candidate_wheel.py (exit 0, 122 source files)"
  - ".venv/Scripts/pytest.exe -q tests/unit (exit 0, 448 passed)"
  - ".venv/Scripts/pytest.exe -q tests/integration (exit 0, 68 passed)"
  - ".venv/Scripts/pytest.exe -q tests/qt --ignore=tests/qt/test_theme.py (exit 0, 201 passed)"
  - ".venv/Scripts/pytest.exe -q tests/qt/test_theme.py (exit 0, 6 passed)"
  - "scripts/verify_candidate_wheel.py install + pyinstaller --noconfirm scripts/TangoPosture.spec + scripts/verify_candidate_wheel.py verify-bundle (exit 0, bit-for-bit _native.pyd SHA-256 4A1D9FC182A5FE94169FBD357F25A490E49529DDBB785649D1D7E3307F73DAD3)"
  - "dist/TangoPosture/TangoPosture.exe --smoke-test with cleared PYTHONPATH and stripped PATH (exit 0)"
tests_passed:
  - "All 723 unit, integration, and headless Qt tests plus standalone offline packaged Windows PyInstaller smoke test"
tests_failed_or_skipped:
  - "0 failed, 0 skipped across split unit/integration/qt/theme runs"
  - "Windows Inno Setup installer, macOS .dmg, and Linux .tar.gz installers: NOT RUN locally (covered by GitHub Actions release/dispatch workflow)"
parity_differences:
  - "movement-core version updated from 0.1.0 to 0.2.0 (engine_backend='rust'); TangoAnalysisSession uses composition instead of subclassing AnalysisSession and routes observation_id/session_id strictly per section 6.2."
artifacts_and_hashes:
  - "movement_core-0.2.0-cp311-abi3-win_amd64.whl (SHA-256 1497FA544F060774C1A67ADB950DBE5207658DAA71EF16630B7F5376B64A497F)"
  - "wheel movement_core/_native.pyd (SHA-256 4A1D9FC182A5FE94169FBD357F25A490E49529DDBB785649D1D7E3307F73DAD3)"
  - ".venv movement_core/_native.pyd (SHA-256 4A1D9FC182A5FE94169FBD357F25A490E49529DDBB785649D1D7E3307F73DAD3)"
  - "dist/TangoPosture/_internal/movement_core/_native.pyd (SHA-256 4A1D9FC182A5FE94169FBD357F25A490E49529DDBB785649D1D7E3307F73DAD3)"
known_limitations:
  - "On Windows 11 + PySide6 6.10.1, test_theme.py running after ~200 accumulated top-level widgets triggers slow QApplication.setStyle('windows11') repolish; macOS/Linux bundles await CI matrix runners; Stage R8 release/legacy retirement awaits Founder sign-off."
rollback: "Close/revert the Stage R7 PR before merge; prior TangoPosture v0.6.0 (main / 93e1223) and MovementCore ed8e5d7 remain untouched and immediately recoverable via prior installed release."
acceptance_status: "pending"
founder_decision: "pending"
~~~
