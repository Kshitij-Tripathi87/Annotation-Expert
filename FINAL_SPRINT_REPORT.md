# Project Vision Harness — Final Sprint Verification Report

- **Canonical Repository:** `Kshitij-Tripathi87/Project-Vision-Harness` (`sha256` git object format)
- **Sprint Branch:** `feat/final-sprint-verified` (merged `origin/feat/cvat-harness-agent-worker-platform` @ `249bddb` + `feat/portable-worker-and-modes` @ `46390f5` into `2de7e2e`, plus final-sprint E2E tests and bug fixes)
- **Isolated Sprint Environment:** Clean Python 3.12.10 virtual environment `.venv-final` created from base interpreter with `-e ".[agent,dev,vision-geometry,voice]"` (`PySide6-6.12.1`, `faster-whisper-1.2.1`, `sounddevice-0.5.6`, `pynput-1.8.2`, `mss-10.2.0`, `opencv-python-headless-4.14.0.94`, `fastapi-0.168.3`, `sqlalchemy-2.1.10`, `sarvamai-0.1.50`, `cryptography-46.0.7`, `pytest-9.2.0`)
- **Date:** 2026-12-19

---

## 1. End-to-End Stack Checklist

### A. HUD, Frontend & Desktop Interaction
- [x] Compact dark-navy PySide6 HUD (`Hud`, top-right anchor, `Supervised` badge, no mode clutter, active-window positioning, Settings gear, Calibrate, Select object, Approve/Reject/Stop controls) — [`src/cvat_harness/agent/ui.py`](src/cvat_harness/agent/ui.py)
- [x] Click-through transparent overlay (`Overlay`) with canvas coordinate transform and uncertain-alignment safety gate (`Overlay.set_aligned(False)` hides painted boxes) — [`src/cvat_harness/agent/ui.py`](src/cvat_harness/agent/ui.py)
- [x] Explicit `--ui-preview` + `--screenshot` rendering verified on native Windows Qt platform (`63,025` bytes PNG with legible UI text and `SIMULATED PREVIEW` banner) — [`src/cvat_harness/agent/app.py`](src/cvat_harness/agent/app.py)
- [x] Persistent `%APPDATA%\ProjectVisionHarness\settings.toml` + Qt `SettingsDialog` (`UserSettings`, no secrets stored in TOML) — [`src/cvat_harness/desktop/user_settings.py`](src/cvat_harness/desktop/user_settings.py), [`src/cvat_harness/desktop/settings_dialog.py`](src/cvat_harness/desktop/settings_dialog.py)
- [x] Windows `RegisterHotKey` + signal-bridged hotkey helpers (`Ctrl+Alt+J` summon, `Ctrl+Alt+K` PTT) — [`src/cvat_harness/desktop/win_hotkeys.py`](src/cvat_harness/desktop/win_hotkeys.py), [`src/cvat_harness/agent/triggers.py`](src/cvat_harness/agent/triggers.py)
- [x] `HostedHudController` thin desktop controller binding HUD, Overlay, calibration, PTT, transcript review, SSE sync, approve/reject, stop, and undo to the hosted API — [`src/cvat_harness/desktop/controller.py`](src/cvat_harness/desktop/controller.py)
- [x] Dynamic approved-job matching & token-bound selection invalidation (`PickableJob`, `pick_job`, `SelectionBinder`, `StaleSelectionError`) — [`src/cvat_harness/desktop/job_picker.py`](src/cvat_harness/desktop/job_picker.py)
- [x] Extension contract fixture (`inspection/cube/extension/contract.test.js`) passing via Node (`6/6`)

### B. Voice & Push-to-Talk Pipeline
- [x] Held Push-to-Talk capture (`PushToTalkVoice` and backward-compatible `VoiceInput`) in [`src/cvat_harness/agent/voice.py`](src/cvat_harness/agent/voice.py)
- [x] Configurable CPU INT8 local ASR (`base.en`, `local_files_only=True`) and bounded in-memory WAV capture (`stop_recording_audio`) without writing raw audio to disk
- [x] Hosted multilingual speech gateway (`/v1/voice/status`, `/v1/voice/transcribe`, `/v1/voice/synthesize`) verified in unit/gateway tests (`sarvamai` installed in `.venv-final`)
- [x] Mandatory `TRANSCRIPT_REVIEW` confirmation gate (speech never auto-executes)
- [x] Windows input device enumeration confirmed in `.venv-final` (`sounddevice.query_devices()` found `37` total / `18` input devices; default `[1, 4]`)

### C. Agentic Core & Backend SaaS Runtime
- [x] Bounded multi-step tool-calling loop (`AgentLoop`, `RuleBasedPlannerBackend`, `GatewayPlannerBackend`) coordinating Context/Perception, Annotation, and Review/Verification specialists — [`src/cvat_harness/server/agent_loop.py`](src/cvat_harness/server/agent_loop.py)
- [x] Closed internal tool dispatcher (`ToolDispatcher`, `build_default_dispatcher`) hiding human-only approval/write/undo tools from LLM endpoints (`/v1/agent/tools`, `/v1/agent/run`) — [`src/cvat_harness/server/specialists.py`](src/cvat_harness/server/specialists.py)
- [x] FastAPI hosted control plane (`create_hosted_app`), bearer authentication (`TokenAuthenticator`), org/project tenant isolation, idempotent run creation, chunk streaming state machine, readback-verified draft writeback, and human-edit-preserving undo — [`src/cvat_harness/server/app.py`](src/cvat_harness/server/app.py), [`src/cvat_harness/server/orchestrator.py`](src/cvat_harness/server/orchestrator.py), [`src/cvat_harness/server/writeback.py`](src/cvat_harness/server/writeback.py)
- [x] Signed Ed25519 runtime bundle verification & tampered-artifact rejection (`verify_runtime_bundle`, cross-platform POSIX relative paths fixed in test helper) — [`src/cvat_harness/server/bundles.py`](src/cvat_harness/server/bundles.py)

### D. Portable SAM3 / Tracking Worker & Geometry
- [x] SAM3 / SAM 3.1 image + video session contract adapter (`Sam3Backend`) and closed `VisionBackendTools` facade — [`src/cvat_harness/backends/sam3_1.py`](src/cvat_harness/backends/sam3_1.py), [`src/cvat_harness/backends/vision_tools.py`](src/cvat_harness/backends/vision_tools.py)
- [x] Cross-platform portable Mode A worker (`run_portable_worker`: SHA-256 checkpoint & manifest verification, cross-platform journal lock, pause/stop/resume, divergent replay guard, read-only output) — [`src/cvat_harness/workers/portable_sam3_worker.py`](src/cvat_harness/workers/portable_sam3_worker.py)
- [x] Deterministic mask geometry (`mask_iou` strict 2D shape guard, CVAT RLE encode/decode, lossless row-major RLE `encode_mask_rle`/`decode_mask_rle`, hole-preserving `mask_to_polygon`, `mask_geometry`) — [`src/cvat_harness/geometry.py`](src/cvat_harness/geometry.py)

---

## 2. Issues Found & Fixed During Final Sprint Verification

1. **Merge conflict completion:** Resolved remaining 3 conflict blocks in `src/cvat_harness/agent/voice.py` cleanly, preserving both `PushToTalkVoice` and `VoiceInput` (including `model_size=None` capture-only mode and `play_wav`).
2. **`geometry.py` (`mask_iou`):** Restored explicit 2D + equal-shape validation raising `ValueError("mask IoU requires 2D masks with identical dimensions")`.
3. **`server/orchestrator.py`:** Added `"geometry_json": p.geometry_json` alongside `"box": p.geometry_json` in serialized `get_run` chunk proposals so both mask writeback tests and HUD overlay consumers receive the canonical geometry payload.
4. **`backends/vision_tools.py`:** Forwarded `positive_box` / `negative_box` only when non-`None` so legacy/minimal `Sam3Backend`-compatible implementations and tests without box-hint kwargs remain supported.
5. **`backends/sam3_1.py`:** Updated `_normalise_video_output` to return `list[VideoMaskPrediction]` (fixing `seed[0]` indexing in `add_video_prompt` while remaining iterable for `yield from` in `propagate_video`).
6. **Test suite compatibility fixes:** Fixed mismatched padded mask dimensions `(8, 12)` vs `(9, 15)` in `tests/backends/test_sam3_1_backend.py` and ensured POSIX `.as_posix()` relative manifest paths in `tests/security/test_signed_runtime_bundles.py` for Windows test runs.
7. **New Full-Stack E2E Test:** Added [`tests/integration/test_full_sprint_vertical_slice.py`](tests/integration/test_full_sprint_vertical_slice.py) testing HUD + Overlay + PTT + AgentLoop (`/v1/agent/run`) + streaming worker + approve/readback + reject + human-edit-preserving undo + cross-tenant `403` + job switch + Mode A portable worker.

---

## 3. Observed Test & Command Results (Clean `.venv-final`)

| Check | Result | Details |
| :--- | :--- | :--- |
| Full `pytest` suite (`-p no:cacheprovider -rs -q`) | **176 passed, 1 skipped, 0 failed** (`87.92s`) | Single skip is `tests/cvat_live/test_cvat_canary.py` (requires live `CVAT_CANARY_ENABLED=1`, `CVAT_HOST`, `CVAT_TOKEN`, and disposable job IDs) |
| Node extension contract suite (`node --test inspection/cube/extension/contract.test.js`) | **6/6 passed** (`168.56ms`) | Verified dynamic routes, bounded commands, cookie isolation, cancel abort |
| CLI qualification (`harness demo`) | **Exited 0 (`GATE: PASS`)** | Precision `0.75 -> 1.00`, box tightness `0.55 -> 0.87`, approved 3 mined rules |
| Qt HUD UI preview (`python -m cvat_harness.agent.app --ui-preview --screenshot ...`) | **Exited 0 (`63,025` bytes)** | Visually verified on native Windows Qt platform; clear `SIMULATED PREVIEW` banner |
| Windows audio probe (`sounddevice.query_devices()`) | **37 devices / 18 inputs** | PortAudio enumerated hardware inputs (`default=[1, 4]`) |

---

## 4. Remaining External / Hardware Acceptance Gates (Not Simulated)

These require live credentials, external cloud/on-prem infrastructure, or interactive operator hardware and are **explicitly not claimed as completed** by offline/mocked tests:

- [ ] **Live CVAT Cloud Canary:** Execute `tests/cvat_live/test_cvat_canary.py` against a disposable CVAT Cloud job with real PAT/session readback and undo.
- [ ] **Real Remote LLM / VLM / SAM3 GPU Endpoints:** Provision Bedrock / vLLM / CUDA SAM3.1 weights (`cvat_harness.backends.sam3_1`) on target GPU hosts and verify live model outputs.
- [ ] **Hosted Infrastructure Stack:** Provision production PostgreSQL (with RLS), Redis lease recovery, SQS/worker processes, and S3/MinIO object storage (`docker-compose.yml` / AWS).
- [ ] **Interactive Physical Microphone & Browser Placement Test:** Launch installed Windows desktop binary alongside a live browser CVAT tab to verify live speech dictation accuracy and window focus/DPI across monitors.
