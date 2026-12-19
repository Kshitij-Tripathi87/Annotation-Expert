# Project Vision Harness — Day 1 & Day 2 Verification Report

Repository: `https://github.com/Kshitij-Tripathi87/Project-Vision-Harness.git`
Branch: `main`

## Scope completed

### Day 1 — Read-only, administrator-controlled annotator workflow
- **Job registry & authorization** (`inspection/cube/config/approved_jobs.yaml`, `inspection/cube/registry.py`):
  - `approved-jobs.v1` schema validation (`https://app.cvat.ai` origin allowlist, unique job/operator/CVAT job IDs, valid frame bounds inside source profiles, supported operation `track_selected_part`, boolean `enabled`, canonical `config_digest`).
  - Per-operator hashed bearer-token authentication from env vars (`secrets.compare_digest`), rejects duplicate tokens, short/non-ASCII tokens, and `CHANGE_ME` / `<...>` placeholders.
  - PBKDF2-SHA256 helper utilities (`hash_token`, `verify_token`).
  - Disabled and unassigned jobs are never returned or processed.
- **Bounded command contract** (`inspection/cube/commands.py`):
  - Accepts only `track_selected_part` phrases (`"Track this part through the remaining frames."`, `"Follow this object to the end."`, `"Track the selected part."`).
  - Rejects unrestricted/write commands.
- **Authenticated read-only worker API** (`inspection/cube/worker.py`):
  - `GET /health`, `GET /v1/jobs`, `GET /v1/jobs/{job_id}`, `POST /v1/contexts`, `POST /v1/jobs/{job_id}/frames/{frame}`, `GET /v1/runs/{run_id}`, `POST /v1/speech`.
  - Immutable run binding (`operator -> cvat_user_id -> task -> job -> source -> start_frame -> selection -> command -> run_id -> context_id -> config_digest -> source_digest`).
  - Switching jobs invalidates old contexts (`409`); duplicate requests are idempotent; cross-operator access returns `403`.
  - Speech endpoint validates 16 kHz mono 16-bit PCM WAV bounds and returns a reviewable transcript without persisting audio.
- **Dynamic MV3 browser extension** (`inspection/cube/extension/`):
  - Matches `https://app.cvat.ai/tasks/*/jobs/*` dynamically.
  - Cookie-less worker bridge (`credentials: "omit"`), `AbortController` request cancellation on route/job switch.
  - Checks `/api/users/self` against registry `cvat_user_id` (disables selector and blocks execution on mismatch; clears stale identity text on reconnect; reports restricted principal fallback when identity endpoint is unavailable).
  - Push-to-talk captures a local `MediaRecorder` reference to avoid async `invalidate()` races; stops mic tracks immediately; requires human review/confirmation before execution.

### Day 2 — Server-owned long-video execution
- **Pure-NumPy/SciPy tracker & continuous metrics** (`inspection/cube/tracker.py`):
  - Zero-mean normalized cross-correlation (integral images + `scipy.signal.fftconvolve`) — no mandatory OpenCV dependency.
  - Explicit missing/obscured object handling (`box=None`, `state="review_required"`, `occluded=True`) with wider/full-frame re-acquisition on reappearance (`state="recovered"`).
  - Continuous tracking metrics: `mean_box_iou`, `median_box_iou`, `iou_at_50`, `iou_at_75`, `true_positives`, `false_positives`, `false_negatives`, `true_negatives`, `precision`, `recall`, `detection_rate`, `occlusion_frames_flagged`, `longest_lost_streak`, `recovery_events`.
- **Durable SQLite (WAL) background executor** (`inspection/cube/server_runner.py`):
  - Server owns the full frame loop so closing the browser does not stop execution.
  - Streams one frame at a time (`O(1)` frame memory).
  - Persists template patch, track state, per-frame proposals, and audit events (`server_events`) in SQLite.
  - Crash/restart recovery resumes cleanly from `last_frame + 1` and matches a clean uninterrupted run identically.
  - Graceful cancellation halts between frames and supports resuming later.
  - API endpoints on `inspection/cube/worker.py`: `POST /v1/jobs/{job_id}/server-runs` (`202`), `GET /v1/server-runs/{run_id}` (paginated), `POST /v1/server-runs/{run_id}/cancel`, `POST /v1/server-runs/{run_id}/resume` (`202`).

## Verified local test results (2026-12-19)

| Suite | Result |
|---|---|
| `tests/test_day1_inspection.py` | **6 passed** (registry validation, hashed auth, duplicate token rejection, bounded commands, primary/secondary isolation, stale context `409`, idempotency, cross-operator `403`, out-of-range rejection, speech contract with no audio saved, non-gold valid box acceptance) |
| `tests/test_day2_server_runner.py` | **3 passed** (2,050-frame server-owned run with 41-frame occlusion `500..540` → `mean_box_iou > 0.99`, `precision=1.0`, `recall=1.0`, `true_negatives=41`, recovery at frame 541; crash/restart resume equals clean run; graceful cancellation halts between frames and resumes to completion) |
| `inspection/cube/extension/contract.test.js` | **6 passed** (dynamic routes, bounded commands, manifest matches, cookie-less bridge, current-job endpoint, abort on switch) |
| Core harness & agent suite (`tests/` excluding Day 1/2) | **58 passed** (VLM boxes, chunked 1,000-frame runs, supervised overlay loop, agent permissions/planner/tools/UI, CVAT adapter) |

## Remaining external acceptance gates (cannot be satisfied locally)

1. Provision the disposable secondary CVAT Cloud task/job IDs and uncomment `cube-secondary` in `inspection/cube/config/approved_jobs.yaml`.
2. Replace `CHANGE_ME` with the real CVAT user ID and provision unique private operator tokens via environment variables (never commit tokens or cookies).
3. Run live read-only acceptance on both actual CVAT Cloud jobs and confirm before/after annotation state is unchanged.
4. Exercise physical English push-to-talk on the target Windows workstation (production decoder requires PocketSphinx on a Linux worker or a Windows C build toolchain).
5. Install and verify the packaged extension on a clean Windows desktop under actual IT policy (no developer console required).
6. For Day 2 real footage, validate against an independent human-annotated long-video reference dataset (2,000+ real industrial frames).
7. Day 3 remains: supervised review, approval, write, readback, and safe undo on a disposable CVAT task.
