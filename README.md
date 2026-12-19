# CVAT Harness (prototype)

Backend-agnostic orchestration, memory, verification and evaluation around the models you already
have in CVAT Enterprise. Design: see "CVAT Annotation Harness: Design Document".

```
propose -> clean (box from mask) -> retrieve -> verify (VLM) -> track vote -> route -> write back -> learn
```

## Quick start
```bash
pip install -e ".[dev]"
pytest                                   # synthetic tests, no GPU, no CVAT needed
harness demo                             # synthetic end-to-end run: baseline vs harness, gate, learning
harness serve --config configs/example_org.yaml --port 8080     # REST service (docs at /docs)
```

## What varies per organization (all in one YAML file)
| Varies | Where | Options |
|---|---|---|
| Database | `database_url` | Any SQLAlchemy URL: SQLite, PostgreSQL, MySQL... (embeddings stored as JSON; swap `VectorIndex` for pgvector/FAISS) |
| Classes, prompts, thresholds | `classes:` | Free-form; nothing hardcoded |
| Proposers | `proposers:` | `vlm_boxes` (local VLM returns normalized boxes), `sam3`, `callable` (any in-process model, e.g. Hugging Face), your own via `@register` |
| Verifier VLM | `verifier:` | `openai_compat` (vLLM, Ollama, llama.cpp, LM Studio, or a cloud endpoint that speaks that protocol), `callable` |
| Embedder | `embedder:` | `callable` for a real image-embedding model |
| CVAT | `cvat:` | `mock` or `sdk` |

Local and cloud models differ only in `base_url` / `api_key_env`. Mixed setups work because each role
(proposer, verifier, embedder) is configured separately.

For a live SDK adapter, install the optional dependency with `pip install -e ".[cvat]"` and configure
the target explicitly:

```yaml
cvat:
  backend: sdk
  params:
    host: "https://cvat.example.com"
    token: "${CVAT_TOKEN}"
    ground_truth_task_id: 123       # optional separate gold task
    # ground_truth_job_id: 456      # use this when the gold data is a job
```

The adapter writes rectangle draft shapes and maps `needs_review`, `confidence`, `source`, `run_id`,
and `track_id` onto matching label attributes. It preserves human annotations during writes and undo.
The exact SDK version and server permissions still need one live smoke test.

## REST API
`GET /health` · `POST /v1/runs` · `GET /v1/runs/{id}` · `POST /v1/eval` · `POST /v1/corrections/ingest` ·
`GET /v1/guidelines?status=draft` · `POST /v1/guidelines/{id}/approve` · `POST /v1/guidelines/{id}/retire`

## Status: what is tested and what is not
| Piece | Status |
|---|---|
| Geometry, routing, track voting, memory, evaluation, gate, storage, REST API | Tested here (synthetic data, stub models) |
| `openai_compat` verifier | Tested against a local mock server; not against a real model |
| `sam3` proposer | **Untested** (needs GPU, checkpoints, access); API usage per Meta's README, verify on install |
| `CvatSdkAdapter` | Implemented with SDK/dict compatibility helpers for frame reads, rectangle/polygon reads, draft writes, snapshots, evaluation data, and restore; validate against the target CVAT SDK/server before production use |
| Stub models and synthetic numbers | Prove the mechanics only. They say nothing about real-world accuracy |

## First steps on your CVAT Enterprise instance
1. Add attributes `needs_review`, `confidence`, `source` to your labels and confirm their types match the values your CVAT version accepts.
2. Point `proposers` at `sam3` (or your model) and `verifier` at your local VLM endpoint.
3. Build a Ground Truth job, run `POST /v1/eval`, and record your real baseline before changing anything.
4. Tune per-class thresholds on that gold set. Keep mined guideline rules in draft until a person approves them.

## Layout
`geometry.py` deterministic masks/boxes · `pipeline.py` state machine, tracks, learning · `router.py` ·
`memory.py` retrieval, corrections, rule mining · `storage.py` portable DB · `evaluation.py` scoring and gate ·
`backends/` model adapters · `cvat_adapter.py` · `api.py` · `demo.py`

---

# Local annotation agent (Windows overlay)

Summon with a **double right-click** or **Ctrl+Alt+J**. Type, or speak (push-to-talk Ctrl+Alt+K). Pick how it works:

| Mode | Behaviour |
|---|---|
| **I'll watch** (supervised) | Asks before every step that writes; long videos preview each chunk for Approve / Reject / Stop. Rejected or interrupted unapproved chunks write nothing. Stop button always visible. |
| **Go autonomous** | You approve the plan once; it runs without asking again, but only inside limits (default 300 frames per run, draft-level actions only). |

In both modes: edits go through the CVAT SDK as drafts flagged `needs_review` when unsure, a snapshot is taken before each run, `undo` restores it, every command and decision is appended to `agent_audit.jsonl`, and **Stop** halts between frames.

```
pip install -e ".[agent]"
harness-agent --demo                       # 1000-frame synthetic tracking task, no CVAT needed
harness-agent --demo --demo-frames 40      # shorter rehearsal
harness-agent --config configs/your_org.yaml --agent-config configs/agent.yaml
```

What it understands: *annotate/label/detect/track [classes] in frames A to B [of task N]*, *all frames*, *this frame*,
*next N frames*, *what needs review*, *undo*, *status*, *what classes*. With a local LLM configured it also handles
free-form phrasing, but every plan is validated against the tool list first: the model cannot invent tools.

## Components
`agent/session.py` perceive-plan-gate-act loop · `permissions.py` modes and limits · `planner.py` local LLM plus rule fallback ·
`perception.py` local VLM reads the screen (task, frame, label) · `tools.py` the only things it can do ·
`ui.py` HUD and click-through overlay (PySide6) · `triggers.py` double right-click and hotkeys (pynput) · `voice.py` faster-whisper

## Tested vs not tested
| Piece | Status |
|---|---|
| Permissions, planner (rules and LLM against a mock server), session, tools, undo, kill switch, audit log, scope enforcement, per-chunk approval/resume | Tested |
| HUD flow (including worker-thread chunk approval) and overlay drawing | Tested and rendered **offscreen** on Linux and Windows, over a simulated screen |
| Windows behaviour: click-through, always-on-top, multi-monitor, DPI scaling | Multi-monitor coordinate handling and offscreen rendering tested; physical Windows DPI/listener behavior still needs a workstation check |
| Double right-click and global hotkeys (pynput) | Detector logic tested; real listeners **untested**. The browser context menu still opens on double right-click; the hotkey avoids it |
| Voice (faster-whisper, sounddevice) | **Untested** (no audio device or GPU in the build sandbox) |
| Screen reading by a real local VLM | **Untested**; parsing and overrides tested with a fake |
| Real CVAT writes and undo | SDK adapter implementation is present; live validation against a target CVAT version is still required |
| Box overlay alignment on real CVAT | The HUD now includes a drag-to-select canvas calibration picker. Alignment still assumes CVAT stays at the calibrated zoom/pan; recalibrate after changing the canvas view |

## Known limits
- Class names and prompts come from the organization config; the agent cannot annotate what is not in it.
- Autonomous mode is bounded by limits, not by judgment. Keep the gold-set evaluation in the loop.
- Model names in `agent.yaml` remain deployment-specific placeholders.

---

# Read-only Inspection Workflow (Day 1 & Day 2)

Administrator-controlled, read-only CVAT Cloud inspection workflow under `inspection/cube/`:

- **Day 1 — Registry, auth, bounded commands, dynamic extension:**
  - `inspection/cube/config/approved_jobs.yaml` — `approved-jobs.v1` job registry (add/remove jobs via config reload, no code changes or extension reinstall).
  - `inspection/cube/registry.py` — strict schema/origin/source/frame-range/operator validation, per-operator hashed bearer-token auth (no shared token, no plaintext secrets in YAML), `config_digest`.
  - `inspection/cube/commands.py` — bounded `track_selected_part` intent normalization.
  - `inspection/cube/worker.py` — authenticated FastAPI worker (`GET /v1/jobs`, `GET /v1/jobs/{job_id}`, `POST /v1/contexts`, `POST /v1/speech`, `POST /v1/jobs/{job_id}/frames/{frame}`, `GET /v1/runs/{run_id}`), immutable context binding, stale-context `409`, idempotent replay, read-only guarantees.
  - `inspection/cube/extension/` — dynamic MV3 extension matching `https://app.cvat.ai/tasks/*/jobs/*`, cookie-less worker bridge (`credentials: "omit"`), job-switch request cancellation, CVAT `/api/users/self` identity check, reviewable push-to-talk transcripts.
- **Day 2 — Server-owned long-video execution:**
  - `inspection/cube/tracker.py` — pure-NumPy/SciPy FFT normalized cross-correlation tracker with explicit missing/obscured (`review_required`) flagging, re-acquisition, and continuous tracking metrics (`mean_box_iou`, `median_box_iou`, `iou_at_50`, `iou_at_75`, `precision`, `recall`, `longest_lost_streak`, `recovery_events`).
  - `inspection/cube/server_runner.py` — durable SQLite (WAL) background executor (`POST /v1/jobs/{job_id}/server-runs`, `GET /v1/server-runs/{run_id}`, `POST /v1/server-runs/{run_id}/cancel`, `POST /v1/server-runs/{run_id}/resume`) with O(1) streaming frame memory, restart/crash recovery, and graceful cancellation between frames.

Run the Day 1 & Day 2 suites:
```bash
pytest tests/test_day1_inspection.py tests/test_day2_server_runner.py -v
node --test inspection/cube/extension/contract.test.js
```

See [DAY1_DAY2_REPORT.md](DAY1_DAY2_REPORT.md) for verified results and remaining live Cloud / hardware / IT-policy gates.
