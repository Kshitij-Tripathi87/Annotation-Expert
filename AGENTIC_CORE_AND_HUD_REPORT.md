# Agentic Core & HUD Integration Report

**Repository:** `Kshitij-Tripathi87/Project-Vision-Harness`
**Branch:** `feat/agentic-core-and-hud` (branched from `9fc7cc5`)
**Date:** 2026-12-19
**AWS deployment status:** **Intentionally deferred** until agentic core, backend P0/P1 items, and HUD integration are qualified locally.

## 1. What was built

### Phase 1 — Agentic core (`src/cvat_harness/server/`)
- **Typed tool dispatcher** (`tool_dispatcher.py`): Closed registry enforcement, `agent_callable` wall (LLMs cannot approve, write, or undo), specialist-role allowlist check, org/project/RBAC enforcement, strict Pydantic input & output validation, per-call timeout (`ThreadPoolExecutor`), idempotent retry semantics, structured `ToolObservation` with `evidence_refs`, `output_digest`, `provenance`, and audit sink.
- **Three logical specialist roles + human-only mutation tools** (`specialists.py`):
  - `context_perception`: `get_active_context`, `list_authorized_jobs`, `get_frame`, `describe_frame`
  - `annotation`: `run_detector`, `run_segmenter`, `track_sequence`, `retrieve_exemplars`
  - `review_verification`: `verify_proposal`, `preview_chunk`
  - `human_only` (`agent_callable=False`): `approve_chunk`, `write_approved_chunk`, `undo_verified_run`
- **Bounded multi-step agent loop** (`agent_loop.py`):
  - Provider-neutral `PlannerBackend` protocol (`RuleBasedPlannerBackend` fallback + `GatewayPlannerBackend` driving remote LLM).
  - Feeds typed `ToolObservation` results back to the planner after every step.
  - Emits `clarification_required` when context is missing or command is ambiguous instead of guessing.
  - Enforces step budget (`budget_exhausted`).
  - Always ends with `requires_human_approval=True` — never auto-approves or writes to CVAT.

### Phase 2 — P0 & P1 backend fixes
| Priority | Issue | Resolution |
|---|---|---|
| P0 | Missing ASGI entry point | Added `src/cvat_harness/server/asgi.py` (referenced by `deploy/Dockerfile.api`). |
| P0 | Worker container did not launch a loop | Added `src/cvat_harness/workers/run_worker.py` and updated `deploy/Dockerfile.worker`. |
| P0 | Hosted HUD only checked connection status | Added `src/cvat_harness/desktop/controller.py` (`HostedHudController`) and wired `agent/app.py --server-url`. |
| P0 | SSE returned snapshot only | Upgraded `GET /v1/runs/{run_id}/events` with continuous `follow=true` polling until terminal state (with `max_polls` guard). |
| P0 | Redis lease recovery & enqueue hardening | Hardened `RedisWorkQueue` with pipeline enqueue, processing ZSET lease deadlines, and `reclaim_expired()`. |
| P0 | PostgreSQL tenant context for RLS | Added `SaaSDatabase.tenant_session(organization_id)` issuing `SELECT set_config('app.organization_id', :org_id, true)` on PostgreSQL. |
| P0 | `/v1/jobs` returned only projects | Added `CvatJobRecord` (`pvh_cvat_job`, included in RLS table list) and returned actual enabled authorized CVAT jobs. |
| P1 | Model gateway only called planner | Added typed `describe_frame`, `detect`, `verify`, and `embed` specialist methods with strict output validation. |
| P1 | Org/connection-scoped CVAT factory | Added `src/cvat_harness/server/connection_factory.py` enforcing active org connection and `allowed_project_ids`. |
| P1 | Server-validated human approval | Enforced by `WritebackService` (digest + revision + single-use nonce) and blocked from `AgentLoop` (`agent_callable=False`). |

### Phase 3 — Native Windows HUD integration
- **`HostedHudController`** (`src/cvat_harness/desktop/controller.py`): Wires `connect()`, `switch_context()`, `calibrate()`, `set_selection_from_screen()`, `submit_command()`, `confirm_transcript()`, `sync_run()`, `approve_current_chunk()`, `reject_current_chunk()`, `stop_run()`, `undo_run()`, and `_on_mic()` to `HostedApiClient` and click-through `Overlay`.
- **Visual alignment** (`src/cvat_harness/agent/ui.py`): Top-right HUD updated to a compact dark-teal translucent capsule with cyan border matching the visual reference. `supervised_only=True` hides/disables autonomous mode.

## 2. Implemented vs tested vs still pending

| Capability | Implemented | Tested locally | Live / hardware pending |
|---|---|---|---|
| Multi-step tool loop & observation feedback | Yes | Yes (rule + mocked gateway LLM) | Real remote LLM endpoint (Bedrock / vLLM) |
| Specialist role boundaries & human-only wall | Yes | Yes | — |
| Clarification on missing context / ambiguous goal | Yes | Yes | — |
| Timeout, malformed output, step budget | Yes | Yes | — |
| Real ASGI entry point & worker loop | Yes | Yes | Containerized deployment |
| Redis ZSET lease recovery | Yes | Yes (in-memory fake Redis) | Live Redis instance |
| PostgreSQL RLS `set_config` session helper | Yes | SQLite path + DDL test | Live PostgreSQL RLS test |
| `/v1/jobs` returning actual authorized CVAT jobs | Yes | Yes | Real Cloud job sync |
| Continuous SSE (`follow=true`) | Yes | Yes | Long-lived network reconnect test |
| Model gateway multi-role methods | Yes | Yes (mocked HTTP) | Real GPU model servers |
| Org-scoped CVAT connection factory | Yes | Yes (mock adapter) | Live scoped `CVAT_TOKEN` |
| Native HUD controller E2E workflow | Yes | Yes (offscreen Qt + TestClient + MockCVAT) | Physical Windows DPI / click-through / multi-monitor |
| English push-to-talk with transcript review | Yes (UI + API contract) | Yes (simulated transcript) | Physical Windows microphone capture |
| Safe writeback, readback & human-edit-preserving undo | Yes | Yes (MockCVAT) | Disposable live CVAT Cloud canary |
| AWS Bedrock / AgentCore deployment | Deferred | N/A | Next phase (preserve ₹1,000 experiment ceiling) |

## 3. Agentic readiness checklist (before AWS)
- [x] Schema-valid plans and multi-step tool calls (tested with rule & mocked remote planner).
- [x] Tool results returned as typed observations to planner.
- [x] Identifies missing context / ambiguity and asks for clarification.
- [x] Specialist roles scoped to strictly allowed tools.
- [x] Project/org/RBAC enforced on every tool call.
- [x] Timeouts, malformed outputs, and step budgets handled cleanly.
- [x] Run state survives worker restarts without duplicate chunks/proposals.
- [x] Project-scoped memory; human approval required before writes.
- [x] HUD reflects live backend state, proposals, reject=0 writes, readback, and safe undo.
- [ ] Real hosted LLM/VLM/detector execution (next phase with AWS/Bedrock or private GPU pool).
- [ ] Physical Windows microphone + clean desktop acceptance under IT policy.
- [ ] Live disposable CVAT Cloud canary write/readback/undo receipt.
