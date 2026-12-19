# Integrated Enterprise Vertical Slice — Baseline & Evidence Report

**Canonical repository:** `Kshitij-Tripathi87/Project-Vision-Harness`
**Starting SHA:** `4195821a445050844c1199cd8724e3f6bda81e79a0386cb47fd4a7ec7ac28791`
**Feature branch:** `feat/integrated-enterprise-vertical-slice`
**Date:** 2026-12-19

## Environment & infrastructure inventory (honest baseline)

| Item | Observed state |
|---|---|
| OS / Python | Windows, Python 3.12.10 (`.venv`) |
| Local GPU | `NVIDIA GeForce RTX 4050 Laptop GPU`, 6,141 MiB VRAM (5,662 MiB free) — dev/UI only |
| Installed Python deps | `pydantic`, `sqlalchemy`, `fastapi`, `uvicorn`, `httpx`, `PySide6`, `numpy`, `scipy`, `pillow`, `pyyaml`, `pytest` |
| Missing locally | `docker`, `psql`, `redis-server`, `alembic`, `psycopg`, `redis`, `boto3`, `sounddevice`, `faster_whisper`, `pynput`, `cvat_sdk` |
| Remote GPU / LLM / VLM / detector endpoints | Not configured in this environment |
| Live disposable CVAT Cloud job & PAT | Not configured in this environment |

## What was implemented on this branch

1. **Typed contracts, state machine & closed 19-tool registry** (`src/cvat_harness/server/contracts.py`):
   - Explicit transition validation across `IDLE` → `CONTEXT_VALIDATION` → `CAPTURE_SELECTION` → `TRANSCRIPT_REVIEW` → `PLAN_GENERATION` → `PLAN_VALIDATION` → `USER_CONFIRMATION` → `QUEUED` → `RUNNING` → `CHUNK_REVIEW` → `WRITE_INTENT` → `CVAT_WRITE` → `SERVER_READBACK` → `VERIFIED`/`CONFLICT`/`RECONCILIATION_REQUIRED`/`COMPLETED`/`PARTIAL`/`CANCELLED`/`FAILED`.
   - Closed 19-tool registry with permission categories and approval flags.
2. **Tenancy, auth, secrets, object store, queue & tenant-aware schema** (`src/cvat_harness/server/`):
   - `auth.py` — SHA-256 bearer-token authentication with `secrets.compare_digest` (rejects duplicate/weak tokens).
   - `tenancy.py` — Fail-closed org/project/role enforcement (`viewer`/`annotator`/`reviewer`/`admin`).
   - `secrets.py` — `EnvSecretProvider` abstraction (no plaintext PATs in clients or logs).
   - `object_store.py` — Path-traversal-safe `LocalObjectStore` + lazy `S3ObjectStore` (MinIO/S3).
   - `queue.py` — Lease/fencing/idempotency `InMemoryWorkQueue` + lazy `RedisWorkQueue`.
   - `db.py` — Full tenant-aware SQLAlchemy 2.0 ORM (`pvh_organization`, `pvh_user`, `pvh_membership`, `pvh_project`, `pvh_cvat_connection`, `pvh_project_policy`, `pvh_model_artifact`, `pvh_model_deployment`, `pvh_run`, `pvh_run_chunk`, `pvh_proposal`, `pvh_approval`, `pvh_mutation`, `pvh_event`, `pvh_exemplar`, `pvh_guideline`, `pvh_audit`) + PostgreSQL RLS policy generator.
3. **Model registry, remote model gateway & authoritative writeback/readback/safe undo**:
   - `model_registry.py` — Requires 64-hex SHA-256 digest, HTTPS (or loopback for local tests), enforces org allowlists, prefers `approved` over `provisional`.
   - `model_gateway.py` — OpenAI-compatible HTTP client with auth headers, payload limits, concurrency semaphores, strict JSON parsing, bounded inference-only retries, honest provenance tracking, and no fabricated boxes on malformed output.
   - `writeback.py` — Single authoritative CVAT mutation service: payload-digest + live-revision + single-use-nonce approval checks; durable `WRITE_INTENT` before network mutation; independent server readback (`verified` only on exact match); timeout/lost response enters `reconciliation_required` (never blind retry); safe undo deletes only shapes whose current content digest matches the agent-written digest and preserves human-modified shapes.
   - `cvat_adapter.py` — Added `iter_frames`, `read_annotations`, `create_draft_shapes`, `delete_annotations_by_ids`, fault-injection flags on `MockCVAT`, and hardened `CvatSdkAdapter.restore_state` to preserve human-modified shapes.
4. **Hosted SaaS API, orchestrator, SSE events & streaming workers**:
   - `events.py`, `orchestrator.py`, `run_service.py`, `app.py` (authenticated, tenant-scoped FastAPI app; SSE event streaming).
   - `workers/frame_worker.py` — Bounded chunk streaming (`iter_frames`), checkpoint persistence, cross-boundary track ID continuity, unresolved-frame accounting, memory release per chunk, duplicate-delivery idempotency.
   - `workers/inference_worker.py` & `workers/reconciliation_worker.py`.
   - **Security fix caught by tests:** `GET /v1/guidelines?project_id=...` now resolves the `Project` record from the DB and checks `enforce_project_scope(principal, project.organization_id, project.id)` so cross-org admins receive `403`.
   - **Revision-scope fix caught by tests:** `orchestrator.get_run` now returns each chunk's exact `base_revision` matching `WritebackService.stage_and_write_chunk`.
5. **Thin native Windows desktop client & HUD updates**:
   - `src/cvat_harness/desktop/{settings,auth,context,selection,events,api_client}.py` — HTTPS API client, calibrated canvas screen-to-image mapping with letterboxing, context invalidation, credential redaction, SSE parser.
   - `src/cvat_harness/agent/ui.py` — Added `supervised_only` (hides/disables autonomous mode), transcript review/confirm box, and `Undo verified run` control while keeping all existing APIs compatible.
   - `src/cvat_harness/agent/app.py` — Added `--server-url` thin-client mode connecting to the hosted SaaS API.
6. **Migrations, deployment configs & scripts**:
   - `alembic.ini`, `migrations/env.py`, `migrations/versions/0001_initial_tenant_schema.py` (PostgreSQL RLS).
   - `deploy/compose.cloud-test.yaml`, `deploy/Dockerfile.api`, `deploy/Dockerfile.worker`, `deploy/secrets.example.env`, `deploy/model-serving/vllm-serving.example.yaml`, `deploy/healthcheck/check.py`.
   - `scripts/{bootstrap_cloud_test,seed_test_tenant,verify_model_endpoints}.py`.

## Verified local test results

| Suite | Result |
|---|---|
| Full pytest suite (`tests/` including contracts, security, integration, desktop, load, day1, day2, core/agent) | **84 passed, 1 skipped, 0 failed** (77.04s) |
| Extension contract tests (`node --test inspection/cube/extension/contract.test.js`) | **6 passed, 0 failed** |
| `tests/cvat_live/test_cvat_canary.py` | **Skipped** (`CVAT_CANARY_ENABLED!=1`) |

## Release gates status (honest accounting)

| Gate | Status | Notes |
|---|---|---|
| Gate A — Application works | **Partially verified (local/simulated)** | Thin desktop client, calibrated mapping, context invalidation, transcript review, `supervised_only` HUD, and offscreen Qt tests pass. Clean Windows install, physical microphone PTT, and multi-monitor/DPI workstation acceptance remain **pending**. |
| Gate B — AI workflow works | **Contract verified (mocked remote LLM)** | Model registry, gateway auth/JSON validation/provenance, and streaming chunked tracker pass locally. Real cloud-hosted LLM, VLM, and detector endpoints have **not** been executed here. |
| Gate C — Safety & CVAT work | **Verified on simulator; live canary blocked** | Approval digest/revision/nonce enforcement, reject=0 writes, write intent before mutation, readback verification, timeout → `reconciliation_required`, and safe undo preserving human edits all pass on `MockCVAT`. Live disposable CVAT Cloud canary is **blocked** pending `CVAT_TOKEN` and task/job IDs. |
| Gate D — Hosted service works | **Schema/API/queue verified locally; cloud stack pending** | Tenant isolation, cross-org `403`, RLS migration SQL, idempotency, crash/resume, and 5/10-client simulated API/queue smoke pass in-process with SQLite + `InMemoryWorkQueue`. Live PostgreSQL + Redis + MinIO + secured vLLM staging deployment and 30–40-user capacity tests remain **pending**. |
