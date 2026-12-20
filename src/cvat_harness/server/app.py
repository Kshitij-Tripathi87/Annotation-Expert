"""Hosted multi-tenant FastAPI application for Project Vision Harness.

All protected routes require bearer authentication and enforce strict organization/project scope.
"""

import os
import time
import uuid
from typing import Annotated, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import select, text

from ..datasets.validators import inspect_and_normalize_thermal
from .auth import AuthError, Principal
from .contracts import (
    ChunkApprovalRequest,
    ChunkRejectRequest,
    EnvironmentPerceptionRequest,
    EnvironmentPerceptionResponse,
    ModelRole,
    Role,
    RunCreateRequest,
    TERMINAL_STATES,
    TranscriptConfirmRequest,
)
from .db import CvatJobRecord, GuidelineRecord, Project
from .run_service import HostedService
from .tenancy import TenantAccessError, enforce_project_scope, enforce_role
from .tool_dispatcher import ToolExecutionContext
from .writeback import WriteConflictError
from .voice import VoiceGateway, VoiceGatewayError


class AgentRunRequest(BaseModel):
    project_id: str = Field(min_length=1, max_length=64)
    goal: str = Field(min_length=1, max_length=500)
    task_id: Optional[int] = Field(default=None, gt=0)
    job_id: Optional[int] = Field(default=None, gt=0)
    frame: Optional[int] = Field(default=None, ge=0)

class VoiceSpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=600)
    language_code: str = Field(min_length=2, max_length=12)


def create_hosted_app(service: HostedService) -> FastAPI:
    api = FastAPI(title="Project Vision Harness API", version="0.2.0")
    api.state.service = service
    voice_gateway = VoiceGateway(service.model_registry, service.secrets)

    def require_principal(authorization: str = Header(default="")) -> Principal:
        try:
            return service.auth.authenticate(authorization)
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from None

    CurrentUser = Annotated[Principal, Depends(require_principal)]

    def _map_errors(exc: Exception) -> HTTPException:
        if isinstance(exc, TenantAccessError):
            return HTTPException(status_code=403, detail=str(exc))
        if isinstance(exc, LookupError):
            return HTTPException(status_code=404, detail=str(exc))
        if isinstance(exc, WriteConflictError):
            return HTTPException(status_code=409, detail=str(exc))
        return HTTPException(status_code=400, detail=str(exc))

    @api.get("/health")
    def health():
        return {"ok": True, "service": "project-vision-harness", "version": "0.2.0"}

    @api.get("/ready")
    def ready():
        db_ok = False
        try:
            with service.db.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False
        auth_count = len(getattr(service.auth, "_by_digest", {}))
        models_count = len(getattr(service.model_registry, "_artifacts", {}))
        payload = {
            "ready": db_ok,
            "database_ok": db_ok,
            "queue_backend": type(service.queue).__name__,
            "auth_principals_loaded": auth_count,
            "models_registered": models_count,
        }
        return JSONResponse(status_code=200 if db_ok else 503, content=payload)

    @api.get("/v1/me")
    def me(principal: CurrentUser):
        return {
            "user_id": principal.user_id,
            "organization_id": principal.organization_id,
            "role": principal.role.value,
            "project_ids": sorted(principal.project_ids),
        }

    @api.get("/v1/jobs")
    def list_jobs(principal: CurrentUser):
        with service.db.Session() as s:
            proj_rows = list(
                s.scalars(
                    select(Project).where(Project.organization_id == principal.organization_id)
                ).all()
            )
            job_rows = list(
                s.scalars(
                    select(CvatJobRecord).where(
                        CvatJobRecord.organization_id == principal.organization_id,
                        CvatJobRecord.enabled.is_(True),
                    )
                ).all()
            )
        allowed_projects = [
            {"project_id": p.id, "name": p.name, "cvat_project_id": p.cvat_project_id}
            for p in proj_rows
            if principal.role == Role.ADMIN or p.id in principal.project_ids
        ]
        allowed_jobs = [
            {
                "id": j.id,
                "project_id": j.project_id,
                "task_id": j.task_id,
                "job_id": j.job_id,
                "display_name": j.display_name,
                "source_id": j.source_id,
                "frame_start": j.frame_start,
                "frame_end": j.frame_end,
                "task_kind": j.task_kind,
                "modality": j.modality,
                "license_tier": j.license_tier,
                "writable_canary": bool(j.writable_canary),
            }
            for j in job_rows
            if principal.role == Role.ADMIN or j.project_id in principal.project_ids
        ]
        return {
            "organization_id": principal.organization_id,
            "projects": allowed_projects,
            "jobs": allowed_jobs,
        }

    @api.post("/v1/perception/discover", response_model=EnvironmentPerceptionResponse)
    def discover_environment(req: EnvironmentPerceptionRequest, principal: CurrentUser):
        """Perceive active CVAT task/job metadata, visual modality, writeability, and online models."""
        with service.db.Session() as s:
            q = select(CvatJobRecord).where(
                CvatJobRecord.organization_id == principal.organization_id,
                CvatJobRecord.enabled.is_(True),
            )
            if req.task_id is not None:
                q = q.where(CvatJobRecord.task_id == req.task_id)
            if req.job_id is not None:
                q = q.where(CvatJobRecord.job_id == req.job_id)
            candidates = list(s.scalars(q).all())
        job = next(
            (j for j in candidates if principal.role == Role.ADMIN or j.project_id in principal.project_ids),
            None,
        )
        online_models: dict[str, str] = {}
        for role in (ModelRole.PLANNER_LLM, ModelRole.CONTEXT_VLM, ModelRole.DETECTOR, ModelRole.SEGMENTER, ModelRole.SPEECH_ASR):
            art = service.model_registry.resolve_role(role, principal.organization_id)
            if art is not None and art.status == "approved":
                online_models[role.value] = f"{art.model_id}:{art.version}"
        if job is None:
            return EnvironmentPerceptionResponse(
                authorized=False,
                task_id=req.task_id,
                job_id=req.job_id,
                frame=req.frame,
                write_mode="unauthorized",
                online_models=online_models,
                summary=f"Task {req.task_id} / Job {req.job_id} is not registered or authorized for this operator.",
            )
        try:
            ad = service.writeback._adapter_for(principal.organization_id, job.project_id)
        except Exception:
            ad = service.adapter
        frame_count = max(0, int(job.frame_end) - int(job.frame_start) + 1)
        frame_w = 0
        frame_h = 0
        bit_depth = 8
        needs_agc = False
        labels: list[str] = []
        existing = 0
        missing_attrs: dict[str, list[str]] = {}
        modality = job.modality
        task_kind = job.task_kind
        writable = bool(job.writable_canary)
        if ad is not None:
            if hasattr(ad, "inspect_task_metadata"):
                meta = ad.inspect_task_metadata(job.task_id)
                frame_count = int(meta.get("frame_count", frame_count))
                frame_w = int(meta.get("frame_width", 0))
                frame_h = int(meta.get("frame_height", 0))
                labels = list(meta.get("labels", []))
                raw_missing = meta.get("missing_harness_attributes", {})
                missing_attrs = raw_missing if isinstance(raw_missing, dict) else {}
                writable = writable and bool(meta.get("writable_canary", False))
                if meta.get("dimension") == "3d":
                    task_kind = "3d"
            if task_kind in {"2d", "video"} and hasattr(ad, "get_frame"):
                try:
                    frame_idx = min(max(0, req.frame), max(0, frame_count - 1))
                    img = ad.get_frame(job.task_id, frame_idx)
                    info = inspect_and_normalize_thermal(img)
                    frame_h, frame_w = int(img.shape[0]), int(img.shape[1])
                    bit_depth = info.bit_depth
                    needs_agc = info.needs_agc
                    if modality in {"", "rgb"} and info.is_thermal_like:
                        modality = "thermal_ir"
                except Exception:
                    pass
            if hasattr(ad, "read_annotations"):
                try:
                    existing = len(ad.read_annotations(job.task_id, req.frame))
                except Exception:
                    existing = 0
        write_mode = "writable_canary" if writable else "readonly_sample"
        summary = (
            f"{job.display_name} · {task_kind.upper()} · modality={modality} · "
            f"{frame_w}×{frame_h} ({bit_depth}-bit{' AGC' if needs_agc else ''}) · "
            f"labels={labels or ['none']} · license={job.license_tier} · {write_mode} · "
            f"models={list(online_models) or ['deterministic_only']}"
        )
        return EnvironmentPerceptionResponse(
            authorized=True,
            project_id=job.project_id,
            task_id=job.task_id,
            job_id=job.job_id,
            display_name=job.display_name,
            task_kind=task_kind,
            modality=modality,
            license_tier=job.license_tier,
            write_mode=write_mode,
            frame=req.frame,
            frame_count=frame_count,
            frame_width=frame_w,
            frame_height=frame_h,
            bit_depth=bit_depth,
            needs_agc=needs_agc,
            labels=labels,
            existing_annotations=existing,
            missing_harness_attributes=missing_attrs,
            online_models=online_models,
            summary=summary,
            provenance="deterministic_rules",
        )

    @api.get("/v1/agent/tools")
    def list_agent_tools(principal: CurrentUser):
        if service.dispatcher is None:
            return {"tools": []}
        return {"tools": service.dispatcher.list_for_agent()}

    @api.post("/v1/agent/run")
    def run_agent_loop(req: AgentRunRequest, principal: CurrentUser):
        try:
            enforce_project_scope(principal, principal.organization_id, req.project_id)
            enforce_role(principal, Role.ANNOTATOR)
        except TenantAccessError as exc:
            raise _map_errors(exc) from None
        if service.agent_loop is None:
            raise HTTPException(status_code=503, detail="Agent loop is not configured")
        trace_id = uuid.uuid4().hex
        ctx = ToolExecutionContext(
            organization_id=principal.organization_id,
            project_id=req.project_id,
            run_id=f"agent-{trace_id[:12]}",
            trace_id=trace_id,
            task_id=req.task_id,
            job_id=req.job_id,
            frame=req.frame,
        )
        return service.agent_loop.run(req.goal, ctx, principal).model_dump()

    @api.get("/v1/voice/status")
    def voice_status(principal: CurrentUser):
        try:
            enforce_role(principal, Role.ANNOTATOR)
        except TenantAccessError as exc:
            raise _map_errors(exc) from None
        artifact = service.model_registry.resolve_role(ModelRole.SPEECH_ASR, principal.organization_id)
        tts_artifact = service.model_registry.resolve_role(ModelRole.SPEECH_TTS, principal.organization_id)
        configured_languages = []
        if tts_artifact and tts_artifact.status == "approved":
            for language in ("hi-IN", "en-IN", "bn-IN", "gu-IN", "kn-IN", "ml-IN",
                             "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"):
                key = "SARVAM_TTS_SPEAKER_" + language.replace("-", "_").upper()
                if os.environ.get(key) or (
                    language in ("hi-IN", "en-IN")
                    and os.environ.get("SARVAM_TTS_SPEAKER", "shubh_enhi_ads")
                ):
                    configured_languages.append(language)
        return {
            "available": bool(artifact and artifact.status == "approved"),
            "provider": "sarvam" if artifact else None,
            "model_id": artifact.model_id if artifact else None,
            "model_version": artifact.version if artifact else None,
            "speech_output_available": bool(tts_artifact and tts_artifact.status == "approved" and configured_languages),
            "speech_output_languages": configured_languages,
        }

    @api.post("/v1/voice/transcribe")
    async def transcribe_voice(
        request: Request,
        principal: CurrentUser,
        mode: str = Query(default="codemix"),
        keyterms: list[str] = Query(default=[]),
    ):
        """Transcribe a short WAV command; request bytes are never written to storage."""
        try:
            enforce_role(principal, Role.ANNOTATOR)
        except TenantAccessError as exc:
            raise _map_errors(exc) from None
        declared = request.headers.get("content-length")
        if declared:
            try:
                if int(declared) > VoiceGateway.MAX_AUDIO_BYTES:
                    raise HTTPException(status_code=413, detail="Voice payload exceeds the 2 MB limit")
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid content length") from None
        content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
        if content_type not in {"audio/wav", "audio/x-wav", "audio/wave"}:
            raise HTTPException(status_code=415, detail="Only mono WAV audio is accepted")
        chunks: list[bytes] = []
        total = 0
        async for part in request.stream():
            total += len(part)
            if total > VoiceGateway.MAX_AUDIO_BYTES:
                raise HTTPException(status_code=413, detail="Voice payload exceeds the 2 MB limit")
            chunks.append(part)
        payload = b"".join(chunks)
        try:
            result = await run_in_threadpool(
                voice_gateway.transcribe,
                principal.organization_id,
                payload,
                content_type=content_type,
                mode=mode,
                keyterms=keyterms,
            )
        except VoiceGatewayError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        except Exception:
            raise HTTPException(status_code=503, detail="Hosted voice service is unavailable") from None
        return JSONResponse(
            content={
                "transcript": result.transcript,
                "language_code": result.language_code,
                "language_probability": result.language_probability,
                "provider": result.provider,
                "model_id": result.model_id,
                "model_version": result.model_version,
                "latency_ms": result.latency_ms,
            },
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    @api.post("/v1/voice/speak")
    async def synthesize_voice(req: VoiceSpeakRequest, principal: CurrentUser):
        """Return a short synthesized WAV response; audio bytes are not persisted."""
        try:
            enforce_role(principal, Role.ANNOTATOR)
            audio, model_id, model_version, latency_ms = await run_in_threadpool(
                voice_gateway.synthesize,
                principal.organization_id,
                req.text,
                language_code=req.language_code,
                speaker=(
                    os.environ.get("SARVAM_TTS_SPEAKER_" + req.language_code.replace("-", "_").upper())
                    or (
                        os.environ.get("SARVAM_TTS_SPEAKER", "shubh_enhi_ads")
                        if req.language_code in ("hi-IN", "en-IN") else ""
                    )
                ),
            )
        except TenantAccessError as exc:
            raise _map_errors(exc) from None
        except VoiceGatewayError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        except Exception:
            raise HTTPException(status_code=503, detail="Hosted speech synthesis is unavailable") from None
        return Response(
            content=audio,
            media_type="audio/wav",
            headers={
                "Cache-Control": "no-store",
                "X-PVH-Speech-Model": model_id,
                "X-PVH-Speech-Version": model_version,
                "X-PVH-Speech-Latency-Ms": str(latency_ms),
            },
        )

    @api.get("/v1/models")
    def list_models(principal: CurrentUser):
        return {"models": service.model_registry.list_public(principal.organization_id)}

    @api.post("/v1/runs", status_code=202)
    def create_run(req: RunCreateRequest, principal: CurrentUser, auto_confirm: bool = Query(default=True)):
        try:
            return service.orchestrator.create_and_enqueue_run(principal, req, auto_confirm=auto_confirm)
        except (TenantAccessError, LookupError, WriteConflictError, ValueError) as exc:
            raise _map_errors(exc) from None

    @api.get("/v1/runs/{run_id}")
    def get_run(run_id: str, principal: CurrentUser):
        try:
            return service.orchestrator.get_run(principal, run_id)
        except (TenantAccessError, LookupError) as exc:
            raise _map_errors(exc) from None

    @api.get("/v1/runs/{run_id}/events")
    def stream_events(
        run_id: str,
        principal: CurrentUser,
        after: int = Query(default=0, ge=0),
        follow: bool = Query(default=False),
        poll_interval: float = Query(default=0.25, ge=0.01, le=5.0),
        max_polls: int = Query(default=20, ge=1, le=1200),
    ):
        try:
            # Verify access before opening stream.
            service.orchestrator.get_run(principal, run_id)
        except (TenantAccessError, LookupError) as exc:
            raise _map_errors(exc) from None

        def generate():
            cursor = after
            polls = 0
            while True:
                batch = service.events.list_after(principal.organization_id, run_id, after_sequence=cursor)
                terminal = False
                for env in batch:
                    cursor = env.sequence
                    yield service.events.format_sse(env)
                    if env.state in TERMINAL_STATES:
                        terminal = True
                if not follow or terminal or polls >= max_polls:
                    break
                polls += 1
                time.sleep(poll_interval)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.post("/v1/runs/{run_id}/transcript/confirm")
    def confirm_transcript(run_id: str, req: TranscriptConfirmRequest, principal: CurrentUser):
        try:
            return service.orchestrator.confirm_transcript(principal, run_id, req.transcript)
        except (TenantAccessError, LookupError, ValueError) as exc:
            raise _map_errors(exc) from None

    @api.post("/v1/runs/{run_id}/plan/confirm", status_code=202)
    def confirm_plan(run_id: str, principal: CurrentUser):
        try:
            return service.orchestrator.confirm_plan(principal, run_id)
        except (TenantAccessError, LookupError, ValueError) as exc:
            raise _map_errors(exc) from None

    @api.post("/v1/runs/{run_id}/chunks/{chunk_index}/approve")
    def approve_chunk(run_id: str, chunk_index: int, req: ChunkApprovalRequest, principal: CurrentUser):
        try:
            return service.orchestrator.approve_chunk(principal, run_id, chunk_index, req)
        except (TenantAccessError, LookupError, WriteConflictError, ValueError) as exc:
            raise _map_errors(exc) from None

    @api.post("/v1/runs/{run_id}/chunks/{chunk_index}/reject")
    def reject_chunk(run_id: str, chunk_index: int, req: ChunkRejectRequest, principal: CurrentUser):
        try:
            return service.orchestrator.reject_chunk(principal, run_id, chunk_index, req.reason)
        except (TenantAccessError, LookupError, ValueError) as exc:
            raise _map_errors(exc) from None

    @api.post("/v1/runs/{run_id}/cancel")
    def cancel_run(run_id: str, principal: CurrentUser):
        try:
            return service.orchestrator.cancel_run(principal, run_id)
        except (TenantAccessError, LookupError) as exc:
            raise _map_errors(exc) from None

    @api.post("/v1/runs/{run_id}/undo")
    def undo_run(run_id: str, principal: CurrentUser):
        try:
            return service.orchestrator.undo_run(principal, run_id).model_dump()
        except (TenantAccessError, LookupError, WriteConflictError) as exc:
            raise _map_errors(exc) from None

    @api.get("/v1/guidelines")
    def list_guidelines(principal: CurrentUser, project_id: str = Query(...)):
        with service.db.Session() as s:
            project = s.get(Project, project_id)
            if project is None:
                raise HTTPException(status_code=404, detail="Project not found")
            try:
                enforce_project_scope(principal, project.organization_id, project.id)
            except TenantAccessError as exc:
                raise _map_errors(exc) from None
            rows = list(
                s.scalars(
                    select(GuidelineRecord).where(
                        GuidelineRecord.organization_id == principal.organization_id,
                        GuidelineRecord.project_id == project.id,
                    )
                ).all()
            )
        return [
            {
                "id": g.id,
                "class_name": g.class_name,
                "text": g.text,
                "version": g.version,
                "status": g.status,
                "approved_by": g.approved_by,
            }
            for g in rows
        ]

    @api.get("/v1/audit")
    def list_audit(principal: CurrentUser, limit: int = Query(default=100, ge=1, le=500)):
        try:
            enforce_role(principal, Role.REVIEWER)
        except TenantAccessError as exc:
            raise _map_errors(exc) from None
        rows = service.db.list_audit(principal.organization_id, limit=limit)
        return [
            {
                "id": r.id,
                "actor": r.actor,
                "action": r.action,
                "target": r.target,
                "result": r.result,
                "trace_id": r.trace_id,
                "detail": r.detail_json,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]

    return api
