"""Hosted multi-tenant FastAPI application for Project Vision Harness.

All protected routes require bearer authentication and enforce strict organization/project scope.
"""

from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from .auth import AuthError, Principal
from .contracts import (
    ChunkApprovalRequest,
    ChunkRejectRequest,
    Role,
    RunCreateRequest,
    TranscriptConfirmRequest,
)
from .db import GuidelineRecord, Project
from .run_service import HostedService
from .tenancy import TenantAccessError, enforce_project_scope, enforce_role
from .writeback import WriteConflictError


def create_hosted_app(service: HostedService) -> FastAPI:
    api = FastAPI(title="Project Vision Harness API", version="0.2.0")
    api.state.service = service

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
        return {"ready": True, "database": "configured", "queue": "configured"}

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
            rows = list(
                s.scalars(
                    select(Project).where(Project.organization_id == principal.organization_id)
                ).all()
            )
        allowed = [
            {"project_id": p.id, "name": p.name, "cvat_project_id": p.cvat_project_id}
            for p in rows
            if principal.role == Role.ADMIN or p.id in principal.project_ids
        ]
        return {"organization_id": principal.organization_id, "projects": allowed}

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
    ):
        try:
            # Verify access before opening stream.
            service.orchestrator.get_run(principal, run_id)
        except (TenantAccessError, LookupError) as exc:
            raise _map_errors(exc) from None
        envelopes = service.events.list_after(principal.organization_id, run_id, after_sequence=after)

        def generate():
            for env in envelopes:
                yield service.events.format_sse(env)

        return StreamingResponse(generate(), media_type="text/event-stream")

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
