"""Loopback-only FastAPI router exposing local capable agents to HUD, CLI, and Step-2 Harness."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from .runtime_manager import LlamaServerManager
from .supervisor import LocalCapableSupervisor, validate_mode

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


class LocalGoalRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=1000)
    session_id: str = Field(default="local-default", min_length=1, max_length=128)
    max_steps: int = Field(default=6, ge=1, le=12)
    mode: Optional[str] = None
    auto_execute_reversible: bool = True
    confirmed_pending: Optional[dict[str, Any]] = None


def build_local_api_router(
    runtime: LlamaServerManager,
    supervisor: LocalCapableSupervisor,
) -> APIRouter:
    router = APIRouter(prefix="/local", tags=["local-agents"])

    def _require_loopback(request: Request) -> None:
        host = request.client.host if request.client else ""
        if host not in _LOOPBACK_HOSTS:
            raise HTTPException(status_code=403, detail="Local agent control routes accept loopback clients only.")

    @router.get("/runtime/status")
    def runtime_status(request: Request):
        _require_loopback(request)
        return runtime.status().to_dict()

    @router.post("/runtime/start")
    def runtime_start(request: Request):
        _require_loopback(request)
        try:
            return runtime.start(wait_seconds=60.0).to_dict()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None

    @router.post("/runtime/stop")
    def runtime_stop(request: Request):
        _require_loopback(request)
        runtime.stop()
        return {"ok": True}

    @router.get("/windows")
    def list_windows(request: Request):
        _require_loopback(request)
        return {"windows": [w.to_dict() for w in supervisor.computer.list_windows()]}

    @router.get("/ui-tree")
    def ui_tree(request: Request, window_title: str = "", max_items: int = 40):
        _require_loopback(request)
        return {
            "elements": [
                e.to_dict()
                for e in supervisor.computer.inspect_ui_tree(window_title=window_title, max_items=max_items)
            ]
        }

    @router.get("/browser/cvat-context")
    def browser_cvat_context(request: Request):
        _require_loopback(request)
        return {"context": supervisor.browser_context_provider()}

    @router.post("/agent/run")
    def run_local_agent(req: LocalGoalRequest, request: Request):
        _require_loopback(request)
        try:
            eff_mode = validate_mode(req.mode) if req.mode is not None else supervisor.mode
            return supervisor.run_goal(
                req.goal,
                session_id=req.session_id,
                max_steps=req.max_steps,
                mode=eff_mode,
                auto_execute_reversible=req.auto_execute_reversible,
                confirmed_pending=req.confirmed_pending,
            ).to_dict()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @router.post("/agent/abort")
    def abort_local_agent(request: Request):
        _require_loopback(request)
        supervisor.abort()
        return {"ok": True, "aborted": True}

    @router.get("/memory/receipts")
    def list_receipts(request: Request, limit: int = 50):
        _require_loopback(request)
        return {"receipts": supervisor.memory.list_receipts(limit=min(max(1, limit), 200))}

    return router
