"""Service container wiring DB, auth, queue, object store, model registry, writeback, and orchestrator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sqlalchemy import select

from ..datasets.validators import inspect_and_normalize_thermal
from .agent_loop import AgentLoop, GatewayPlannerBackend, RuleBasedPlannerBackend
from .auth import TokenAuthenticator
from .contracts import ModelRole, Role
from .db import CvatJobRecord, SaaSDatabase
from .events import EventLog
from .model_gateway import ModelGateway
from .model_registry import ModelRegistry
from .object_store import ObjectStore
from .orchestrator import Orchestrator
from .queue import WorkQueue
from .secrets import SecretProvider
from .specialists import build_default_dispatcher
from .tool_dispatcher import ToolDispatcher
from .writeback import WritebackService


@dataclass
class HostedService:
    db: SaaSDatabase
    auth: TokenAuthenticator
    queue: WorkQueue
    events: EventLog
    object_store: ObjectStore
    model_registry: ModelRegistry
    model_gateway: ModelGateway
    secrets: SecretProvider
    adapter: Any | None
    writeback: WritebackService
    orchestrator: Orchestrator
    dispatcher: ToolDispatcher | None = None
    agent_loop: AgentLoop | None = None


def _build_default_handlers(
    db: SaaSDatabase,
    adapter: Any | None,
    adapter_resolver: Callable[[str, str], Any] | None,
    gateway: ModelGateway,
) -> dict[str, Callable]:
    def _resolve_adapter(org_id: str, project_id: str) -> Any | None:
        if adapter_resolver is not None:
            return adapter_resolver(org_id, project_id)
        return adapter

    def get_active_context(_args, ctx, _principal):
        return {
            "task_id": ctx.task_id,
            "job_id": ctx.job_id,
            "frame": ctx.frame,
            "source": "api_confirmed" if ctx.task_id and ctx.job_id else "user_selected",
            "provenance": "deterministic_rules",
        }

    def list_authorized_jobs(_args, _ctx, principal):
        with db.Session() as s:
            rows = list(
                s.scalars(
                    select(CvatJobRecord).where(
                        CvatJobRecord.organization_id == principal.organization_id,
                        CvatJobRecord.enabled.is_(True),
                    )
                ).all()
            )
        jobs = [
            {
                "id": j.id,
                "project_id": j.project_id,
                "task_id": j.task_id,
                "job_id": j.job_id,
                "display_name": j.display_name,
                "task_kind": j.task_kind,
                "modality": j.modality,
                "license_tier": j.license_tier,
                "writable_canary": bool(j.writable_canary),
            }
            for j in rows
            if principal.role == Role.ADMIN or j.project_id in principal.project_ids
        ]
        return {"jobs": jobs, "provenance": "deterministic_rules"}

    def get_frame(args, ctx, principal):
        ad = _resolve_adapter(ctx.organization_id, ctx.project_id)
        if ad is None or not hasattr(ad, "get_frame"):
            return {"task_id": args.task_id, "frame": args.frame, "width": 1, "height": 1, "provenance": "deterministic_rules"}
        img = ad.get_frame(args.task_id, args.frame)
        info = inspect_and_normalize_thermal(img)
        return {
            "task_id": args.task_id,
            "frame": args.frame,
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            "provenance": "deterministic_rules",
            "evidence_refs": [
                f"frame:{args.task_id}:{args.frame}",
                f"modality:{'thermal_ir' if info.is_thermal_like else 'rgb'}",
                f"bit_depth:{info.bit_depth}",
            ],
        }

    def describe_frame(args, ctx, principal):
        ad = _resolve_adapter(ctx.organization_id, ctx.project_id)
        labels: list[str] = []
        modality = "unknown"
        bit_depth = 8
        needs_agc = False
        dims = ""
        if ad is not None and hasattr(ad, "get_frame"):
            img = ad.get_frame(args.task_id, args.frame)
            info = inspect_and_normalize_thermal(img)
            modality = "thermal_ir" if info.is_thermal_like else "rgb"
            bit_depth = info.bit_depth
            needs_agc = info.needs_agc
            dims = f"{img.shape[1]}x{img.shape[0]}"
            if hasattr(ad, "get_label_names"):
                labels = list(ad.get_label_names(args.task_id))
        artifact = gateway.registry.resolve_role(ModelRole.CONTEXT_VLM, ctx.organization_id)
        if artifact is not None and artifact.status == "approved":
            try:
                res = gateway.chat_json(
                    ModelRole.CONTEXT_VLM,
                    ctx.organization_id,
                    [
                        {
                            "role": "system",
                            "content": "Summarize the visual scene as JSON: {\"description\": str, \"visible_objects\": [str]}. Never invent objects.",
                        },
                        {
                            "role": "user",
                            "content": f"Task {args.task_id} frame {args.frame} ({dims}, modality={modality}, labels={labels}).",
                        },
                    ],
                    trace_id=ctx.trace_id,
                )
                return {
                    "description": str(res.data.get("description", "")),
                    "visible_objects": [str(x) for x in res.data.get("visible_objects", [])],
                    "provenance": res.provenance,
                }
            except Exception:
                pass
        desc = (
            f"Deterministic inspection: task {args.task_id}, frame {args.frame} ({dims or 'unknown size'}), "
            f"modality={modality}, bit_depth={bit_depth}"
            + (" (AGC required)" if needs_agc else "")
            + f", labels={labels or ['unlabeled']}. No live Context VLM configured."
        )
        return {"description": desc, "visible_objects": [], "provenance": "deterministic_rules"}

    def run_detector(args, ctx, _principal):
        # Never fabricate detections when no detector endpoint is configured.
        artifact = gateway.registry.resolve_role(ModelRole.DETECTOR, ctx.organization_id)
        if artifact is None or artifact.status != "approved":
            return {"candidates": [], "unresolved_frames": list(range(args.frame_start, args.frame_end + 1)), "provenance": "deterministic_rules"}
        return {"candidates": [], "unresolved_frames": [], "provenance": "provisional_fallback"}

    def run_segmenter(args, ctx, _principal):
        artifact = gateway.registry.resolve_role(ModelRole.SEGMENTER, ctx.organization_id)
        if artifact is None or artifact.status != "approved":
            return {"candidates": [], "unresolved_frames": list(range(args.frame_start, args.frame_end + 1)), "provenance": "deterministic_rules"}
        return {"candidates": [], "unresolved_frames": [], "provenance": "provisional_fallback"}

    def verify_proposal(args, _ctx, _principal):
        accepted = sum(1 for p in args.proposals if float(p.get("score", 0.0)) >= 0.85)
        rejected = sum(1 for p in args.proposals if float(p.get("score", 0.0)) < 0.30)
        review_req = len(args.proposals) - accepted - rejected
        return {
            "accepted": accepted,
            "review_required": max(0, review_req),
            "rejected": rejected,
            "issues": [] if args.proposals else ["no_candidates_returned"],
            "provenance": "deterministic_rules",
        }

    return {
        "get_active_context": get_active_context,
        "list_authorized_jobs": list_authorized_jobs,
        "get_frame": get_frame,
        "describe_frame": describe_frame,
        "run_detector": run_detector,
        "run_segmenter": run_segmenter,
        "verify_proposal": verify_proposal,
    }


def build_hosted_service(
    *,
    db: SaaSDatabase,
    auth: TokenAuthenticator,
    queue: WorkQueue,
    object_store: ObjectStore,
    model_registry: ModelRegistry,
    secrets: SecretProvider,
    adapter: Any | None = None,
    adapter_resolver=None,
    model_gateway: ModelGateway | None = None,
    dispatcher: ToolDispatcher | None = None,
    agent_loop: AgentLoop | None = None,
) -> HostedService:
    db.create_all()
    events = EventLog(db)
    gateway = model_gateway or ModelGateway(model_registry, secrets=secrets)
    writeback = WritebackService(db, adapter, adapter_resolver=adapter_resolver)
    orchestrator = Orchestrator(db, queue, events, writeback, model_gateway=gateway)
    active_dispatcher = dispatcher or build_default_dispatcher(
        handlers=_build_default_handlers(db, adapter, adapter_resolver, gateway)
    )
    active_loop = agent_loop or AgentLoop(
        active_dispatcher,
        GatewayPlannerBackend(gateway, fallback=RuleBasedPlannerBackend()),
    )
    return HostedService(
        db=db,
        auth=auth,
        queue=queue,
        events=events,
        object_store=object_store,
        model_registry=model_registry,
        model_gateway=gateway,
        secrets=secrets,
        adapter=adapter,
        writeback=writeback,
        orchestrator=orchestrator,
        dispatcher=active_dispatcher,
        agent_loop=active_loop,
    )
