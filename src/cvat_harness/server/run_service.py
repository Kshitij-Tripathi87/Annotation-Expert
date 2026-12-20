"""Service container wiring DB, auth, queue, object store, model registry, writeback, and orchestrator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sqlalchemy import select

from ..datasets.validators import inspect_and_normalize_thermal
from .agent_loop import AgentLoop, GatewayPlannerBackend, RuleBasedPlannerBackend
from .auth import TokenAuthenticator
from .contracts import ModelRole, Role
from .db import CvatJobRecord, ExemplarRecord, GuidelineRecord, SaaSDatabase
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
    segmenter_tools: Any | None = None,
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
            return {
                "candidates": [],
                "unresolved_frames": list(range(args.frame_start, args.frame_end + 1)),
                "provenance": "deterministic_rules",
            }
        ad = _resolve_adapter(ctx.organization_id, ctx.project_id)
        if ad is None or not hasattr(ad, "get_frame"):
            return {
                "candidates": [],
                "unresolved_frames": list(range(args.frame_start, args.frame_end + 1)),
                "provenance": "deterministic_rules",
            }
        allowed = list(args.classes) or (list(ad.get_label_names(args.task_id)) if hasattr(ad, "get_label_names") else [])
        candidates: list[dict[str, Any]] = []
        unresolved: list[int] = []
        provenance = "deterministic_rules"
        for fidx in range(args.frame_start, args.frame_end + 1):
            try:
                img = ad.get_frame(args.task_id, fidx)
                h, w = int(img.shape[0]), int(img.shape[1])
                res = gateway.chat_json(
                    ModelRole.DETECTOR,
                    ctx.organization_id,
                    [
                        {
                            "role": "system",
                            "content": (
                                "Return JSON ONLY: {\"boxes\": [{\"x_min\":0-1,\"y_min\":0-1,\"x_max\":0-1,\"y_max\":0-1,"
                                "\"label\":\"<allowed>\",\"score\":0-1}]}. Use only allowed labels."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Task {args.task_id} frame {fidx} ({w}x{h}), allowed labels={allowed}.",
                        },
                    ],
                    trace_id=ctx.trace_id,
                )
                provenance = res.provenance
                raw_boxes = res.data.get("boxes", [])
                if not isinstance(raw_boxes, list):
                    unresolved.append(fidx)
                    continue
                for b in raw_boxes:
                    if not isinstance(b, dict):
                        continue
                    lbl = str(b.get("label", ""))
                    if allowed and lbl not in allowed:
                        continue
                    try:
                        x1, y1, x2, y2 = float(b["x_min"]), float(b["y_min"]), float(b["x_max"]), float(b["y_max"])
                        sc = float(b["score"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0 and 0.0 <= sc <= 1.0):
                        continue
                    candidates.append(
                        {
                            "frame": fidx,
                            "label": lbl,
                            "box": [int(round(x1 * w)), int(round(y1 * h)), int(round(x2 * w)), int(round(y2 * h))],
                            "score": sc,
                        }
                    )
            except Exception:
                unresolved.append(fidx)
        return {"candidates": candidates, "unresolved_frames": unresolved, "provenance": provenance}

    def run_segmenter(args, ctx, _principal):
        if segmenter_tools is not None:
            ad = _resolve_adapter(ctx.organization_id, ctx.project_id)
            if ad is not None and hasattr(ad, "get_frame"):
                from ..backends.vision_tools import VisionCallContext

                allowed = tuple(args.classes) or tuple(ad.get_label_names(args.task_id) if hasattr(ad, "get_label_names") else ())
                vctx = VisionCallContext(
                    organization_id=ctx.organization_id,
                    project_id=ctx.project_id,
                    task_id=args.task_id,
                    job_id=ctx.job_id or 0,
                    run_id=ctx.run_id,
                    frame_start=args.frame_start,
                    frame_end=args.frame_end,
                    allowed_labels=allowed,
                )
                candidates: list[dict[str, Any]] = []
                unresolved: list[int] = []
                for fidx in range(args.frame_start, args.frame_end + 1):
                    try:
                        img = ad.get_frame(args.task_id, fidx)
                        for lbl in allowed:
                            for prop in segmenter_tools.segment_frame(vctx, img, frame=fidx, label=lbl):
                                candidates.append(
                                    {
                                        "frame": fidx,
                                        "label": prop.label,
                                        "box": list(prop.box),
                                        "score": float(prop.score),
                                    }
                                )
                    except Exception:
                        unresolved.append(fidx)
                return {"candidates": candidates, "unresolved_frames": unresolved, "provenance": "local_model"}
        artifact = gateway.registry.resolve_role(ModelRole.SEGMENTER, ctx.organization_id)
        if artifact is None or artifact.status != "approved":
            return {"candidates": [], "unresolved_frames": list(range(args.frame_start, args.frame_end + 1)), "provenance": "deterministic_rules"}
        return {"candidates": [], "unresolved_frames": list(range(args.frame_start, args.frame_end + 1)), "provenance": "provisional_fallback"}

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

    def retrieve_exemplars(args, ctx, _principal):
        limit = int(getattr(args, "limit", 5) or 5)
        class_name = getattr(args, "class_name", None)
        with db.Session() as s:
            ex_q = select(ExemplarRecord).where(
                ExemplarRecord.organization_id == ctx.organization_id,
                ExemplarRecord.project_id == ctx.project_id,
            )
            if class_name:
                ex_q = ex_q.where(ExemplarRecord.class_name == class_name)
            ex_rows = list(s.scalars(ex_q.order_by(ExemplarRecord.created_at.desc()).limit(limit)).all())
            gl_rows = list(
                s.scalars(
                    select(GuidelineRecord).where(
                        GuidelineRecord.organization_id == ctx.organization_id,
                        GuidelineRecord.project_id == ctx.project_id,
                        GuidelineRecord.status.in_(("active", "approved")),
                    )
                ).all()
            )
        guidelines = [
            {
                "id": g.id,
                "lineage_id": g.lineage_id,
                "class_name": g.class_name,
                "text": g.text,
                "version": g.version,
                "status": g.status,
            }
            for g in gl_rows
            if not class_name or g.class_name in (None, "", class_name)
        ]
        exemplars = [
            {
                "id": e.id,
                "class_name": e.class_name,
                "embedding_ref": e.embedding_ref,
                "quality": e.quality,
                "source": e.source,
            }
            for e in ex_rows
        ]
        return {"exemplars": exemplars, "guidelines": guidelines[:limit], "provenance": "deterministic_rules"}

    return {
        "get_active_context": get_active_context,
        "list_authorized_jobs": list_authorized_jobs,
        "get_frame": get_frame,
        "describe_frame": describe_frame,
        "run_detector": run_detector,
        "run_segmenter": run_segmenter,
        "verify_proposal": verify_proposal,
        "retrieve_exemplars": retrieve_exemplars,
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
    segmenter_tools: Any | None = None,
) -> HostedService:
    db.create_all()
    events = EventLog(db)
    gateway = model_gateway or ModelGateway(model_registry, secrets=secrets)
    writeback = WritebackService(db, adapter, adapter_resolver=adapter_resolver)
    orchestrator = Orchestrator(db, queue, events, writeback, model_gateway=gateway)
    active_dispatcher = dispatcher or build_default_dispatcher(
        handlers=_build_default_handlers(db, adapter, adapter_resolver, gateway, segmenter_tools=segmenter_tools)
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
