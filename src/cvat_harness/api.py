"""Small REST service around the harness. One organization config per service instance."""
from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import OrgConfig, load_config
from .demo import default_config_path
from .cvat_adapter import AnnotationAdapter, build_adapter
from .evaluation import evaluate, shapes_from_candidates
from .pipeline import Harness
from .storage import Store


class RunRequest(BaseModel):
    task_id: int
    sequence: bool = True


class ApproveRequest(BaseModel):
    approved_by: str


class IngestRequest(BaseModel):
    task_id: int
    annotator: Optional[str] = None


class EvalRequest(BaseModel):
    task_id: int
    iou_threshold: float = 0.5


def create_app(cfg: OrgConfig | None = None, adapter: AnnotationAdapter | None = None,
               harness: Harness | None = None) -> FastAPI:
    cfg = cfg or load_config(os.environ.get("HARNESS_CONFIG", default_config_path()))
    harness = harness or Harness(cfg, Store(cfg.database_url))
    adapter = adapter or build_adapter(cfg.cvat)
    store = harness.store
    app = FastAPI(title="CVAT Harness", version="0.1.0")
    app.state.harness, app.state.adapter = harness, adapter

    @app.get("/health")
    def health():
        return {"ok": True, "org": cfg.org, "classes": cfg.class_names()}

    @app.post("/v1/runs")
    def start_run(req: RunRequest):
        try:
            out = harness.run_task(adapter, req.task_id, req.sequence)
        except KeyError:
            raise HTTPException(404, f"unknown task {req.task_id}")
        return {"run_id": out["run_id"], "metrics": out["metrics"]}

    @app.get("/v1/runs/{run_id}")
    def get_run(run_id: str):
        r = store.get_run(run_id)
        if r is None:
            raise HTTPException(404, "unknown run")
        return {"id": r.id, "task_id": r.task_id, "status": r.status, "config": r.config, "metrics": r.metrics}

    @app.get("/v1/guidelines")
    def guidelines(status: Optional[str] = None):
        return [{"id": g.id, "class": g.class_name, "text": g.text, "status": g.status, "version": g.version,
                 "source": g.source, "evidence": g.evidence} for g in store.list_guidelines(status)]

    @app.post("/v1/guidelines/{gid}/approve")
    def approve(gid: str, req: ApproveRequest):
        if not store.set_guideline_status(gid, "approved", req.approved_by):
            raise HTTPException(404, "unknown guideline")
        return {"id": gid, "status": "approved"}

    @app.post("/v1/guidelines/{gid}/retire")
    def retire(gid: str):
        if not store.set_guideline_status(gid, "retired"):
            raise HTTPException(404, "unknown guideline")
        return {"id": gid, "status": "retired"}

    @app.post("/v1/corrections/ingest")
    def ingest(req: IngestRequest):
        return harness.ingest_corrections(adapter, req.task_id, req.annotator)

    @app.post("/v1/eval")
    def run_eval(req: EvalRequest):
        out = harness.run_task(adapter, req.task_id)
        m = evaluate(shapes_from_candidates(out["results"]), adapter.gold(req.task_id), req.iou_threshold)
        return {"run_id": out["run_id"], "metrics": m}

    return app
