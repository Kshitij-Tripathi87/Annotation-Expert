"""Read-only, registry-scoped inspection worker (Day 1 client-driven + Day 2 server-owned).

Serve behind a loopback SSH tunnel or trusted local gateway.
Never accepts CVAT cookies, never writes to CVAT, and never retains raw audio.
"""

import argparse
import base64
import hashlib
import json
import secrets
import sqlite3
import time
import wave
from collections.abc import Callable
from contextlib import closing
from io import BytesIO
from pathlib import Path
from typing import Annotated

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request

from .commands import COMMAND_PHRASES, command_action, normalize_command
from .registry import Job, JobAccessError, Operator, Registry, load_registry
from .server_runner import ServerRunner
from .tracker import TemplateTracker, box_iou, decode_grayscale

SpeechDecoder = Callable[[bytes], str]


class ContextError(ValueError):
    """Raised when a run context is stale, switched, or mutated."""


def _default_speech_decoder(pcm: bytes) -> str:
    from pocketsphinx import Decoder

    grammar = " | ".join(COMMAND_PHRASES)
    decoder = Decoder(samprate=16000, loglevel="ERROR")
    decoder.add_jsgf_string("commands", f"#JSGF V1.0; grammar commands; public <c> = {grammar};")
    decoder.activate_search("commands")
    decoder.start_utt()
    decoder.process_raw(pcm, False, True)
    decoder.end_utt()
    hypothesis = decoder.hyp()
    return hypothesis.hypstr if hypothesis else ""


def validate_selection(value: object, width: int, height: int) -> list[int]:
    if not isinstance(value, list) or len(value) != 4 or any(type(x) is not int for x in value):
        raise ValueError("Selection must be four integer coordinates")
    x1, y1, x2, y2 = value
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        raise ValueError("Select a genuine, non-empty box inside the actual frame")
    return value


class Worker:
    def __init__(
        self,
        directory: str | Path,
        database: str | Path,
        registry: Registry,
        *,
        server_runner: ServerRunner | None = None,
        speech_decoder: SpeechDecoder | None = None,
        verify_source_pixels: bool = True,
    ):
        self.database = str(database)
        self.registry = registry
        self.server_runner = server_runner
        self.speech_decoder = speech_decoder or _default_speech_decoder
        self.verify_source_pixels = verify_source_pixels
        self.sources: dict[str, dict] = {}

        directory = Path(directory)
        for source in {job.source for job in registry.enabled.values()}:
            if source.hashes_path is not None and source.hashes_path.exists():
                images: list[np.ndarray] = []
                lines = source.hashes_path.read_text(encoding="utf-8").splitlines()
                if len(lines) != source.frame_count:
                    raise ValueError(f"Unexpected source inventory length for {source.id}")
                for line in lines:
                    sha, name = line.split()
                    raw = (directory / name).read_bytes()
                    if hashlib.sha256(raw).hexdigest() != sha:
                        raise ValueError(f"Unrecognized source: {name}")
                    image = decode_grayscale(raw, source.width, source.height)
                    images.append(image)
                gold = (
                    json.loads(source.reference_path.read_text(encoding="utf-8"))
                    if source.reference_path is not None and source.reference_path.exists()
                    else {}
                )
                self.sources[source.id] = {"images": images, "gold": gold}

        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS contexts(
                    operator TEXT PRIMARY KEY,
                    context_id TEXT UNIQUE NOT NULL,
                    job_id TEXT NOT NULL,
                    config_digest TEXT NOT NULL,
                    source_digest TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs(
                    id TEXT PRIMARY KEY,
                    operator TEXT NOT NULL,
                    cvat_user_id TEXT NOT NULL,
                    task_id INTEGER NOT NULL,
                    job_id TEXT NOT NULL,
                    cvat_job_id INTEGER NOT NULL,
                    source_id TEXT NOT NULL,
                    context_id TEXT UNIQUE NOT NULL,
                    config_digest TEXT NOT NULL,
                    source_digest TEXT NOT NULL,
                    seed TEXT NOT NULL,
                    start_frame INTEGER NOT NULL,
                    end_frame INTEGER NOT NULL,
                    command TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS frames(
                    run TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    box TEXT NOT NULL,
                    PRIMARY KEY(run, idx)
                );
                """
            )

    def new_context(self, operator: Operator, job: Job, config_digest: str) -> dict:
        if config_digest != self.registry.config_digest:
            raise ContextError("Registry changed; refresh the approved job list")
        context_id = secrets.token_urlsafe(24)
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT OR REPLACE INTO contexts VALUES(?,?,?,?,?,?)",
                (operator.id, context_id, job.id, config_digest, job.source.digest, time.time()),
            )
        return {
            "context_id": context_id,
            "config_digest": config_digest,
            "source_digest": job.source.digest,
            "operator_id": operator.id,
            "cvat_user_id": operator.cvat_user_id,
            "identity_verification": "registry_mapping_only",
            "job": job.public(),
            "write_to_cvat": False,
        }

    def validate_active_context(
        self, operator: Operator, job: Job, context_id: object, config_digest: object, source_digest: object
    ) -> str:
        if not isinstance(context_id, str) or not 20 <= len(context_id) <= 128:
            raise ContextError("Missing or invalid run context")
        if config_digest != self.registry.config_digest or source_digest != job.source.digest:
            raise ContextError("Stale source or configuration digest")
        with closing(sqlite3.connect(self.database, timeout=30)) as db:
            active = db.execute(
                "SELECT context_id, job_id, config_digest, source_digest FROM contexts WHERE operator=?",
                (operator.id,),
            ).fetchone()
        expected = (context_id, job.id, self.registry.config_digest, job.source.digest)
        if active != expected:
            raise ContextError("Stale or switched job context; select the job again")
        return context_id

    @staticmethod
    def _run_id(operator: Operator, job: Job, context_id: str, start: int, seed: list[int], action: str, config_digest: str) -> str:
        binding = [
            operator.id,
            operator.cvat_user_id,
            job.task_id,
            job.id,
            job.job_id,
            job.source.id,
            context_id,
            start,
            seed,
            action,
            config_digest,
            job.source.digest,
        ]
        return hashlib.sha256(json.dumps(binding, separators=(",", ":")).encode()).hexdigest()

    def step(self, job: Job, index: int, raw: bytes, operator: Operator, data: dict) -> dict:
        if type(index) is not int or not job.frame_start <= index <= job.frame_end:
            raise ValueError("Frame is outside the configured job range")
        context_id = self.validate_active_context(
            operator, job, data.get("context_id"), data.get("config_digest"), data.get("source_digest")
        )
        action = command_action(data.get("command"))
        start = data.get("start_frame")
        if type(start) is not int or not job.frame_start <= start <= index <= job.frame_end:
            raise ValueError("Starting frame and request order are outside the authorized range")
        seed = validate_selection(data.get("selection"), job.source.width, job.source.height)
        source = self.sources.get(job.source.id)

        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            active = db.execute(
                "SELECT context_id, job_id, config_digest, source_digest FROM contexts WHERE operator=?",
                (operator.id,),
            ).fetchone()
            if active != (context_id, job.id, self.registry.config_digest, job.source.digest):
                raise ContextError("Stale or switched job context; select the job again")

            run = db.execute("SELECT * FROM runs WHERE context_id=?", (context_id,)).fetchone()
            if run is None:
                if index != start:
                    raise ValueError("A new run must begin at its selected starting frame")
                run_id = self._run_id(operator, job, context_id, start, seed, action, self.registry.config_digest)
                db.execute(
                    "INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id, operator.id, operator.cvat_user_id, job.task_id, job.id, job.job_id,
                        job.source.id, context_id, self.registry.config_digest, job.source.digest,
                        json.dumps(seed), start, job.frame_end, data["command"], action, "running", time.time(),
                    ),
                )
            else:
                run_id = run[0]
                if (
                    run[1] != operator.id
                    or run[3] != job.task_id
                    or run[4] != job.id
                    or run[5] != job.job_id
                    or run[6] != job.source.id
                    or json.loads(run[10]) != seed
                    or run[11] != start
                    or run[12] != job.frame_end
                    or run[13] != data["command"]
                    or run[14] != action
                ):
                    raise ContextError("Run context is immutable; create a new selection context")

            saved = db.execute("SELECT box FROM frames WHERE run=? AND idx=?", (run_id, index)).fetchone()
            if saved is not None:
                return json.loads(saved[0])  # idempotent replay

            previous = None
            if index != start:
                prev = db.execute(
                    "SELECT box FROM frames WHERE run=? AND idx=?", (run_id, index - 1)
                ).fetchone()
                if prev is None:
                    raise ValueError("Resume at the first unfinished frame")
                previous = json.loads(prev[0])["box"]

            frame = decode_grayscale(raw, job.source.width, job.source.height)
            if self.verify_source_pixels and source is not None:
                ref_img = source["images"][index]
                diff = np.abs(frame - ref_img)
                if float(diff.mean()) > 4.0:
                    raise ValueError("Pixels differ from the approved video frame")

            if index == start:
                box = seed
                score = 1.0
                state = "suggestion"
            elif previous is None:
                box = None
                score = 0.0
                state = "review_required"
            else:
                template_frame = source["images"][start] if source is not None else frame
                template = template_frame[seed[1]:seed[3], seed[0]:seed[2]]
                tracker = TemplateTracker(template, seed)
                step_out = tracker.track_step(frame, last_box=previous, was_lost=False)
                box = step_out["box"]
                score = step_out["score"]
                state = step_out["state"]

            result = {
                "frame": index,
                "box": box,
                "score": score,
                "state": state,
                "run_id": run_id,
                "context_id": context_id,
                "job_id": job.id,
                "task_id": job.task_id,
                "cvat_job_id": job.job_id,
                "source_id": job.source.id,
                "config_digest": self.registry.config_digest,
                "source_digest": job.source.digest,
                "write_to_cvat": False,
            }
            if index == job.frame_end and source is not None and source["gold"]:
                boxes = {i: json.loads(v)["box"] for i, v in db.execute("SELECT idx, box FROM frames WHERE run=?", (run_id,))}
                boxes[index] = box
                overlap = [
                    box_iou(boxes.get(int(n)), truth) if boxes.get(int(n)) else 0.0
                    for n, truth in source["gold"].items()
                    if start < int(n) <= job.frame_end
                ]
                if overlap:
                    result["scores"] = {
                        "mean_box_iou": sum(overlap) / len(overlap),
                        "scored_frames": len(overlap),
                        "at_50": sum(s >= 0.5 for s in overlap),
                        "note": "Short-sequence evidence only; not the Day 1 release gate",
                    }

            db.execute("INSERT INTO frames VALUES(?,?,?)", (run_id, index, json.dumps(result)))
            db.execute(
                "UPDATE runs SET status=? WHERE id=?",
                ("complete" if index == job.frame_end else "running", run_id),
            )
            return result

    def run_receipt(self, run_id: str, operator: Operator) -> dict:
        with closing(sqlite3.connect(self.database)) as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise JobAccessError(404, "Unknown run")
            if row[1] != operator.id:
                raise JobAccessError(403, "Run belongs to another operator")
            proposals = [
                json.loads(v[0])
                for v in db.execute("SELECT box FROM frames WHERE run=? ORDER BY idx", (run_id,))
            ]
        return {
            "run_id": row[0],
            "operator_id": row[1],
            "cvat_user_id": row[2],
            "identity_verification": "registry_mapping_only",
            "task_id": row[3],
            "job_id": row[4],
            "cvat_job_id": row[5],
            "source_id": row[6],
            "context_id": row[7],
            "config_digest": row[8],
            "source_digest": row[9],
            "selection": json.loads(row[10]),
            "start_frame": row[11],
            "frame_end": row[12],
            "command": row[13],
            "action": row[14],
            "status": row[15],
            "created": row[16],
            "write_to_cvat": False,
            "proposals": proposals,
        }


async def _read_bounded(request: Request, budget: int = 1_000_000) -> bytes:
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > budget:
            raise HTTPException(413, "Request exceeds budget")
        buf.extend(chunk)
    return bytes(buf)


def app(worker: Worker) -> FastAPI:
    registry = worker.registry

    def auth(authorization: str = Header(default="")) -> Operator:
        operator = registry.authenticate(authorization)
        if operator is None:
            raise HTTPException(403, "Valid operator credentials required")
        return operator

    Authorized = Annotated[Operator, Depends(auth)]

    def job_or_http(job_id: str, operator: Operator) -> Job:
        try:
            return registry.job_for(job_id, operator)
        except JobAccessError as exc:
            raise HTTPException(exc.status, str(exc)) from None

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @api.get("/health")
    def health():
        return {"status": "ok", "config_digest": registry.config_digest}

    @api.get("/v1/jobs")
    def list_jobs(operator: Authorized):
        return {
            "operator_id": operator.id,
            "cvat_user_id": operator.cvat_user_id,
            "identity_verification": "extension_required_or_restricted_trial_principal",
            "cvat_origin": registry.origin,
            "config_digest": registry.config_digest,
            "jobs": [job.public() for job in registry.jobs_for(operator)],
        }

    @api.get("/v1/jobs/{job_id}")
    def job_detail(job_id: str, operator: Authorized):
        job = job_or_http(job_id, operator)
        return job.public() | {
            "config_digest": registry.config_digest,
            "operator_id": operator.id,
            "cvat_user_id": operator.cvat_user_id,
        }

    @api.post("/v1/contexts")
    async def create_context(request: Request, operator: Authorized):
        try:
            data = json.loads(await _read_bounded(request, 4096))
            job = job_or_http(data["job_id"], operator)
            return worker.new_context(operator, job, data["config_digest"])
        except ContextError as exc:
            raise HTTPException(409, str(exc)) from None
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(400, "Invalid job selection context") from exc

    @api.post("/v1/jobs/{job_id}/frames/{frame}")
    async def process_frame(job_id: str, frame: int, request: Request, operator: Authorized):
        job = job_or_http(job_id, operator)
        try:
            data = json.loads(await _read_bounded(request))
            raw = base64.b64decode(data["image"], validate=True)
            return worker.step(job, frame, raw, operator, data)
        except ContextError as exc:
            raise HTTPException(409, str(exc)) from None
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            raise HTTPException(400, "Invalid frame, selection, command, context or order") from exc

    @api.get("/v1/runs/{run_id}")
    def run_status(run_id: str, operator: Authorized):
        try:
            return worker.run_receipt(run_id, operator)
        except JobAccessError as exc:
            raise HTTPException(exc.status, str(exc)) from None

    @api.post("/v1/speech")
    async def speech(request: Request, operator: Authorized):
        raw = await _read_bounded(request, 320100)
        try:
            with wave.open(BytesIO(raw)) as clip:
                if (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) != (1, 2, 16000):
                    raise ValueError("Expected mono 16-bit 16kHz PCM WAV")
                pcm = clip.readframes(clip.getnframes())
                if not 3200 <= len(pcm) <= 320000 or len(pcm) != clip.getnframes() * 2:
                    raise ValueError("Audio duration out of bounds")
            samples = np.frombuffer(pcm, dtype="<i2").astype(float)
            if float(np.sqrt(np.mean(samples**2))) < 32.0:
                raise ValueError("Audio too quiet")
            transcript = worker.speech_decoder(pcm)
            action = command_action(transcript)
            return {"transcript": COMMAND_PHRASES[normalize_command(transcript)], "action": action}
        except (wave.Error, EOFError, ValueError):
            raise HTTPException(422, "Repeat an approved inspection command or type it") from None

    # ---- Day 2: server-owned long-video execution endpoints ----
    @api.post("/v1/jobs/{job_id}/server-runs", status_code=202)
    async def start_server_run(job_id: str, request: Request, operator: Authorized):
        if worker.server_runner is None:
            raise HTTPException(503, "Server-owned execution is not configured")
        job = job_or_http(job_id, operator)
        try:
            data = json.loads(await _read_bounded(request, 16384))
            context_id = worker.validate_active_context(
                operator, job, data.get("context_id"), data.get("config_digest"), data.get("source_digest")
            )
            action = command_action(data.get("command"))
            start = data.get("start_frame")
            if type(start) is not int or not job.frame_start <= start <= job.frame_end:
                raise ValueError("Starting frame is outside the authorized range")
            seed = validate_selection(data.get("selection"), job.source.width, job.source.height)
            return worker.server_runner.start_run(
                operator,
                job,
                context_id,
                registry.config_digest,
                start,
                seed,
                data["command"],
                action,
                async_exec=True,
            )
        except ContextError as exc:
            raise HTTPException(409, str(exc)) from None
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(400, f"Invalid server run request: {exc}") from exc

    @api.get("/v1/server-runs/{run_id}")
    def get_server_run(
        run_id: str,
        operator: Authorized,
        include_proposals: bool = Query(default=True),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=500, ge=1, le=5000),
    ):
        if worker.server_runner is None:
            raise HTTPException(503, "Server-owned execution is not configured")
        try:
            return worker.server_runner.status(
                run_id, operator, include_proposals=include_proposals, offset=offset, limit=limit
            )
        except JobAccessError as exc:
            raise HTTPException(exc.status, str(exc)) from None

    @api.post("/v1/server-runs/{run_id}/cancel")
    def cancel_server_run(run_id: str, operator: Authorized):
        if worker.server_runner is None:
            raise HTTPException(503, "Server-owned execution is not configured")
        try:
            return worker.server_runner.cancel(run_id, operator)
        except JobAccessError as exc:
            raise HTTPException(exc.status, str(exc)) from None

    @api.post("/v1/server-runs/{run_id}/resume", status_code=202)
    def resume_server_run(run_id: str, operator: Authorized):
        if worker.server_runner is None:
            raise HTTPException(503, "Server-owned execution is not configured")
        try:
            return worker.server_runner.resume(run_id, operator, async_exec=True)
        except JobAccessError as exc:
            raise HTTPException(exc.status, str(exc)) from None

    return api


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config/approved_jobs.yaml")
    args = parser.parse_args()
    try:
        configured = load_registry(args.config)
        uvicorn.run(app(Worker(args.frames, args.journal, configured)), host="127.0.0.1", port=8913)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
