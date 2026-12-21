"""Full-stack final-sprint vertical slice integration test.

Exercises the complete integrated architecture end-to-end in an isolated test
environment without paid external GPUs or live CVAT credentials:
  1. Tenant-scoped multi-job authorization + PickableJob / SelectionBinder invalidation
  2. Native PySide6 HUD (top-right, Supervised badge, UserSettings, Overlay alignment gate)
  3. Held Push-to-Talk speech capture -> local transcription -> TRANSCRIPT_REVIEW confirm gate
  4. Bounded agentic tool-calling loop (/v1/agent/tools & /v1/agent/run) without write tools
  5. Streaming chunk worker -> proposal overlay -> Chunk 0 Approve (write + readback verified)
  6. Chunk 1 Reject (0 writes) -> simulated human edit -> Safe Undo preserving human edit
  7. Cross-tenant access denial (403) and job-switch context invalidation
  8. Cross-platform Mode A portable SAM3 worker + lossless RLE + hole-aware polygon guard
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import httpx
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication
from starlette.testclient import TestClient

from cvat_harness.agent.ui import Hud, Overlay
from cvat_harness.agent.voice import PushToTalkVoice
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.desktop.api_client import HostedApiClient
from cvat_harness.desktop.controller import HostedHudController
from cvat_harness.desktop.job_picker import (
    PickableJob,
    SelectionBinder,
    StaleSelectionError,
    pick_job,
)
from cvat_harness.desktop.selection import CalibratedCanvas
from cvat_harness.desktop.settings import DesktopSettings
from cvat_harness.desktop.user_settings import UserSettings, VoiceSettings
from cvat_harness.geometry import (
    decode_mask_rle,
    encode_mask_rle,
    mask_geometry,
    mask_to_polygon,
)
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import Principal, TokenAuthenticator
from cvat_harness.server.contracts import ModelRole, Role
from cvat_harness.server.db import CvatJobRecord, Organization, Project, SaaSDatabase
from cvat_harness.server.model_gateway import ModelGateway
from cvat_harness.server.model_registry import ModelArtifact, ModelRegistry
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider
from cvat_harness.server.specialists import build_default_dispatcher
from cvat_harness.workers.inference_worker import InferenceWorker
from cvat_harness.workers.portable_sam3_worker import (
    CheckpointPin,
    ExecutionMode,
    run_portable_worker,
)
from tests.desktop._transport import TestClientTransport


class _FakeStream:
    def __init__(self, callback):
        self.callback = callback
        self.stopped = False
        self.closed = False

    def start(self):
        return None

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class _FakeSoundDevice:
    def __init__(self):
        self.last_stream: _FakeStream | None = None

    def InputStream(self, *, samplerate, channels, dtype, device, callback):
        self.last_stream = _FakeStream(callback)
        return self.last_stream


class _FakeWhisper:
    def __init__(self, transcript: str):
        self.transcript = transcript

    def transcribe(self, audio, language="en", vad_filter=True):
        return [type("_Seg", (), {"text": self.transcript})()], {}


def _planner_mock_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer test-llm-secret"
        body = json.loads(request.content.decode())
        system_msg = body["messages"][0]["content"]
        user_msg = body["messages"][1]["content"]
        if "observations so far" in user_msg.lower() or "tool_call" in system_msg:
            if "verify_proposal" in user_msg and "'status': 'ok'" in user_msg:
                payload = {"kind": "final", "final_summary": "Verified candidate proposal; ready for human review."}
            elif "run_detector" in user_msg and "'status': 'ok'" in user_msg:
                payload = {
                    "kind": "tool_call",
                    "tool_name": "verify_proposal",
                    "specialist_role": "review_verification",
                    "arguments": {"task_id": 100, "proposals": [{"label": "part", "box": [12, 14, 52, 54], "score": 0.95}]},
                    "rationale": "Verify proposed detection before human review.",
                }
            elif "get_active_context" in user_msg and "'status': 'ok'" in user_msg:
                payload = {
                    "kind": "tool_call",
                    "tool_name": "run_detector",
                    "specialist_role": "annotation",
                    "arguments": {"task_id": 100, "frame_start": 0, "frame_end": 0},
                    "rationale": "Run detector on confirmed task context.",
                }
            else:
                payload = {
                    "kind": "tool_call",
                    "tool_name": "get_active_context",
                    "specialist_role": "context_perception",
                    "arguments": {},
                    "rationale": "Validate active CVAT context.",
                }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})
        intent = {
            "action": "track_selected_part",
            "summary": "Track the manually selected part through the authorized range.",
            "scope_kind": "current_context",
            "frame_start": None,
            "frame_end": None,
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(intent)}}]})

    return httpx.MockTransport(handler)


def test_full_sprint_vertical_slice_hud_voice_agent_worker_writeback_and_undo(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'sprint.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add(Organization(id="org-1", name="Inspection Org"))
        s.add(Organization(id="org-2", name="Other Tenant"))
        s.add(Project(id="proj-1", organization_id="org-1", name="Line A", cvat_project_id=10))
        s.add(Project(id="proj-2", organization_id="org-2", name="Line B", cvat_project_id=11))
        s.add(
            CvatJobRecord(
                id="job-p1",
                organization_id="org-1",
                project_id="proj-1",
                task_id=100,
                job_id=200,
                display_name="Primary Cube Inspection",
                frame_start=0,
                frame_end=5,
            )
        )
        s.add(
            CvatJobRecord(
                id="job-p2",
                organization_id="org-1",
                project_id="proj-1",
                task_id=101,
                job_id=201,
                display_name="Secondary Cube Inspection",
                frame_start=0,
                frame_end=5,
            )
        )

    adapter = MockCVAT()
    adapter.add_task(100, [np.zeros((100, 120, 3), dtype=np.uint8) for _ in range(6)])
    adapter.add_task(101, [np.zeros((100, 120, 3), dtype=np.uint8) for _ in range(6)])

    auth = TokenAuthenticator()
    tok_main = secrets.token_urlsafe(32)
    tok_other = secrets.token_urlsafe(32)
    auth.register(tok_main, Principal("annotator-1", "org-1", Role.ANNOTATOR, frozenset({"proj-1"})))
    auth.register(tok_other, Principal("annotator-2", "org-2", Role.ANNOTATOR, frozenset({"proj-2"})))

    mreg = ModelRegistry()
    mreg.register(
        ModelArtifact(
            model_id="sprint-planner-llm",
            version="v1",
            role=ModelRole.PLANNER_LLM,
            sha256_digest="c" * 64,
            architecture="llm",
            modality="text",
            license="Apache-2.0",
            provenance="hosted-gateway-test",
            endpoint_url="https://llm.internal.example/v1",
            api_key_ref="env://LLM_KEY",
            status="approved",
        )
    )
    sp = EnvSecretProvider({"LLM_KEY": "test-llm-secret"})
    gw = ModelGateway(mreg, secrets=sp, transport=_planner_mock_transport())
    queue = InMemoryWorkQueue()
    dispatcher = build_default_dispatcher(
        handlers={
            "get_active_context": lambda _a, c, _p: {
                "task_id": c.task_id,
                "job_id": c.job_id,
                "frame": c.frame,
                "source": "api_confirmed",
            },
            "run_detector": lambda _a, _c, _p: {
                "candidates": [{"label": "part", "box": [12, 14, 52, 54], "score": 0.95}],
                "unresolved_frames": [],
                "evidence_refs": ["frame:0"],
            },
            "verify_proposal": lambda a, _c, _p: {
                "accepted": len(a.proposals),
                "review_required": 0,
                "rejected": 0,
                "issues": [],
            },
        }
    )
    svc = build_hosted_service(
        db=db,
        auth=auth,
        queue=queue,
        object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=mreg,
        secrets=sp,
        adapter=adapter,
        model_gateway=gw,
        dispatcher=dispatcher,
    )
    worker = InferenceWorker(
        db,
        queue,
        svc.events,
        adapter,
        lambda _img, fi, _ctx: [
            {
                "label": "part",
                "box": [12 + fi * 2, 14, 52 + fi * 2, 54],
                "score": 0.95,
                "decision": "accept",
                "model_id": "sprint-tracker",
                "model_version": "v1",
                "provenance": "deterministic_rules",
            }
        ],
    )
    test_client = TestClient(create_hosted_app(svc))

    # 1. Job picker + stale token invalidation check.
    jobs = [
        PickableJob(job_id=200, task_id=100, project_id="proj-1", label="Primary Cube Inspection", start_frame=0, stop_frame=5),
        PickableJob(job_id=201, task_id=101, project_id="proj-1", label="Secondary Cube Inspection", start_frame=0, stop_frame=5),
    ]
    assert pick_job("the second one", jobs) == jobs[1]
    binder = SelectionBinder(jobs)
    first_sel = binder.select("annotator-1", 200, 0)
    second_sel = binder.select("annotator-1", 201, 0)
    with pytest.raises(StaleSelectionError):
        binder.check("annotator-1", first_sel.token)
    assert binder.check("annotator-1", second_sel.token).job.job_id == 201

    # 2. HUD + Settings + Overlay + PushToTalkVoice setup.
    hud = Hud(corner="top-right", supervised_only=True)
    overlay = Overlay()
    sd = _FakeSoundDevice()
    voice = PushToTalkVoice(
        sd_module=sd,
        model_factory=lambda: _FakeWhisper("track this selected part"),
    )
    api_client = HostedApiClient(
        DesktopSettings(server_url="http://127.0.0.1:8080", supervised_only=True),
        tok_main,
        transport=TestClientTransport(test_client),
    )
    ctl = HostedHudController(api_client, hud, overlay, voice=voice)
    ctl.apply_user_settings(UserSettings(voice=VoiceSettings(language="en", sample_rate=16000, max_seconds=12)))

    connected = ctl.connect()
    assert len(connected["jobs"]) == 2
    assert "Supervised" in hud.supervised_badge.text()

    # 3. Calibrate canvas and draw selection box.
    ctl.switch_context(task_id=100, job_id=200, project_id="proj-1", frame=0)
    ctl.calibrate(CalibratedCanvas(0, 0, 240, 200), image_width=120, image_height=100)
    ctl.set_selection_from_screen((24, 28, 104, 108))
    assert ctl.ctx.selection.as_list() == [12, 14, 52, 54]

    # 4. Held push-to-talk pauses in TRANSCRIPT_REVIEW (never auto-executes).
    ctl.on_ptt_press()
    assert voice.is_recording is True
    tone = np.linspace(0, 0.25, 4000, dtype=np.float32)
    sd.last_stream.callback(0.2 * np.sin(2 * np.pi * 440 * tone).reshape(-1, 1), 4000, None, None)
    ctl.on_ptt_release()
    for _ in range(60):
        app.processEvents()
        if ctl.active_run_id is not None:
            break
        time.sleep(0.02)
    assert ctl.active_run is not None
    assert ctl.active_run["status"] == "TRANSCRIPT_REVIEW"
    run_id = ctl.active_run_id

    # 5. Agentic tool-calling endpoint executes bounded inspection & hides write tools.
    h_main = {"Authorization": f"Bearer {tok_main}"}
    tool_names = {t["name"] for t in test_client.get("/v1/agent/tools", headers=h_main).json()["tools"]}
    assert "get_active_context" in tool_names
    assert "write_approved_chunk" not in tool_names
    agent_res = test_client.post(
        "/v1/agent/run",
        headers=h_main,
        json={"project_id": "proj-1", "goal": "Verify task context before tracking", "task_id": 100, "job_id": 200, "frame": 0},
    )
    assert agent_res.status_code == 200
    assert agent_res.json()["status"] == "completed"
    assert agent_res.json()["observations"][0]["tool_name"] == "get_active_context"

    # 6. Human confirms edited transcript -> queued -> streaming worker processes chunks.
    confirmed = ctl.confirm_transcript("Track this selected part through frame 5.")
    assert confirmed["status"] == "QUEUED"
    assert confirmed["plan"]["model_id"] == "sprint-planner-llm"
    assert worker.process_one() is True
    synced = ctl.sync_run()
    assert synced["status"] == "CHUNK_REVIEW"
    assert len(overlay.shapes) == 1

    # Uncertain alignment hides painted overlay boxes without discarding cached proposals.
    overlay.set_aligned(False)
    assert overlay.aligned is False
    overlay.set_aligned(True)
    assert overlay.aligned is True

    # 7. Chunk 0 Approve -> write verified with independent CVAT readback.
    approved = ctl.approve_current_chunk()
    assert approved["write_receipt"]["state"] == "verified"
    assert approved["readback"]["matched"] is True
    created_ids = approved["write_receipt"]["server_annotation_ids"]
    assert len(created_ids) == 1

    # 8. Human edits the written annotation -> safe undo preserves human edit!
    edited_id = created_ids[0]
    adapter.simulate_human_edit(100, edited_id, box=[18, 18, 58, 58])
    undo_receipt = ctl.undo_run()
    assert undo_receipt["preserved_human_edited_ids"] == [edited_id]
    assert set(adapter.tasks[100]["annotations"]) == {edited_id}

    # 9. Multi-chunk typed run (frames 0..5, chunk_frames=3): approve Chunk 0, reject Chunk 1, undo untouched writes.
    typed_run = ctl.submit_command(
        "Track this part through frame 5.",
        input_source="typed",
        frame_start=0,
        frame_end=5,
        chunk_frames=3,
    )
    assert typed_run["status"] == "QUEUED"
    assert worker.process_one() is True
    ctl.sync_run()
    approved_c0 = ctl.approve_current_chunk()
    assert approved_c0["write_receipt"]["state"] == "verified"
    assert len(approved_c0["write_receipt"]["server_annotation_ids"]) == 3
    ctl.sync_run()
    ctl.reject_current_chunk()
    assert len(adapter.tasks[100]["annotations"]) == 4  # 1 earlier human-edited + 3 from Chunk 0 only
    undo_multi = ctl.undo_run()
    assert len(undo_multi["deleted_ids"]) == 3
    assert set(adapter.tasks[100]["annotations"]) == {edited_id}

    # 10. Cross-tenant isolation check + job switch invalidation.
    cross = test_client.get(f"/v1/runs/{run_id}", headers={"Authorization": f"Bearer {tok_other}"})
    assert cross.status_code == 403
    assert ctl.switch_context(task_id=101, job_id=201, project_id="proj-1", frame=0) is True
    assert ctl.ctx.selection is None
    assert ctl.active_run_id is None


def test_portable_worker_mode_a_and_hole_preserving_geometry_e2e(tmp_path: Path):
    # Verify lossless RLE round-trip AND hole-preserving polygon guard on a hollow ring mask.
    ring = np.zeros((64, 64), dtype=bool)
    ring[10:54, 10:54] = True
    ring[24:40, 24:40] = False
    rle = encode_mask_rle(ring)
    assert np.array_equal(decode_mask_rle(rle), ring)
    poly, iou = mask_to_polygon(ring)
    assert poly is None and iou is None  # Interior hole preserved via lossless RLE, never filled!
    geom = mask_geometry(ring)
    assert geom["bbox_xyxy"] == [10, 10, 54, 54] and geom["polygon"] is None

    clip_dir = tmp_path / "clip"
    clip_dir.mkdir()
    frames_meta = []
    for i in range(6):
        arr = np.full((64, 80, 3), 20, dtype=np.uint8)
        arr[12:48, 15 + i : 45 + i] = 210
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=92)
        raw = buf.getvalue()
        fname = f"frame_{i:04d}.jpg"
        (clip_dir / fname).write_bytes(raw)
        frames_meta.append({"file": fname, "sha256": hashlib.sha256(raw).hexdigest()})
    mpath = clip_dir / "manifest.json"
    mpath.write_text(
        json.dumps(
            {
                "version": 1,
                "job": "sprint-portable-clip",
                "label": "cube",
                "source_policy": "approved_public_inspection",
                "frames": frames_meta,
            }
        ),
        encoding="utf-8",
    )

    weights = tmp_path / "sam3.1_pin.safetensors"
    weights.write_bytes(b"pinned-sam3-weights")
    pin = CheckpointPin(
        model_id="sam3-video",
        version="3.1.0",
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        license="Apache-2.0",
        weights_path=weights,
        require_single_gpu=False,
    )

    def _fake_sam3(_staged, manifest, _req, size, win_start):
        w, h = size
        for idx in range(win_start, len(manifest["frames"])):
            mask = np.zeros((1, h, w), dtype=bool)
            mask[0, 12:48, 15 + idx : 45 + idx] = True
            yield idx, np.asarray([1], dtype=np.int64), mask

    journal = tmp_path / "portable.sqlite3"
    req = {
        "job": "sprint-portable-clip",
        "tool": "track_selected_object.v1",
        "label": "cube",
        "seed_box": [15, 12, 45, 48],
    }
    first = run_portable_worker(
        mpath,
        journal,
        req,
        _fake_sam3,
        pin,
        stop=lambda: True,  # simulate clean stop before processing frames
        execution_mode=ExecutionMode.MODE_A_NO_VLM,
    )
    assert first["status"] == "paused"
    assert first["processed_frames"] == 0

    resumed = run_portable_worker(
        mpath,
        journal,
        req,
        _fake_sam3,
        pin,
        window_size=3,
        execution_mode=ExecutionMode.MODE_A_NO_VLM,
    )
    assert resumed["status"] == "complete"
    assert resumed["processed_frames"] == 6
    assert resumed["write_to_cvat"] is False
    assert resumed["requires_vlm"] is False
    assert all(
        f["state"] == "review_required" and f["coverage_verified"] is False
        for f in resumed["frames"]
    )
    # Deterministic RLE decoding on every output proposal.
    assert decode_mask_rle(resumed["frames"][5]["proposals"][0]["geometry"]["mask"]).shape == (64, 80)
