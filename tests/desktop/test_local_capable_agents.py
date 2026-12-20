"""Tests for local_core: Qwen3-VL vision brain, UIA/Win32 computer use, memory, supervisor, and loopback API."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cvat_harness.local_core.computer_use import (
    ComputerUseEngine,
    classify_action_risk,
    compute_change_score,
)
from cvat_harness.local_core.local_api import build_local_api_router
from cvat_harness.local_core.memory_store import LocalMemoryStore
from cvat_harness.local_core.runtime_manager import LlamaServerManager
from cvat_harness.local_core.supervisor import LocalCapableSupervisor
from cvat_harness.local_core.vision_brain import (
    LocalBrainUnavailableError,
    LocalVisionBrain,
    extract_json_object,
)


def test_risk_classification_and_safety_guards():
    assert classify_action_risk("describe_screen") == "read_only"
    assert classify_action_risk("list_windows") == "read_only"
    assert classify_action_risk("inspect_ui_tree") == "read_only"
    assert classify_action_risk("launch_app", {"app_name": "notepad"}) == "reversible_ui"
    assert classify_action_risk("launch_app", {"app_name": "powershell"}) == "blocked"
    assert classify_action_risk("type_text", {"text": "hello world"}, active_window_title="Untitled - Notepad") == "reversible_ui"
    assert classify_action_risk("type_text", {"text": "dir"}, active_window_title="Windows PowerShell") == "sensitive_side_effect"
    assert classify_action_risk("type_text", {"text": "SARVAM_API_KEY=abc"}) == "blocked"
    assert classify_action_risk("click_element", {}, active_window_title="Brave", target_element_name="Delete item") == "sensitive_side_effect"
    assert classify_action_risk("click_element", {}, active_window_title="CVAT Task 101", target_element_name="Save") == "sensitive_side_effect"


def test_extract_json_handles_qwen_think_and_fences():
    raw = '<think>let me look</think>\n```json\n{"kind":"tool_call","tool_name":"list_windows","arguments":{},"spoken_reply":"Checking open windows."}\n```'
    obj = extract_json_object(raw)
    assert obj["kind"] == "tool_call"
    assert obj["tool_name"] == "list_windows"


def test_vision_brain_blocks_non_loopback_and_change_score():
    img = np.zeros((40, 60, 3), dtype=np.uint8)
    brain = LocalVisionBrain("https://remote.example.com/v1", allow_remote=False)
    try:
        brain.decide(goal="Look", screenshot_rgb=img, active_window="Test")
    except LocalBrainUnavailableError as exc:
        assert "Blocked non-loopback" in str(exc)
    else:
        raise AssertionError("Expected LocalBrainUnavailableError")

    a = np.zeros((80, 80, 3), dtype=np.uint8)
    b = a.copy()
    assert compute_change_score(a, b) == 0.0
    b[20:60, 20:60] = 255
    assert compute_change_score(a, b) > 0.2


def test_supervisor_multistep_tool_loop_confirm_gate_and_memory(tmp_path: Path):
    calls = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        step = len(calls)
        if step == 1:
            dec = {
                "kind": "tool_call",
                "tool_name": "launch_app",
                "arguments": {"app_name": "notepad"},
                "rationale": "Open Notepad first.",
                "spoken_reply": "Opening Notepad.",
            }
        elif step == 2:
            dec = {
                "kind": "tool_call",
                "tool_name": "type_text",
                "arguments": {"text": "dir"},
                "rationale": "Risky terminal input test.",
                "spoken_reply": "Hold on, confirm typing into PowerShell.",
            }
        else:
            dec = {
                "kind": "final",
                "tool_name": None,
                "arguments": {},
                "rationale": "Confirmed and done.",
                "spoken_reply": "All set — I typed that after your okay.",
            }
        return httpx.Response(200, json={"model": "qwen3-vl-4b", "choices": [{"message": {"content": json.dumps(dec)}}]})

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    brain = LocalVisionBrain("http://127.0.0.1:8080/v1", transport=httpx.MockTransport(_handler))
    computer = ComputerUseEngine(screen_grabber=lambda: img, dry_run=True)
    # Pretend active window is PowerShell on step 2 so risk check triggers sensitive_side_effect.
    computer.active_window_title = lambda: "Windows PowerShell"  # type: ignore[method-assign]
    mem = LocalMemoryStore(tmp_path / "mem.db")
    sup = LocalCapableSupervisor(brain, computer, mem)

    trace = sup.run_goal("Open Notepad and type dir", session_id="s1", max_steps=5)
    assert trace.status == "awaiting_confirmation"
    assert trace.pending_confirmation is not None
    assert trace.pending_confirmation["tool_name"] == "type_text"
    assert len(mem.list_receipts()) == 1  # launch_app recorded

    # Resume after explicit human confirmation -> completes cleanly.
    trace2 = sup.run_goal(
        "Open Notepad and type dir",
        session_id="s1",
        max_steps=5,
        confirmed_pending=trace.pending_confirmation,
    )
    assert trace2.status == "completed"
    assert "after your okay" in trace2.spoken_reply
    assert len(mem.list_receipts()) == 2
    assert len(mem.recent_turns("s1")) >= 2
    mem.close()


def test_local_api_routes_and_kill_switch(tmp_path: Path):
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen3-vl-4b",
                "choices": [{"message": {"content": json.dumps({"kind": "final", "spoken_reply": "I see a desktop."})}}],
            },
        )

    img = np.zeros((48, 64, 3), dtype=np.uint8)
    mem = LocalMemoryStore(tmp_path / "api_mem.db")
    comp = ComputerUseEngine(screen_grabber=lambda: img, dry_run=True)
    brain = LocalVisionBrain("http://127.0.0.1:8080/v1", transport=httpx.MockTransport(_handler))
    sup = LocalCapableSupervisor(brain, comp, mem)
    rt = LlamaServerManager(model_dir=tmp_path / "missing")

    app = FastAPI()
    app.include_router(build_local_api_router(rt, sup))
    tc = TestClient(app)

    st = tc.get("/local/runtime/status")
    assert st.status_code == 200 and st.json()["model_present"] is False

    run = tc.post("/local/agent/run", json={"goal": "What is on screen?"})
    assert run.status_code == 200 and run.json()["status"] == "completed"
    assert run.json()["spoken_reply"] == "I see a desktop."

    ab = tc.post("/local/agent/abort")
    assert ab.status_code == 200 and ab.json()["aborted"] is True
    assert comp.is_aborted is True
    mem.close()
