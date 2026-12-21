"""Tests for local_core: Qwen3-VL vision brain, UIA/Win32 computer use, memory, supervisor, and loopback API."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cvat_harness.local_core.computer_use import (
    ActionResult,
    ComputerUseEngine,
    FocusLostError,
    _EXTENDED_VKS,
    _build_win32_input_types,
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


def test_win32_input_struct_abi_and_extended_vks():
    import ctypes
    import struct

    INPUT, _MI, _KI, _U = _build_win32_input_types()
    if struct.calcsize("P") == 8:
        assert ctypes.sizeof(INPUT) == 40
    # Extended navigation keys: PgUp/PgDn/End/Home/Left/Up/Right/Down/Insert/Delete
    for vk in (0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E):
        assert vk in _EXTENDED_VKS


def test_kill_switch_drains_queued_actions_mid_stream():
    import threading
    import time

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    comp = ComputerUseEngine(screen_grabber=lambda: img, dry_run=True)
    started = threading.Event()
    sentinels: list[str] = []
    out: list[ActionResult] = []

    def _slow() -> ActionResult:
        started.set()
        for _ in range(30):
            comp._check_abort()
            time.sleep(0.02)
        return ActionResult("slow", True, "ok", "finished", "reversible_ui")

    def _never(tag: str) -> ActionResult:
        sentinels.append(tag)
        return ActionResult(tag, True, "ok", "should not run", "reversible_ui")

    comp.enqueue_action("slow", _slow)
    comp.enqueue_action("q2", lambda: _never("q2"))
    comp.enqueue_action("q3", lambda: _never("q3"))

    th = threading.Thread(target=lambda: out.extend(comp.drain_queue()), daemon=True)
    th.start()
    assert started.wait(timeout=2.0)
    dropped = comp.abort()
    th.join(timeout=2.0)

    assert not th.is_alive()
    assert comp.is_aborted is True
    assert dropped == 2
    assert comp.dropped_queued_count == 2
    assert sentinels == []
    assert len(out) == 1 and out[0].status == "aborted"


def test_focus_lost_halts_queue_and_fails_closed_on_targeted_actions():
    import sys

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    comp = ComputerUseEngine(screen_grabber=lambda: img, dry_run=False)
    sentinels: list[str] = []

    def _raise_focus(_hwnd):
        raise FocusLostError("Foreground switched away")

    comp._check_target_hwnd = _raise_focus  # type: ignore[method-assign]

    # When running on win32, targeted actions must fail closed without sending input.
    if sys.platform == "win32":
        r_click = comp.click_at(10, 10, target_hwnd=12345)
        r_type = comp.type_text("hello", target_hwnd=12345)
        r_keys = comp.press_keys("ctrl+a", target_hwnd=12345)
        r_scroll = comp.scroll(-3, target_hwnd=12345)
        r_drag = comp.drag_box(1, 1, 20, 20, target_hwnd=12345)
        for r in (r_click, r_type, r_keys, r_scroll, r_drag):
            assert r.ok is False and r.status == "focus_lost"

    comp.enqueue_action(
        "first",
        lambda: ActionResult("type_text", False, "focus_lost", "lost", "reversible_ui"),
    )
    comp.enqueue_action(
        "second",
        lambda: (sentinels.append("second") or ActionResult("second", True, "ok", "bad", "reversible_ui")),
    )
    res = comp.drain_queue()
    assert len(res) == 1 and res[0].status == "focus_lost"
    assert sentinels == []
    assert comp.dropped_queued_count == 1

    # Raising FocusLostError directly inside a queued callable must also stop and drain.
    comp.reset_abort()
    comp.enqueue_action("boom", lambda: (_ for _ in ()).throw(FocusLostError("minimized")))
    comp.enqueue_action(
        "third",
        lambda: (sentinels.append("third") or ActionResult("third", True, "ok", "bad", "reversible_ui")),
    )
    res2 = comp.drain_queue()
    assert len(res2) == 1 and res2[0].status == "focus_lost"
    assert sentinels == []
    assert comp.dropped_queued_count == 1
