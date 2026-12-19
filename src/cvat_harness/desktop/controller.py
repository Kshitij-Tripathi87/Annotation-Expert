"""HostedHudController wiring every native HUD control to the authenticated SaaS API.

Replaces the old connection-only stub in ``agent/app.py --server-url`` mode.
Zero local model execution and zero direct CVAT mutation calls.
"""
from __future__ import annotations

import uuid
from typing import Any

from PySide6.QtCore import QObject, Signal

from ..server.contracts import (
    ChunkApprovalRequest,
    ContextSource,
    RunCreateRequest,
    RunState,
)
from .api_client import ApiClientError, HostedApiClient
from .context import DesktopContext
from .selection import CalibratedCanvas, screen_rect_to_image_box


class HostedHudController(QObject):
    """Drives ``Hud`` and click-through ``Overlay`` strictly from hosted server state."""

    state_changed = Signal(str)
    level_changed = Signal(float)
    transcript_ready = Signal(str)
    voice_failed = Signal(str)
    ptt_press_signal = Signal()
    ptt_release_signal = Signal()

    def __init__(self, client: HostedApiClient, hud: Any, overlay: Any, voice: Any = None):
        super().__init__()
        self.client = client
        self.hud = hud
        self.overlay = overlay
        self.voice = voice
        self.ctx = DesktopContext()
        self.canvas: CalibratedCanvas | None = None
        self.active_run_id: str | None = None
        self.active_run: dict[str, Any] | None = None
        self.pending_chunk_index: int | None = None
        self._last_seq = 0

        # Thread-safe Qt signal hops for audio/hotkey background threads.
        self.level_changed.connect(lambda lvl: hud.set_recording(True, lvl) if hasattr(hud, "set_recording") else None)
        self.transcript_ready.connect(self._on_transcript_ready)
        self.voice_failed.connect(self._on_voice_error)
        self.ptt_press_signal.connect(self.on_ptt_press)
        self.ptt_release_signal.connect(self.on_ptt_release)

        # Wire every HUD signal to real hosted backend operations.
        hud.submitted.connect(lambda text: self.submit_command(text, input_source="typed"))
        hud.transcript_confirmed.connect(self.confirm_transcript)
        hud.chunk_answered.connect(self._on_chunk_decision)
        hud.stop_clicked.connect(self.stop_run)
        hud.undo_clicked.connect(self.undo_run)
        if hasattr(hud, "ptt_pressed"):
            hud.ptt_pressed.connect(self.on_ptt_press)
            hud.ptt_released.connect(self.on_ptt_release)
        if voice is not None and hasattr(voice, "on_level"):
            voice.on_level = self.level_changed.emit
        if voice is None and hasattr(hud, "btn_mic"):
            hud.btn_mic.setEnabled(False)
            hud.btn_mic.setToolTip("Voice not configured on this workstation")

    def connect(self) -> dict[str, Any]:
        """Authenticate against /v1/me and load actual authorized CVAT jobs from /v1/jobs."""
        try:
            identity = self.client.me()
            jobs_resp = self.client.list_jobs()
            jobs = jobs_resp.get("jobs", [])
            if jobs:
                first = jobs[0]
                self.ctx.update(
                    project_id=first["project_id"],
                    task_id=first["task_id"],
                    job_id=first["job_id"],
                    frame=first.get("frame_start", 0),
                    source=ContextSource.API_CONFIRMED,
                )
            elif jobs_resp.get("projects"):
                self.ctx.update(
                    project_id=jobs_resp["projects"][0]["project_id"],
                    source=ContextSource.USER_SELECTED,
                )
            self.hud.context.setText(f"{identity['organization_id']} · {self.ctx.format_line()}")
            self.hud.set_status("Ready. Select an object and describe the task.")
            return {"identity": identity, "jobs": jobs, "projects": jobs_resp.get("projects", [])}
        except ApiClientError as exc:
            self.hud.set_status(f"Connection denied (HTTP {exc.status_code}): {exc}")
            raise
        except Exception as exc:
            self.hud.set_status(f"Hosted backend unavailable: {exc}")
            raise

    def switch_context(self, *, project_id: str | None = None, task_id: int | None = None,
                       job_id: int | None = None, frame: int | None = None) -> bool:
        """Invalidate stale selections and pending chunk prompts on task/job/frame switch."""
        changed = self.ctx.update(
            project_id=project_id, task_id=task_id, job_id=job_id, frame=frame,
            source=ContextSource.USER_SELECTED,
        )
        if changed:
            if self.voice is not None and hasattr(self.voice, "cancel"):
                self.voice.cancel()
            self.active_run_id = None
            self.active_run = None
            self.pending_chunk_index = None
            self._last_seq = 0
            self.overlay.clear()
            self.hud.ask_box.hide()
            self.hud.show_undo_button(False)
            self.hud.context.setText(self.ctx.format_line())
            self.hud.set_status("Context changed; previous selection invalidated.")
        return changed

    def calibrate(self, canvas: CalibratedCanvas, image_width: int, image_height: int) -> None:
        self.canvas = canvas
        self.ctx.frame_width = image_width
        self.ctx.frame_height = image_height
        self.overlay.set_image_size(image_width, image_height)
        self.hud.set_status(f"Canvas calibrated ({canvas.width}×{canvas.height} → {image_width}×{image_height}).")

    def set_selection_from_screen(self, screen_box: tuple[int, int, int, int]) -> None:
        if self.canvas is None or not self.ctx.frame_width or not self.ctx.frame_height:
            raise ValueError("Calibrate the canvas before selecting an object")
        frame = int(self.ctx.frame or 0)
        sel = screen_rect_to_image_box(
            screen_box, self.canvas, self.ctx.frame_width, self.ctx.frame_height, frame
        )
        self.ctx.selection = sel
        self.hud.set_status(f"Selected box {sel.as_list()} on frame {frame}.")

    def submit_command(
        self,
        text: str,
        *,
        input_source: str = "typed",
        frame_start: int | None = None,
        frame_end: int | None = None,
        chunk_frames: int = 300,
    ) -> dict[str, Any]:
        if not self.ctx.project_id or not self.ctx.task_id or not self.ctx.job_id:
            self.hud.set_status("Open or select an authorized CVAT job before running.")
            raise ValueError("Missing active project/task/job context")
        f_start = int(self.ctx.frame if frame_start is None else frame_start)
        f_end = int(f_start if frame_end is None else frame_end)
        req = RunCreateRequest(
            project_id=self.ctx.project_id,
            task_id=self.ctx.task_id,
            job_id=self.ctx.job_id,
            frame_start=f_start,
            frame_end=f_end,
            command_text=text,
            input_source=input_source,  # type: ignore[arg-type]
            selection=self.ctx.selection,
            chunk_frames=chunk_frames,
            idempotency_key=f"hud-{uuid.uuid4().hex}",
            context_source=self.ctx.source,
        )
        try:
            run = self.client.create_run(req, auto_confirm=(input_source == "typed"))
        except ApiClientError as exc:
            self.hud.set_status(f"Request denied (HTTP {exc.status_code}): {exc}")
            raise
        self.active_run_id = run["run_id"]
        self.active_run = run
        self._last_seq = 0
        self._render_run_state(run)
        return run

    def confirm_transcript(self, corrected_text: str) -> dict[str, Any]:
        if not self.active_run_id:
            raise ValueError("No active run awaiting transcript confirmation")
        self.client.confirm_transcript(self.active_run_id, corrected_text)
        run = self.client.confirm_plan(self.active_run_id)
        self.active_run = run
        self._render_run_state(run)
        return run

    def sync_run(self) -> dict[str, Any]:
        """Refresh run status and replay new sequenced events into HUD & Overlay."""
        if not self.active_run_id:
            raise ValueError("No active run")
        events = self.client.list_events(self.active_run_id, after=self._last_seq)
        for ev in events:
            self._last_seq = max(self._last_seq, ev.sequence)
        run = self.client.get_run(self.active_run_id)
        self.active_run = run
        self._render_run_state(run)
        return run

    def _render_run_state(self, run: dict[str, Any]) -> None:
        status = str(run.get("status", ""))
        self.state_changed.emit(status)
        plan = run.get("plan") or {}
        if plan.get("steps"):
            self.hud.set_plan(plan["steps"])

        if status == RunState.TRANSCRIPT_REVIEW.value:
            self.hud.show_transcript_review(run.get("command_text", ""))
            return
        if status == RunState.QUEUED.value:
            self.hud.set_busy(True)
            self.hud.set_status("Queued on hosted service…")
            return
        if status == RunState.RUNNING.value:
            self.hud.set_busy(True)
            self.hud.set_status(f"Running · checkpoint frame {run.get('checkpoint_frame')}")
            return
        if status == RunState.CHUNK_REVIEW.value:
            self.hud.set_busy(False)
            pending = [c for c in run.get("chunks", []) if c.get("status") == "pending_review"]
            if pending:
                chunk = pending[0]
                self.pending_chunk_index = int(chunk["chunk_index"])
                self._draw_chunk_on_overlay(chunk)
                summary = chunk.get("summary", {})
                self.hud.show_chunk_ask(
                    {
                        "range": summary.get("range", [chunk["frame_start"], chunk["frame_end"]]),
                        "frames": summary.get("frames", 0),
                        "decisions": summary.get("decisions", {}),
                        "tracks": [
                            {"track_id": tid, "label": "part", "frames": 0, "mean_confidence": 0.0, "review": 0}
                            for tid in summary.get("track_ids", [])
                        ],
                    }
                )
                self.hud.set_status(
                    f"Chunk {self.pending_chunk_index} ready for review. Approve writes drafts; reject writes nothing."
                )
            return
        if status == RunState.COMPLETED.value:
            self.hud.set_busy(False)
            self.hud.show_undo_button(True)
            self.hud.set_status("Verified. Approved drafts read back from CVAT.")
            return
        if status == RunState.RECONCILIATION_REQUIRED.value:
            self.hud.set_busy(False)
            self.hud.set_status("Write outcome unknown. Reconciliation required; no automatic retry.")
            return
        if status == RunState.CANCELLED.value:
            self.hud.set_busy(False)
            self.hud.set_status("Run cancelled at safe boundary.")
            return
        if status == RunState.PARTIAL.value:
            self.hud.set_busy(False)
            self.hud.set_status("Finished partially (chunks rejected or unresolved).")
            return
        self.hud.set_status(f"Status: {status}")

    def _draw_chunk_on_overlay(self, chunk: dict[str, Any]) -> None:
        proposals = chunk.get("proposals", [])
        if not proposals:
            return
        last_frame = max(int(p["frame"]) for p in proposals)
        shapes = [
            {
                "label": p["label"],
                "box": p["box"],
                "decision": p["decision"],
                "track": p.get("track_id"),
                "confidence": p.get("score"),
            }
            for p in proposals
            if int(p["frame"]) == last_frame
        ]
        self.overlay.show_frame(last_frame, shapes, len(proposals), len(proposals))

    def _on_chunk_decision(self, decision: str) -> None:
        if decision == "stop":
            self.stop_run()
        elif decision == "approve":
            self.approve_current_chunk()
        elif decision == "reject":
            self.reject_current_chunk()

    def approve_current_chunk(self) -> dict[str, Any]:
        if not self.active_run_id or self.pending_chunk_index is None:
            raise ValueError("No chunk awaiting approval")
        run = self.client.get_run(self.active_run_id)
        chunk = next(c for c in run["chunks"] if int(c["chunk_index"]) == self.pending_chunk_index)
        req = ChunkApprovalRequest(
            payload_digest=chunk["payload_digest"],
            base_revision=chunk["base_revision"],
            nonce=f"hud-nonce-{uuid.uuid4().hex}",
        )
        res = self.client.approve_chunk(self.active_run_id, self.pending_chunk_index, req)
        self.pending_chunk_index = None
        receipt = res["write_receipt"]
        readback = res.get("readback")
        if receipt["state"] == "verified" and readback and readback["matched"]:
            self.hud.show_undo_button(True)
            self.hud.set_status(
                f"Write verified. {receipt['written_count']} draft annotations read back from CVAT."
            )
        else:
            self.hud.set_status(f"Write state: {receipt['state']} · {receipt.get('detail', '')}")
        self.active_run = res["run"]
        return res

    def reject_current_chunk(self, reason: str = "rejected_in_hud") -> dict[str, Any]:
        if not self.active_run_id or self.pending_chunk_index is None:
            raise ValueError("No chunk awaiting rejection")
        run = self.client.reject_chunk(self.active_run_id, self.pending_chunk_index, reason=reason)
        self.pending_chunk_index = None
        self.active_run = run
        self._render_run_state(run)
        self.hud.set_status("Chunk rejected; zero annotations written to CVAT.")
        return run

    def stop_run(self) -> dict[str, Any]:
        if self.voice is not None and hasattr(self.voice, "cancel"):
            self.voice.cancel()
        if hasattr(self.hud, "set_recording"):
            self.hud.set_recording(False, 0.0)
        if not self.active_run_id:
            return {}
        run = self.client.cancel_run(self.active_run_id)
        self.active_run = run
        self._render_run_state(run)
        return run

    def undo_run(self) -> dict[str, Any]:
        if not self.active_run_id:
            return {}
        receipt = self.client.undo_run(self.active_run_id)
        preserved = len(receipt.get("preserved_human_edited_ids", []))
        deleted = len(receipt.get("deleted_ids", []))
        self.hud.set_status(
            f"Undo complete. Deleted {deleted}; {preserved} human-modified annotations were preserved."
        )
        return receipt

    def on_ptt_press(self) -> None:
        if self.voice is None:
            self.hud.set_status("Push-to-talk unavailable (voice not configured).")
            return
        try:
            self.voice.start()
            if hasattr(self.hud, "set_recording"):
                self.hud.set_recording(True, 0.0)
            self.hud.set_status("Recording… release to transcribe locally.")
        except Exception as exc:
            if hasattr(self.hud, "set_recording"):
                self.hud.set_recording(False, 0.0)
            self.hud.set_status(f"Microphone error: {exc}")

    def on_ptt_release(self) -> None:
        if self.voice is None:
            return
        if hasattr(self.hud, "set_recording"):
            self.hud.set_recording(False, 0.0)
        try:
            audio = self.voice.stop()
        except Exception as exc:
            self.hud.set_status(f"Microphone stop error: {exc}")
            return
        self.hud.set_status("Transcribing locally…")
        if hasattr(self.voice, "transcribe_async"):
            self.voice.transcribe_async(
                audio,
                on_done=self.transcript_ready.emit,
                on_error=lambda exc: self.voice_failed.emit(str(exc)),
            )
        else:
            try:
                text = self.voice.transcribe(audio)
                self._on_transcript_ready(text)
            except Exception as exc:
                self._on_voice_error(str(exc))

    def _on_transcript_ready(self, text: str) -> None:
        if not text or not text.strip():
            self.hud.set_status("No speech detected. Try again or type your command.")
            return
        cleaned = text.strip()
        # Show editable transcript for explicit confirmation BEFORE executing!
        self.hud.show_transcript_review(cleaned)
        if self.active_run_id is None and self.ctx.project_id and self.ctx.task_id and self.ctx.job_id:
            try:
                self.submit_command(cleaned, input_source="voice_confirmed")
            except Exception:
                pass

    def _on_voice_error(self, message: str) -> None:
        if hasattr(self.hud, "set_recording"):
            self.hud.set_recording(False, 0.0)
        self.hud.set_status(f"Voice error: {message}")

    def apply_user_settings(self, user_settings: Any) -> None:
        """Apply updated preferences from SettingsDialog live without restart."""
        self.hud.corner = user_settings.window.corner
        self.hud.setFixedWidth(int(user_settings.window.width))
        self.hud.setWindowOpacity(float(user_settings.window.opacity))
        self.hud.place()
        self.hud.set_status("Settings saved.")
