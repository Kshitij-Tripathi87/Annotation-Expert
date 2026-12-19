"""Client-side active CVAT context tracker with explicit provenance and invalidation."""
from __future__ import annotations

from dataclasses import dataclass

from ..server.contracts import ContextSource, SelectionBox


@dataclass
class DesktopContext:
    project_id: str | None = None
    cvat_host: str = "https://app.cvat.ai"
    task_id: int | None = None
    job_id: int | None = None
    frame: int | None = None
    frame_width: int | None = None
    frame_height: int | None = None
    source: ContextSource = ContextSource.SCREEN_UNCONFIRMED
    selection: SelectionBox | None = None

    def update(
        self,
        *,
        project_id: str | None = None,
        task_id: int | None = None,
        job_id: int | None = None,
        frame: int | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
        source: ContextSource | None = None,
    ) -> bool:
        """Update context; returns True and invalidates selection when task/job/frame changes."""
        changed = (
            (project_id is not None and project_id != self.project_id)
            or (task_id is not None and task_id != self.task_id)
            or (job_id is not None and job_id != self.job_id)
            or (frame is not None and frame != self.frame)
        )
        if project_id is not None:
            self.project_id = project_id
        if task_id is not None:
            self.task_id = task_id
        if job_id is not None:
            self.job_id = job_id
        if frame is not None:
            self.frame = frame
        if frame_width is not None:
            self.frame_width = frame_width
        if frame_height is not None:
            self.frame_height = frame_height
        if source is not None:
            self.source = source
        if changed:
            self.selection = None
        return changed

    def invalidate_selection(self) -> None:
        self.selection = None

    def format_line(self) -> str:
        bits = [
            f"task {self.task_id}" if self.task_id is not None else None,
            f"job {self.job_id}" if self.job_id is not None else None,
            f"frame {self.frame}" if self.frame is not None else None,
        ]
        summary = ", ".join(b for b in bits if b) or "unknown"
        return f"{summary} ({self.source.value})"
