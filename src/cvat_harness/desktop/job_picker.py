"""Approved-job resolution and token-bound per-user selection invalidation.

Adapted from sentinel-hud.patch into Project-Vision-Harness's desktop layer.
Selecting a different job replaces the user's selection token so any stale run
started under the previous token fails ``check()`` immediately.
"""
from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field


class StaleSelectionError(RuntimeError):
    """Raised when a run's job-selection token was replaced or cleared."""


@dataclass(frozen=True)
class PickableJob:
    job_id: int
    task_id: int
    project_id: str
    label: str
    start_frame: int = 0
    stop_frame: int | None = None
    users: tuple[str, ...] = ()  # empty = all authorized users


@dataclass(frozen=True)
class BoundSelection:
    user: str
    job: PickableJob
    start_frame: int
    token: str = field(default_factory=lambda: secrets.token_hex(8))


_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}


def pick_job(text: str, jobs: list[PickableJob]) -> PickableJob | None:
    """Resolve 'job 101', 'the second one', '2', or a unique label fragment to one job."""
    low = text.lower().strip()
    if not low:
        return None
    m = re.search(r"\bjob\s*#?\s*(\d+)\b", low)
    if m:
        target = int(m.group(1))
        return next((j for j in jobs if j.job_id == target), None)
    for word, idx in _ORDINALS.items():
        if re.search(rf"\b{word}\b", low) and idx <= len(jobs):
            return jobs[idx - 1]
    m = re.fullmatch(r"\W*(?:number\s*)?(\d+)\W*", low)
    if m and 1 <= int(m.group(1)) <= len(jobs):
        return jobs[int(m.group(1)) - 1]
    hits = [j for j in jobs if j.label.lower() in low or low in j.label.lower()]
    return hits[0] if len(hits) == 1 else None


class SelectionBinder:
    """Tracks per-user job selections and rejects stale tokens after switching."""

    def __init__(self, jobs: list[PickableJob]):
        self.jobs = list(jobs)
        self._current: dict[str, BoundSelection] = {}

    def visible(self, user: str) -> list[PickableJob]:
        return [j for j in self.jobs if not j.users or user in j.users]

    def select(self, user: str, job_id: int, start_frame: int | None = None) -> BoundSelection:
        job = next((j for j in self.visible(user) if j.job_id == job_id), None)
        if job is None:
            raise PermissionError(f"Job {job_id} is not approved for {user}")
        start = job.start_frame if start_frame is None else int(start_frame)
        if start < job.start_frame or (job.stop_frame is not None and start > job.stop_frame):
            raise ValueError(f"Frame {start} is outside job {job_id}")
        sel = BoundSelection(user=user, job=job, start_frame=start)
        self._current[user] = sel
        return sel

    def current(self, user: str) -> BoundSelection | None:
        return self._current.get(user)

    def clear(self, user: str) -> None:
        self._current.pop(user, None)

    def check(self, user: str, token: str) -> BoundSelection:
        cur = self._current.get(user)
        if cur is None or not secrets.compare_digest(cur.token, token):
            raise StaleSelectionError("The selected job changed; start again.")
        return cur
