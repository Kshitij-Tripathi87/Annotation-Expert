"""Local JSON task persistence for resumable inspection and audit."""

from __future__ import annotations

import json
from pathlib import Path

from .contracts import TaskEnvelope


class JsonTaskStore:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, task: TaskEnvelope) -> Path:
        destination = self.directory / f"{task.task_id}.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(task.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(destination)
        return destination

    def get(self, task_id: str) -> TaskEnvelope:
        path = self.directory / f"{task_id}.json"
        return TaskEnvelope.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list(self) -> list[TaskEnvelope]:
        return [self.get(path.stem) for path in sorted(self.directory.glob("task-*.json"))]
