"""Small local evidence sinks for auditability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .contracts import Evidence


class EvidenceStore:
    def append(self, evidence: Evidence) -> None:
        raise NotImplementedError

    def list(self) -> list[Evidence]:
        raise NotImplementedError


class InMemoryEvidenceStore(EvidenceStore):
    def __init__(self) -> None:
        self._items: list[Evidence] = []

    def append(self, evidence: Evidence) -> None:
        self._items.append(evidence)

    def list(self) -> list[Evidence]:
        return list(self._items)


class JsonlEvidenceStore(EvidenceStore):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, evidence: Evidence) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(evidence.to_dict(), sort_keys=True) + "\n")

    def list(self) -> list[Evidence]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as handle:
            return [Evidence(**json.loads(line)) for line in handle if line.strip()]
