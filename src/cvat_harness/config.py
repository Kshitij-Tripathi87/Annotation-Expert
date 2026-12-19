"""Per-organization configuration. Nothing here is hardcoded to a dataset or class list."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class ClassSpec:
    name: str
    prompt: str = ""
    min_score: float = 0.3
    min_area: int = 32
    max_area_frac: float = 0.9
    aspect_range: tuple[float, float] = (0.05, 20.0)
    confusable: list[str] = field(default_factory=list)
    accept_conf: Optional[float] = None       # per-class override of routing.accept_conf
    params: dict[str, Any] = field(default_factory=dict)   # backend-specific (e.g. stub_color)


@dataclass
class Routing:
    accept_conf: float = 0.8
    reject_conf: float = 0.85
    track_vote_margin: float = 0.6      # vote share needed to override a single-frame class


@dataclass
class Geometry:
    context_margin: float = 0.25
    nms_iou: float = 0.5
    link_iou: float = 0.3


@dataclass
class BackendSpec:
    backend: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrgConfig:
    org: str
    database_url: str
    classes: list[ClassSpec]
    proposers: list[BackendSpec]
    verifier: BackendSpec
    embedder: BackendSpec
    routing: Routing = field(default_factory=Routing)
    geometry: Geometry = field(default_factory=Geometry)
    cvat: BackendSpec = field(default_factory=lambda: BackendSpec("mock"))
    guideline_seeds: list[dict] = field(default_factory=list)
    mine_min_count: int = 3
    chunk_frames: int = 300               # long videos run as approve-able chunks of this size

    def class_names(self) -> list[str]:
        return [c.name for c in self.classes]

    def spec(self, name: str) -> ClassSpec:
        for c in self.classes:
            if c.name == name:
                return c
        raise KeyError(name)

    @classmethod
    def from_dict(cls, d: dict) -> "OrgConfig":
        classes = []
        for c in d["classes"]:
            c = dict(c)
            if "aspect_range" in c:
                c["aspect_range"] = tuple(c["aspect_range"])
            classes.append(ClassSpec(**c))
        return cls(
            org=d["org"], database_url=d["database_url"], classes=classes,
            proposers=[BackendSpec(**p) for p in d["proposers"]],
            verifier=BackendSpec(**d["verifier"]),
            embedder=BackendSpec(**d.get("embedder", {"backend": "color_hist"})),
            routing=Routing(**d.get("routing", {})),
            geometry=Geometry(**d.get("geometry", {})),
            cvat=BackendSpec(**d.get("cvat", {"backend": "mock"})),
            guideline_seeds=d.get("guideline_seeds", []),
            mine_min_count=d.get("mine_min_count", 3),
            chunk_frames=int(d.get("chunk_frames", 300)),
        )


def load_config(path: str | Path) -> OrgConfig:
    """Load an organization config using UTF-8 and fail with a useful path error."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"configuration file not found: {p}")
    with p.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"configuration root must be a YAML mapping: {p}")
    try:
        return OrgConfig.from_dict(data)
    except KeyError as exc:
        raise ValueError(f"configuration {p} is missing required key {exc.args[0]!r}") from exc
