from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

BOUNDARY = {"good", "loose", "tight", "wrong"}


@dataclass
class RawCandidate:
    """What a proposer returns. model_box is the model's own box (ignored downstream)."""
    mask: np.ndarray
    score: float
    label: str
    source: str
    model_box: Optional[tuple[int, int, int, int]] = None


@dataclass
class Verdict:
    cls: str
    is_whole_object: bool
    boundary_quality: str
    occluded: bool
    confidence: float
    reason: str = ""

    @classmethod
    def from_dict(cls, d: dict, allowed: list[str]) -> "Verdict":
        """Strict schema validation. Raises ValueError on anything malformed."""
        if not isinstance(d, dict):
            raise ValueError("verdict is not an object")
        c = d.get("class")
        if not isinstance(c, str) or (c != "none" and c not in allowed):
            raise ValueError(f"class {c!r} not allowed")
        if not isinstance(d.get("is_whole_object"), bool):
            raise ValueError("is_whole_object must be bool")
        if d.get("boundary_quality") not in BOUNDARY:
            raise ValueError("bad boundary_quality")
        if not isinstance(d.get("occluded", False), bool):
            raise ValueError("occluded must be bool")
        conf = d.get("confidence")
        if not isinstance(conf, (int, float)) or not 0.0 <= float(conf) <= 1.0:
            raise ValueError("confidence must be in [0,1]")
        return cls(c, d["is_whole_object"], d["boundary_quality"],
                   bool(d.get("occluded", False)), float(conf), str(d.get("reason", ""))[:500])

    def to_dict(self) -> dict:
        return {"class": self.cls, "is_whole_object": self.is_whole_object,
                "boundary_quality": self.boundary_quality, "occluded": self.occluded,
                "confidence": self.confidence, "reason": self.reason}


@dataclass
class VerifyRequest:
    crop: np.ndarray                 # object crop with context margin
    context: np.ndarray              # full frame
    mask_outline_context: np.ndarray # full frame with mask outlined
    candidate_class: str
    allowed_classes: list[str]
    guidelines: list[str]
    exemplars: list[dict]            # [{class, is_negative, crop(np)}]


@dataclass
class Candidate:
    mask: np.ndarray
    score: float
    label: str
    source: str
    box: tuple[int, int, int, int]               # tight box derived from the mask
    model_box: Optional[tuple[int, int, int, int]] = None
    sources: set = field(default_factory=set)
    verdict: Optional[Verdict] = None
    final_class: Optional[str] = None
    decision: str = "pending"                    # accept | reject | review
    reasons: list = field(default_factory=list)
    track_id: Optional[str] = None
    frame: int = 0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def summary(self) -> dict[str, Any]:
        return {"id": self.id, "frame": self.frame, "label": self.final_class or self.label,
                "proposed": self.label, "box": list(self.box), "score": round(self.score, 3),
                "decision": self.decision, "reasons": self.reasons, "track": self.track_id,
                "sources": sorted(self.sources),
                "verdict": self.verdict.to_dict() if self.verdict else None}
