"""Routing: accept, reject or send to a human. Pure function of verdict and config."""
from __future__ import annotations

from .config import OrgConfig
from .types import Candidate


def route(c: Candidate, cfg: OrgConfig) -> None:
    spec = cfg.spec(c.label)
    accept_thr = spec.accept_conf if spec.accept_conf is not None else cfg.routing.accept_conf
    v = c.verdict
    if v is None:
        c.final_class, c.decision = c.label, "review"
        c.reasons.append("verifier_unavailable")
        return
    if v.cls == "none" or not v.is_whole_object:
        c.final_class = c.label
        if v.confidence >= cfg.routing.reject_conf:
            c.decision = "reject"
            c.reasons.append("verifier_rejected:" + (v.reason or "not a whole object"))
        else:
            c.decision = "review"
            c.reasons.append("verifier_unsure_object")
        return
    c.final_class = v.cls
    if v.cls != c.label:
        c.decision = "review"
        c.reasons.append(f"proposer_verifier_disagree:{c.label}->{v.cls}")
        return
    if any(r.startswith("source_label_disagreement") for r in c.reasons):
        c.decision = "review"
        return
    if v.confidence >= accept_thr:
        c.decision = "accept"
    else:
        c.decision = "review"
        c.reasons.append("low_confidence")
