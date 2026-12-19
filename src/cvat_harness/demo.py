"""End-to-end demo on synthetic data: baseline vs harness, gate, human review, learning."""
from __future__ import annotations

import os
import sys
from importlib.resources import files

from .backends.base import build_proposers
from .config import load_config
from .cvat_adapter import MockCVAT
from .demo_data import make_scene
from .evaluation import evaluate, gate, shapes_from_candidates
from .geometry import box_from_mask
from .pipeline import Harness
from .storage import Store


def default_config_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    bundled = files("cvat_harness").joinpath("defaults", "example_org.yaml")
    for p in (os.path.join(here, "..", "..", "configs", "example_org.yaml"),
              "configs/example_org.yaml", str(bundled)):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("configs/example_org.yaml")


def default_agent_config_path() -> str:
    """Locate the agent defaults in a checkout or an installed wheel."""
    here = os.path.dirname(os.path.abspath(__file__))
    bundled = files("cvat_harness").joinpath("defaults", "agent.yaml")
    for p in (os.path.join(here, "..", "..", "configs", "agent.yaml"),
              "configs/agent.yaml", str(bundled)):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("configs/agent.yaml")


def baseline_shapes(cfg, frames):
    """What the raw model gives you: its own boxes, its own labels, no cleaning, no verification."""
    out = {}
    for fi, im in enumerate(frames):
        shapes = []
        for p in build_proposers(cfg):
            for r in p.propose(im, fi):
                if r.label in cfg.class_names() and r.score >= cfg.spec(r.label).min_score:
                    shapes.append({"label": r.label, "mask": r.mask, "box": r.model_box})
        out[fi] = shapes
    return out


def fmt(m):
    keys = ["precision", "recall", "mean_mask_iou", "class_accuracy", "box_tightness", "auto_accept_precision"]
    return "  ".join(f"{k}={m[k]:.2f}" for k in keys if k in m)


def run_demo(config_path: str | None = None, quiet: bool = False) -> dict:
    say = (lambda *a: None) if quiet else print
    cfg = load_config(config_path or default_config_path())
    harness = Harness(cfg, Store(cfg.database_url))
    adapter = MockCVAT()
    frames, gold = make_scene(seed=3, n_frames=10)
    adapter.add_task(1, frames, gold=gold)

    base = evaluate(baseline_shapes(cfg, frames), gold)
    say("BASELINE (raw model output)      ", fmt(base))

    out = harness.run_task(adapter, 1)
    after = evaluate(shapes_from_candidates(out["results"]), gold)
    say("HARNESS  (clean+verify+route)    ", fmt(after))
    g = gate(after, base)
    say(f"GATE: {'PASS' if g.passed else 'FAIL'}  regressions={g.regressions}")
    say("run metrics:", {k: out["metrics"][k] for k in ("decisions", "review_rate", "auto_accept_rate")})

    # a human fixes the review queue (simulated: replaces shapes with the gold annotation)
    for fi in range(len(frames)):
        adapter.human_edit(1, fi, [{"label": s["label"], "mask": s["mask"]} for s in gold[fi]])
    learn = harness.ingest_corrections(adapter, 1, annotator="demo_annotator")
    say("LEARN:", {k: (v if k != "draft_rules" else len(v)) for k, v in learn.items()})
    drafts = harness.store.list_guidelines("draft")
    for d in drafts:
        harness.store.set_guideline_status(d.id, "approved", "demo_reviewer")
    say(f"approved {len(drafts)} mined draft rule(s) as 'demo_reviewer'")

    # second pass on a new scene: memory is now in play
    frames2, gold2 = make_scene(seed=7, n_frames=10)
    adapter.add_task(2, frames2, gold=gold2)
    out2 = harness.run_task(adapter, 2)
    after2 = evaluate(shapes_from_candidates(out2["results"]), gold2)
    say("HARNESS on new scene (with memory)", fmt(after2))
    return {"baseline": base, "harness": after, "gate": g, "learn": learn, "second": after2, "run": out["metrics"]}


if __name__ == "__main__":
    run_demo(sys.argv[1] if len(sys.argv) > 1 else None)
