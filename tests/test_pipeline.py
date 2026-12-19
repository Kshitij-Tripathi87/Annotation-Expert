import numpy as np
import pytest
from cvat_harness.config import OrgConfig
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.demo import run_demo
from cvat_harness.demo_data import make_scene
from cvat_harness.evaluation import evaluate, gate, shapes_from_candidates
from cvat_harness.pipeline import Harness
from cvat_harness.storage import Store
from cvat_harness.types import Verdict


def test_demo_beats_baseline_and_passes_gate():
    r = run_demo(quiet=True)
    b, h = r["baseline"], r["harness"]
    assert h["box_tightness"] > b["box_tightness"] + 0.2      # boxes from masks are tighter
    assert h["class_accuracy"] >= b["class_accuracy"]
    assert h["precision"] > b["precision"]
    assert r["gate"].passed
    assert h["auto_accept_precision"] >= 0.95
    assert r["learn"]["corrections"] > 0 and r["learn"]["exemplars"] > 0


def test_gate_detects_regression():
    base = {"precision": 0.9, "recall": 0.9}
    assert not gate({"precision": 0.8, "recall": 0.9}, base).passed
    assert gate({"precision": 0.895, "recall": 0.9}, base).passed       # within tolerance


def test_verdict_schema_is_strict():
    ok = {"class": "ball", "is_whole_object": True, "boundary_quality": "good", "confidence": 0.9}
    assert Verdict.from_dict(ok, ["ball"]).cls == "ball"
    for bad in ({**ok, "class": "dog"}, {**ok, "confidence": 1.5}, {**ok, "boundary_quality": "meh"},
                {**ok, "is_whole_object": "yes"}, "text"):
        with pytest.raises(ValueError):
            Verdict.from_dict(bad, ["ball"])


class BrokenVerifier:
    def verify(self, req):
        return {"class": "ball"}          # malformed


def test_malformed_verifier_goes_to_human(cfg):
    h = Harness(cfg, Store("sqlite:///:memory:"), verifier=BrokenVerifier())
    frames, _ = make_scene(seed=3, n_frames=1)
    cands = h.process_frame(frames[0])
    assert cands and all(c.decision == "review" for c in cands)
    assert h.stats["verifier_errors"] >= 2 * len(cands)               # one retry each


def test_human_shapes_are_never_overwritten(cfg):
    h = Harness(cfg, Store("sqlite:///:memory:"))
    frames, gold = make_scene(seed=3, n_frames=2)
    a = MockCVAT()
    a.add_task(1, frames, human={0: [{"label": s["label"], "mask": s["mask"]} for s in gold[0]]}, gold=gold)
    h.run_task(a, 1)
    assert a.snapshot(1)[0][0] == []                                  # nothing written over human frame 0


def test_second_organization_different_db_and_classes(tmp_path):
    """Different database, different classes, same code."""
    d = {"org": "other", "database_url": f"sqlite:///{tmp_path}/other.db",
         "classes": [{"name": "ball", "prompt": "blue ball", "params": {"stub_color": [40, 80, 220]}},
                     {"name": "crate", "params": {"stub_color": [150, 90, 40]}}],
         "proposers": [{"backend": "stub_color", "params": {"seed": 2}}],
         "verifier": {"backend": "stub_color", "params": {"reject_dist": 40}}}
    cfg = OrgConfig.from_dict(d)
    h = Harness(cfg, Store(cfg.database_url))
    frames, gold = make_scene(seed=5, n_frames=4)
    gold = {f: [g for g in gs if g["label"] in ("ball", "crate")] for f, gs in gold.items()}
    out = h.run_task((lambda a: (a.add_task(1, frames, gold=gold), a)[1])(MockCVAT()), 1)
    assert {c.final_class or c.label for fr in out["results"] for c in fr} <= {"ball", "crate"}
    assert (tmp_path / "other.db").exists()


def test_track_vote_fixes_flips(cfg):
    h = Harness(cfg, Store("sqlite:///:memory:"))
    frames, _ = make_scene(seed=3, n_frames=10)
    res = h.process_sequence(frames, task_id=9)
    by_track = {}
    for fr in res:
        for c in fr:
            if c.decision != "reject":
                by_track.setdefault(c.track_id, set()).add(c.final_class)
    assert all(len(v) == 1 for v in by_track.values())                # one class per track
