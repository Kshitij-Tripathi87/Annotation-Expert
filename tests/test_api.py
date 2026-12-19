from fastapi.testclient import TestClient
from cvat_harness.api import create_app
from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.demo_data import make_scene


def make_client(cfg):
    a = MockCVAT()
    frames, gold = make_scene(seed=3, n_frames=6)
    a.add_task(1, frames, gold=gold)
    return TestClient(create_app(cfg, adapter=a)), a, gold


def test_health_run_eval(cfg):
    c, _, _ = make_client(cfg)
    assert c.get("/health").json()["ok"]
    r = c.post("/v1/runs", json={"task_id": 1}).json()
    assert r["metrics"]["frames"] == 6
    assert c.get(f"/v1/runs/{r['run_id']}").json()["status"] == "done"
    e = c.post("/v1/eval", json={"task_id": 1}).json()
    assert e["metrics"]["class_accuracy"] > 0.9
    assert c.post("/v1/runs", json={"task_id": 99}).status_code == 404


def test_learning_loop_requires_approval(cfg):
    c, a, gold = make_client(cfg)
    c.post("/v1/runs", json={"task_id": 1})
    for f in range(6):
        a.human_edit(1, f, [{"label": s["label"], "mask": s["mask"]} for s in gold[f]])
    out = c.post("/v1/corrections/ingest", json={"task_id": 1, "annotator": "ann"}).json()
    assert out["corrections"] > 0
    drafts = c.get("/v1/guidelines", params={"status": "draft"}).json()
    assert drafts and all(d["source"] == "mined_from_corrections" for d in drafts)
    # drafts do not influence the verifier until approved
    assert not any(g["status"] == "approved" and g["source"] == "mined_from_corrections"
                   for g in c.get("/v1/guidelines").json())
    gid = drafts[0]["id"]
    assert c.post(f"/v1/guidelines/{gid}/approve", json={"approved_by": "lead"}).json()["status"] == "approved"
    assert c.post(f"/v1/guidelines/{gid}/retire").json()["status"] == "retired"
