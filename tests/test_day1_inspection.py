"""Day 1 acceptance tests: registry, auth, bounded commands, and read-only worker API."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import secrets
import wave
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from inspection.cube.commands import command_action, normalize_command
from inspection.cube.registry import (
    JobAccessError,
    RegistryError,
    hash_token,
    load_registry,
    verify_token,
)
from inspection.cube.worker import Worker, app


def _make_frame(width: int, height: int, box_x: int, box_y: int, box_w: int = 36, box_h: int = 36) -> bytes:
    """Create a deterministic textured grayscale PNG with a distinctive moving target."""
    rng = np.random.default_rng(12345)
    img = (rng.integers(20, 60, size=(height, width), dtype=np.uint8))
    # Distinctive textured square target.
    target_rng = np.random.default_rng(999)
    patch = target_rng.integers(120, 250, size=(box_h, box_w), dtype=np.uint8)
    patch[0:4, :] = 255
    patch[:, 0:4] = 10
    patch[box_h // 2 - 3:box_h // 2 + 3, box_w // 2 - 3:box_w // 2 + 3] = 255
    img[box_y:box_y + box_h, box_x:box_x + box_w] = patch
    buf = io.BytesIO()
    Image.fromarray(img, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _make_wav(duration_s: float = 0.5, amplitude: int = 4000) -> bytes:
    sample_rate = 16000
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / sample_rate
    samples = (np.sin(2 * np.pi * 440.0 * t) * amplitude).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _build_fixture(tmp_path: Path):
    w, h, n = 160, 120, 8
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frame_bytes: list[bytes] = []
    hash_lines: list[str] = []
    gold: dict[str, list[int]] = {}
    for i in range(n):
        bx, by = 20 + i * 4, 30 + (i % 3) * 2
        raw = _make_frame(w, h, bx, by, 30, 30)
        name = f"frame_{i:04d}.png"
        (frames_dir / name).write_bytes(raw)
        frame_bytes.append(raw)
        hash_lines.append(f"{hashlib.sha256(raw).hexdigest()}  {name}")
        gold[str(i)] = [bx, by, bx + 30, by + 30]
    (frames_dir / "frames.sha256").write_text("\n".join(hash_lines) + "\n", encoding="utf-8")
    (frames_dir / "reference.json").write_text(json.dumps(gold), encoding="utf-8")

    tok1 = secrets.token_urlsafe(32)
    tok2 = secrets.token_urlsafe(32)
    env = {"OP_ONE_TOKEN": tok1, "OP_TWO_TOKEN": tok2}
    cfg_path = tmp_path / "approved_jobs.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "approved-jobs.v1",
                "cvat": {"origin": "https://app.cvat.ai"},
                "sources": [
                    {
                        "id": "demo-clip-8",
                        "width": w,
                        "height": h,
                        "frame_count": n,
                        "hashes_file": "frames.sha256",
                        "reference_file": "reference.json",
                    }
                ],
                "operators": [
                    {"id": "op-one", "cvat_user_id": "101", "token_env": "OP_ONE_TOKEN"},
                    {"id": "op-two", "cvat_user_id": "202", "token_env": "OP_TWO_TOKEN"},
                ],
                "jobs": [
                    {
                        "id": "job-primary",
                        "display_name": "Primary job",
                        "task_id": 2845121,
                        "job_id": 4840523,
                        "operator_ids": ["op-one"],
                        "source_id": "demo-clip-8",
                        "frame_start": 0,
                        "frame_end": 7,
                        "operations": ["track_selected_part"],
                        "enabled": True,
                    },
                    {
                        "id": "job-secondary",
                        "display_name": "Secondary job",
                        "task_id": 3000001,
                        "job_id": 5000001,
                        "operator_ids": ["op-one"],
                        "source_id": "demo-clip-8",
                        "frame_start": 2,
                        "frame_end": 6,
                        "operations": ["track_selected_part"],
                        "enabled": True,
                    },
                    {
                        "id": "job-other",
                        "display_name": "Other operator job",
                        "task_id": 3000002,
                        "job_id": 5000002,
                        "operator_ids": ["op-two"],
                        "source_id": "demo-clip-8",
                        "frame_start": 0,
                        "frame_end": 7,
                        "operations": ["track_selected_part"],
                        "enabled": True,
                    },
                    {
                        "id": "job-disabled",
                        "display_name": "Disabled job",
                        "task_id": 3000003,
                        "job_id": 5000003,
                        "operator_ids": ["op-one"],
                        "source_id": "demo-clip-8",
                        "frame_start": 0,
                        "frame_end": 7,
                        "operations": ["track_selected_part"],
                        "enabled": False,
                    },
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    registry = load_registry(cfg_path, env, source_root=frames_dir)
    worker = Worker(
        frames_dir,
        tmp_path / "day1.db",
        registry,
        speech_decoder=lambda pcm: "track this part through the remaining frames",
    )
    client = TestClient(app(worker))
    return client, registry, worker, frame_bytes, {"op1": tok1, "op2": tok2}


def _hdr(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_registry_validation_and_hashed_auth(tmp_path: Path):
    _, registry, _, _, tokens = _build_fixture(tmp_path)
    op1 = registry.authenticate(f"Bearer {tokens['op1']}")
    assert op1 is not None and op1.id == "op-one"
    assert registry.authenticate("Bearer wrong-token-" + "x" * 32) is None
    assert registry.authenticate("Basic abc") is None
    assert [j.id for j in registry.jobs_for(op1)] == ["job-primary", "job-secondary"]

    with pytest.raises(JobAccessError) as exc:
        registry.job_for("job-disabled", op1)
    assert exc.value.status == 403

    with pytest.raises(JobAccessError) as exc:
        registry.job_for("job-other", op1)
    assert exc.value.status == 403

    # PBKDF2 helper check
    encoded = hash_token("secret-token-value-1234567890abcdef")
    assert verify_token("secret-token-value-1234567890abcdef", encoded)
    assert not verify_token("other-token-value-1234567890abcdef", encoded)


def test_registry_rejects_shared_tokens_and_invalid_configs(tmp_path: Path):
    shared = secrets.token_urlsafe(32)
    cfg = tmp_path / "bad.yaml"
    base = {
        "schema_version": "approved-jobs.v1",
        "cvat": {"origin": "https://app.cvat.ai"},
        "operators": [
            {"id": "op-a", "cvat_user_id": "1", "token_env": "TOK_A"},
            {"id": "op-b", "cvat_user_id": "2", "token_env": "TOK_B"},
        ],
        "jobs": [
            {
                "id": "j1",
                "display_name": "J1",
                "task_id": 10,
                "job_id": 20,
                "operator_ids": ["op-a"],
                "source_id": "visp-cube-16",
                "frame_start": 0,
                "frame_end": 15,
                "operations": ["track_selected_part"],
                "enabled": True,
            }
        ],
    }
    cfg.write_text(yaml.safe_dump(base), encoding="utf-8")
    with pytest.raises(RegistryError, match="distinct application token"):
        load_registry(cfg, {"TOK_A": shared, "TOK_B": shared})

    # CHANGE_ME placeholder rejected
    bad_user = json.loads(json.dumps(base))
    bad_user["operators"][0]["cvat_user_id"] = "CHANGE_ME"
    cfg.write_text(yaml.safe_dump(bad_user), encoding="utf-8")
    with pytest.raises(RegistryError, match="real CVAT user id"):
        load_registry(cfg, {"TOK_A": secrets.token_urlsafe(32), "TOK_B": secrets.token_urlsafe(32)})

    # Out-of-bounds frame range rejected
    bad_range = json.loads(json.dumps(base))
    bad_range["jobs"][0]["frame_end"] = 16
    cfg.write_text(yaml.safe_dump(bad_range), encoding="utf-8")
    with pytest.raises(RegistryError, match="frame range"):
        load_registry(cfg, {"TOK_A": secrets.token_urlsafe(32), "TOK_B": secrets.token_urlsafe(32)})

    # Unsupported operation rejected
    bad_op = json.loads(json.dumps(base))
    bad_op["jobs"][0]["operations"] = ["write_annotations"]
    cfg.write_text(yaml.safe_dump(bad_op), encoding="utf-8")
    with pytest.raises(RegistryError, match="track_selected_part"):
        load_registry(cfg, {"TOK_A": secrets.token_urlsafe(32), "TOK_B": secrets.token_urlsafe(32)})


def test_commands_are_bounded():
    assert normalize_command("  Track THIS part through the remaining frames!! ") == (
        "track this part through the remaining frames"
    )
    assert command_action("Track this part through the remaining frames.") == "track_selected_part"
    assert command_action("Follow this object to the end") == "track_selected_part"
    assert command_action("Track the selected part") == "track_selected_part"
    with pytest.raises(ValueError):
        command_action("Delete all labels and write to CVAT")
    with pytest.raises(ValueError):
        command_action("track task 999")


def test_day1_full_workflow_isolation_stale_context_and_idempotency(tmp_path: Path):
    client, registry, _, frames, tokens = _build_fixture(tmp_path)
    h1 = _hdr(tokens["op1"])
    h2 = _hdr(tokens["op2"])

    # Unauthenticated request denied
    assert client.get("/v1/jobs").status_code == 403

    # Job list scoped per operator; disabled and unassigned jobs hidden
    jobs_res = client.get("/v1/jobs", headers=h1)
    assert jobs_res.status_code == 200
    body = jobs_res.json()
    assert [j["id"] for j in body["jobs"]] == ["job-primary", "job-secondary"]
    assert client.get("/v1/jobs/job-disabled", headers=h1).status_code == 403
    assert client.get("/v1/jobs/job-other", headers=h1).status_code == 403
    assert client.get("/v1/jobs/unknown-job", headers=h1).status_code == 404

    # Start primary run (frames 0..7)
    primary = client.get("/v1/jobs/job-primary", headers=h1).json()
    ctx_a = client.post(
        "/v1/contexts",
        headers=h1,
        json={"job_id": "job-primary", "config_digest": registry.config_digest},
    ).json()

    def post_frame(job_id: str, ctx: dict, source_digest: str, start: int, idx: int, box: list[int], cmd: str):
        return client.post(
            f"/v1/jobs/{job_id}/frames/{idx}",
            headers=h1,
            json={
                "context_id": ctx["context_id"],
                "config_digest": registry.config_digest,
                "source_digest": source_digest,
                "selection": box,
                "command": cmd,
                "start_frame": start,
                "image": base64.b64encode(frames[idx]).decode("ascii"),
            },
        )

    seed_a = [20, 30, 50, 60]
    r0 = post_frame("job-primary", ctx_a, primary["source_digest"], 0, 0, seed_a, "Track the selected part.")
    assert r0.status_code == 200
    run_a_id = r0.json()["run_id"]
    assert r0.json()["write_to_cvat"] is False

    # Duplicate request is idempotent (same run, same result)
    r0_dup = post_frame("job-primary", ctx_a, primary["source_digest"], 0, 0, seed_a, "Track the selected part.")
    assert r0_dup.status_code == 200
    assert r0_dup.json()["run_id"] == run_a_id

    for i in range(1, 8):
        ri = post_frame("job-primary", ctx_a, primary["source_digest"], 0, i, seed_a, "Track the selected part.")
        assert ri.status_code == 200
        assert ri.json()["box"] is not None

    receipt_a = client.get(f"/v1/runs/{run_a_id}", headers=h1)
    assert receipt_a.status_code == 200
    assert receipt_a.json()["status"] == "complete"
    assert len(receipt_a.json()["proposals"]) == 8
    assert receipt_a.json()["write_to_cvat"] is False

    # Cross-operator run status access denied
    assert client.get(f"/v1/runs/{run_a_id}", headers=h2).status_code == 403

    # Switch to secondary job (non-zero start 2..6): old context A becomes stale (409)
    secondary = client.get("/v1/jobs/job-secondary", headers=h1).json()
    ctx_b = client.post(
        "/v1/contexts",
        headers=h1,
        json={"job_id": "job-secondary", "config_digest": registry.config_digest},
    ).json()

    stale = post_frame("job-primary", ctx_a, primary["source_digest"], 0, 0, seed_a, "Track the selected part.")
    assert stale.status_code == 409

    # Out-of-range frame rejected
    oor = post_frame(
        "job-secondary", ctx_b, secondary["source_digest"], 2, 1, [28, 32, 58, 62], "Follow this object to the end."
    )
    assert oor.status_code == 400

    # Complete secondary run with its own independent run_id
    seed_b = [28, 32, 58, 62]
    for i in range(2, 7):
        rb = post_frame(
            "job-secondary", ctx_b, secondary["source_digest"], 2, i, seed_b, "Follow this object to the end."
        )
        assert rb.status_code == 200
        run_b_id = rb.json()["run_id"]
    assert run_b_id != run_a_id
    receipt_b = client.get(f"/v1/runs/{run_b_id}", headers=h1).json()
    assert receipt_b["start_frame"] == 2
    assert receipt_b["frame_end"] == 6
    assert len(receipt_b["proposals"]) == 5


def test_speech_contract_returns_reviewable_transcript_without_storing_audio(tmp_path: Path):
    client, _, _, _, tokens = _build_fixture(tmp_path)
    h1 = _hdr(tokens["op1"])
    wav = _make_wav()
    res = client.post("/v1/speech", headers={**h1, "Content-Type": "audio/wav"}, content=wav)
    assert res.status_code == 200
    assert res.json() == {
        "transcript": "Track this part through the remaining frames.",
        "action": "track_selected_part",
    }
    assert list(tmp_path.rglob("*.wav")) == []

    # Quiet audio rejected with 422
    quiet = _make_wav(amplitude=1)
    assert client.post("/v1/speech", headers={**h1, "Content-Type": "audio/wav"}, content=quiet).status_code == 422


def test_invalid_selection_rejected_without_requiring_gold_box(tmp_path: Path):
    client, registry, _, frames, tokens = _build_fixture(tmp_path)
    h1 = _hdr(tokens["op1"])
    primary = client.get("/v1/jobs/job-primary", headers=h1).json()
    ctx = client.post(
        "/v1/contexts",
        headers=h1,
        json={"job_id": "job-primary", "config_digest": registry.config_digest},
    ).json()

    # Empty box rejected
    bad = client.post(
        "/v1/jobs/job-primary/frames/0",
        headers=h1,
        json={
            "context_id": ctx["context_id"],
            "config_digest": registry.config_digest,
            "source_digest": primary["source_digest"],
            "selection": [10, 10, 10, 40],
            "command": "Track the selected part.",
            "start_frame": 0,
            "image": base64.b64encode(frames[0]).decode("ascii"),
        },
    )
    assert bad.status_code == 400

    # Valid box far from gold box is STILL accepted
    far = client.post(
        "/v1/jobs/job-primary/frames/0",
        headers=h1,
        json={
            "context_id": ctx["context_id"],
            "config_digest": registry.config_digest,
            "source_digest": primary["source_digest"],
            "selection": [90, 60, 120, 90],
            "command": "Track the selected part.",
            "start_frame": 0,
            "image": base64.b64encode(frames[0]).decode("ascii"),
        },
    )
    assert far.status_code == 200
    assert far.json()["box"] == [90, 60, 120, 90]
