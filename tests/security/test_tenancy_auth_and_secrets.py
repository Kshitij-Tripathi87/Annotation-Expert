"""Security tests: authentication, cross-tenant isolation, secret hygiene, and model registry."""
from __future__ import annotations

import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cvat_harness.cvat_adapter import MockCVAT
from cvat_harness.server.app import create_hosted_app
from cvat_harness.server.auth import AuthError, Principal, TokenAuthenticator
from cvat_harness.server.contracts import ModelRole, Role, RunCreateRequest
from cvat_harness.server.db import Organization, Project, SaaSDatabase, postgres_rls_statements
from cvat_harness.server.model_registry import ModelArtifact, ModelRegistry, ModelRegistryError
from cvat_harness.server.object_store import LocalObjectStore
from cvat_harness.server.queue import InMemoryWorkQueue
from cvat_harness.server.run_service import build_hosted_service
from cvat_harness.server.secrets import EnvSecretProvider, SecretLookupError


def _setup(tmp_path: Path):
    db = SaaSDatabase(f"sqlite:///{tmp_path / 'sec.db'}")
    db.create_all()
    with db.Session.begin() as s:
        s.add_all(
            [
                Organization(id="org-a", name="Org A"),
                Organization(id="org-b", name="Org B"),
                Project(id="proj-a1", organization_id="org-a", name="Proj A1"),
                Project(id="proj-b1", organization_id="org-b", name="Proj B1"),
            ]
        )
    auth = TokenAuthenticator()
    tok_a = secrets.token_urlsafe(32)
    tok_b = secrets.token_urlsafe(32)
    auth.register(tok_a, Principal("u-a", "org-a", Role.ANNOTATOR, frozenset({"proj-a1"})))
    auth.register(tok_b, Principal("u-b", "org-b", Role.ADMIN, frozenset({"proj-b1"})))
    svc = build_hosted_service(
        db=db,
        auth=auth,
        queue=InMemoryWorkQueue(),
        object_store=LocalObjectStore(tmp_path / "obj"),
        model_registry=ModelRegistry(),
        secrets=EnvSecretProvider({}),
        adapter=MockCVAT(),
    )
    return TestClient(create_hosted_app(svc)), tok_a, tok_b


def test_unauthenticated_and_cross_tenant_access_denied(tmp_path: Path):
    client, tok_a, tok_b = _setup(tmp_path)
    ha = {"Authorization": f"Bearer {tok_a}"}
    hb = {"Authorization": f"Bearer {tok_b}"}

    # Unauthenticated -> 401
    assert client.get("/v1/me").status_code == 401
    assert client.get("/v1/jobs").status_code == 401

    # Org A sees only proj-a1
    assert [p["project_id"] for p in client.get("/v1/jobs", headers=ha).json()["projects"]] == ["proj-a1"]

    # Org A creates a run in proj-a1
    req = RunCreateRequest(
        project_id="proj-a1",
        task_id=1,
        job_id=10,
        frame_start=0,
        frame_end=5,
        command_text="Track this part.",
        idempotency_key="idem-org-a-0001",
    )
    created = client.post("/v1/runs", headers=ha, json=req.model_dump(mode="json"))
    assert created.status_code == 202
    run_id = created.json()["run_id"]

    # Org B (even as ADMIN!) is denied access to Org A's run, events, cancel, undo, guidelines
    assert client.get(f"/v1/runs/{run_id}", headers=hb).status_code == 403
    assert client.get(f"/v1/runs/{run_id}/events", headers=hb).status_code == 403
    assert client.post(f"/v1/runs/{run_id}/cancel", headers=hb).status_code == 403
    assert client.post(f"/v1/runs/{run_id}/undo", headers=hb).status_code == 403
    assert client.get("/v1/guidelines?project_id=proj-a1", headers=hb).status_code == 403

    # Annotator cannot read audit logs (reviewer+ required)
    assert client.get("/v1/audit", headers=ha).status_code == 403
    assert client.get("/v1/audit", headers=hb).status_code == 200


def test_authenticator_rejects_duplicate_or_weak_tokens():
    auth = TokenAuthenticator()
    tok = secrets.token_urlsafe(32)
    auth.register(tok, Principal("u1", "org1", Role.ANNOTATOR))
    with pytest.raises(ValueError, match="unique"):
        auth.register(tok, Principal("u2", "org1", Role.ANNOTATOR))
    with pytest.raises(ValueError, match="24 characters"):
        auth.register("short", Principal("u3", "org1", Role.ANNOTATOR))
    with pytest.raises(AuthError):
        auth.authenticate("Basic abcdef")


def test_secret_provider_and_object_store_path_safety(tmp_path: Path):
    sp = EnvSecretProvider({"MY_SECRET": "value-123"})
    assert sp.get_secret("env://MY_SECRET") == "value-123"
    with pytest.raises(SecretLookupError):
        sp.get_secret("env://MISSING_SECRET")

    store = LocalObjectStore(tmp_path / "store")
    digest = store.put_bytes("org-a/run-1/receipt.json", b"{}")
    assert len(digest) == 64
    assert store.exists("org-a/run-1/receipt.json")
    with pytest.raises(ValueError, match="Unsafe"):
        store.put_bytes("../escape.txt", b"bad")


def test_model_registry_requires_sha256_and_enforces_org_allowlist():
    reg = ModelRegistry()
    with pytest.raises(ModelRegistryError, match="64-hex"):
        reg.register(
            ModelArtifact(
                model_id="m", version="v1", role=ModelRole.PLANNER_LLM,
                sha256_digest="not-a-hash", architecture="llm", modality="text",
                license="Apache-2.0", provenance="internal", endpoint_url="https://internal.example/v1",
            )
        )
    valid_digest = "a" * 64
    reg.register(
        ModelArtifact(
            model_id="private-vlm", version="v1", role=ModelRole.VERIFIER_VLM,
            sha256_digest=valid_digest, architecture="vlm", modality="vision-language",
            license="Apache-2.0", provenance="internal", endpoint_url="https://internal.example/vlm",
            allowed_orgs=frozenset({"org-a"}),
        )
    )
    assert reg.resolve_role(ModelRole.VERIFIER_VLM, "org-a") is not None
    assert reg.resolve_role(ModelRole.VERIFIER_VLM, "org-b") is None


def test_postgres_rls_policies_cover_every_tenant_table():
    stmts = postgres_rls_statements()
    joined = "\n".join(stmts)
    for table in ("pvh_run", "pvh_proposal", "pvh_approval", "pvh_mutation", "pvh_event", "pvh_guideline", "pvh_audit"):
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;" in joined
        assert f"CREATE POLICY {table}_tenant_isolation" in joined
