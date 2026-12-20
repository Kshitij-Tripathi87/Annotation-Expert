"""ASGI entry point for hosted deployments (referenced by deploy/Dockerfile.api).

Builds a ``HostedService`` from environment variables without hardcoded secrets or tokens.
"""
from __future__ import annotations

import os
import re

from sqlalchemy import select

from .app import create_hosted_app
from .auth import Principal, TokenAuthenticator
from .db import ApiTokenRecord, SaaSDatabase
from .connection_factory import ConnectionFactory
from .model_registry import ModelArtifact, ModelRegistry
from .contracts import ModelRole, Role
from .voice import sarvam_bulbul_artifact, sarvam_saaras_artifact
from .object_store import LocalObjectStore, S3ObjectStore
from .queue import InMemoryWorkQueue, RedisWorkQueue, SqsWorkQueue
from .run_service import build_hosted_service
from .secrets import EnvSecretProvider


def build_app_from_env():
    db_url = os.environ.get("PVH_DATABASE_URL", "sqlite:///pvh_local.db")
    db = SaaSDatabase(db_url)
    queue_backend = os.environ.get("PVH_QUEUE_BACKEND", "").strip().lower()
    redis_url = os.environ.get("PVH_REDIS_URL")
    if queue_backend == "sqs":
        queue_url = os.environ.get("PVH_SQS_INFERENCE_QUEUE_URL", "").strip()
        if not queue_url:
            raise RuntimeError("PVH_SQS_INFERENCE_QUEUE_URL is required when PVH_QUEUE_BACKEND=sqs")
        queue = SqsWorkQueue(
            {"inference": queue_url},
            region_name=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"),
        )
    elif queue_backend == "redis" or (not queue_backend and redis_url):
        if not redis_url:
            raise RuntimeError("PVH_REDIS_URL is required when PVH_QUEUE_BACKEND=redis")
        queue = RedisWorkQueue(redis_url)
    elif queue_backend in {"", "memory", "in_memory"}:
        queue = InMemoryWorkQueue()
    else:
        raise RuntimeError(f"Unsupported PVH_QUEUE_BACKEND: {queue_backend!r}")
    bucket = os.environ.get("PVH_S3_BUCKET")
    object_store = (
        S3ObjectStore(bucket, endpoint_url=os.environ.get("S3_ENDPOINT_URL"))
        if bucket
        else LocalObjectStore(os.environ.get("PVH_OBJECT_DIR", ".pvh_objects"))
    )
    model_registry = ModelRegistry()
    # Provider keys remain server-side. Register the managed ASR model only when configured.
    if os.environ.get("SARVAM_API_KEY"):
        model_registry.register(sarvam_saaras_artifact())
        model_registry.register(sarvam_bulbul_artifact())

    # Multilingual task interpretation requires an explicitly pinned planner endpoint.
    # ModelGateway expects an OpenAI-compatible /chat/completions API.
    planner_url = os.environ.get("PVH_PLANNER_BASE_URL", "").strip()
    planner_model = os.environ.get("PVH_PLANNER_MODEL", "").strip()
    planner_version = os.environ.get("PVH_PLANNER_MODEL_VERSION", "").strip()
    planner_digest = os.environ.get("PVH_PLANNER_SHA256", "").strip().lower()
    if planner_url and planner_model and planner_version and re.fullmatch(r"[0-9a-f]{64}", planner_digest):
        allowed_orgs = frozenset(
            value.strip()
            for value in os.environ.get("PVH_PLANNER_ALLOWED_ORGS", "").split(",")
            if value.strip()
        )
        model_registry.register(
            ModelArtifact(
                model_id=planner_model,
                version=planner_version,
                role=ModelRole.PLANNER_LLM,
                sha256_digest=planner_digest,
                architecture="openai_compatible_chat",
                modality="text_to_text",
                license=os.environ.get("PVH_PLANNER_LICENSE", "organization-managed"),
                provenance="pinned-openai-compatible-endpoint",
                endpoint_url=planner_url,
                api_key_ref="env://PVH_PLANNER_API_KEY" if os.environ.get("PVH_PLANNER_API_KEY") else "",
                max_concurrency=int(os.environ.get("PVH_PLANNER_MAX_CONCURRENCY", "8")),
                timeout_seconds=float(os.environ.get("PVH_PLANNER_TIMEOUT_SECONDS", "20")),
                status="approved",
                allowed_orgs=allowed_orgs,
            )
        )
    # Optional VLM / detector / segmenter endpoints from env (same pinned-digest pattern).
    for prefix, role, arch, mod in (
        ("PVH_VERIFIER", ModelRole.CONTEXT_VLM, "openai_compatible_vlm", "image_text_to_text"),
        ("PVH_DETECTOR", ModelRole.DETECTOR, "openai_compatible_vlm_boxes", "image_to_boxes"),
        ("PVH_SEGMENTER", ModelRole.SEGMENTER, "sam3_image", "image_to_masks"),
    ):
        ep_url = os.environ.get(f"{prefix}_URL", os.environ.get(f"{prefix}_BASE_URL", "")).strip()
        ep_model = os.environ.get(f"{prefix}_MODEL", "").strip()
        ep_ver = os.environ.get(f"{prefix}_MODEL_VERSION", "v1").strip()
        ep_sha = os.environ.get(f"{prefix}_SHA256", "0" * 64).strip().lower()
        if ep_url and ep_model and re.fullmatch(r"[0-9a-f]{64}", ep_sha):
            model_registry.register(
                ModelArtifact(
                    model_id=ep_model,
                    version=ep_ver,
                    role=role,
                    sha256_digest=ep_sha,
                    architecture=arch,
                    modality=mod,
                    license=os.environ.get(f"{prefix}_LICENSE", "organization-managed"),
                    provenance="pinned-openai-compatible-endpoint",
                    endpoint_url=ep_url,
                    api_key_ref=f"env://{prefix}_API_KEY" if os.environ.get(f"{prefix}_API_KEY") else "",
                    status="approved",
                )
            )

    auth = TokenAuthenticator()
    db.create_all()
    with db.Session() as s:
        for row in s.scalars(select(ApiTokenRecord).where(ApiTokenRecord.revoked.is_(False))).all():
            auth.register_digest(
                row.token_digest,
                Principal(
                    user_id=row.user_id,
                    organization_id=row.organization_id,
                    role=Role(row.role),
                    project_ids=frozenset(str(pid) for pid in (row.project_ids_json or [])),
                    subject=row.subject or row.user_id,
                ),
            )
    boot_digest = os.environ.get("PVH_BOOTSTRAP_TOKEN_SHA256", "").strip().lower()
    if boot_digest and re.fullmatch(r"[0-9a-f]{64}", boot_digest):
        auth.register_digest(
            boot_digest,
            Principal(
                user_id=os.environ.get("PVH_BOOTSTRAP_USER_ID", "trial-annotator-1"),
                organization_id=os.environ.get("PVH_BOOTSTRAP_ORG_ID", "org-trial"),
                role=Role(os.environ.get("PVH_BOOTSTRAP_ROLE", "annotator")),
                project_ids=frozenset(
                    p.strip() for p in os.environ.get("PVH_BOOTSTRAP_PROJECTS", "proj-trial-1").split(",") if p.strip()
                ),
                subject="bootstrap-env",
            ),
        )

    secrets = EnvSecretProvider()
    connections = ConnectionFactory(db, secrets)
    service = build_hosted_service(
        db=db,
        auth=auth,
        queue=queue,
        object_store=object_store,
        model_registry=model_registry,
        secrets=secrets,
        adapter=None,
        adapter_resolver=connections.get_adapter,
    )
    return create_hosted_app(service)


app = build_app_from_env()
