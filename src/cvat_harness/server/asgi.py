"""ASGI entry point for hosted deployments (referenced by deploy/Dockerfile.api).

Builds a ``HostedService`` from environment variables without hardcoded secrets or tokens.
"""
from __future__ import annotations

import os

from ..cvat_adapter import MockCVAT
from .app import create_hosted_app
from .auth import TokenAuthenticator
from .db import SaaSDatabase
from .model_registry import ModelRegistry
from .contracts import ModelRole
from .voice import sarvam_saaras_artifact
from .object_store import LocalObjectStore, S3ObjectStore
from .queue import InMemoryWorkQueue, RedisWorkQueue
from .run_service import build_hosted_service
from .secrets import EnvSecretProvider


def build_app_from_env():
    db_url = os.environ.get("PVH_DATABASE_URL", "sqlite:///pvh_local.db")
    db = SaaSDatabase(db_url)
    redis_url = os.environ.get("PVH_REDIS_URL")
    queue = RedisWorkQueue(redis_url) if redis_url else InMemoryWorkQueue()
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
    service = build_hosted_service(
        db=db,
        auth=TokenAuthenticator(),
        queue=queue,
        object_store=object_store,
        model_registry=model_registry,
        secrets=EnvSecretProvider(),
        adapter=MockCVAT(),
    )
    return create_hosted_app(service)


app = build_app_from_env()
