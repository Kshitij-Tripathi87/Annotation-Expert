"""Production SAM-backed leased inference worker entry point.

The worker loads pre-staged, digest-verified model weights and resolves CVAT connections per run.
It never downloads checkpoints and never falls back to MockCVAT or an empty proposal function.
"""
from __future__ import annotations

import argparse
import os
import signal
import time
from pathlib import Path

from ..server.agent_catalog import AgentAvailability, AgentCatalog, ExecutionEnvironment, RuntimeProfile
from ..server.connection_factory import ConnectionFactory
from ..server.bundles import verify_runtime_bundle
from ..server.db import SaaSDatabase
from ..server.contracts import ModelRole
from ..server.events import EventLog
from ..server.queue import RedisWorkQueue, SqsWorkQueue
from ..server.secrets import EnvSecretProvider
from ..backends.sam3_1 import CheckpointRef, Sam3Backend, Sam3BackendConfig
from .inference_worker import InferenceWorker
from .vision_runtime import Sam3MaskProposer, VisionModelIdentity
from .policy import WorkerPolicy


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Required worker configuration {name} is missing")
    return value


def _build_worker() -> InferenceWorker:
    database_url = _required_env("PVH_DATABASE_URL")
    queue_backend = os.environ.get("PVH_QUEUE_BACKEND", "sqs").strip().lower()
    workspace = Path(_required_env("PVH_WORKER_WORKSPACE")).expanduser().resolve()
    if not workspace.is_dir():
        raise RuntimeError(f"Worker workspace does not exist: {workspace}")

    runtime_bundle = verify_runtime_bundle(
        root=_required_env("PVH_RUNTIME_BUNDLE_ROOT"),
        manifest_path=_required_env("PVH_RUNTIME_BUNDLE_MANIFEST"),
        trusted_public_key_b64=_required_env("PVH_RUNTIME_BUNDLE_PUBLIC_KEY"),
    )
    catalog = AgentCatalog()
    catalog.verify_bundle_catalog(runtime_bundle.resolve_file(kind="agent_catalog").path)
    policy = WorkerPolicy.from_verified_bundle(runtime_bundle)
    model = runtime_bundle.resolve_model(
        role="segmenter",
        model_id=os.environ.get("PVH_SAM3_IMAGE_MODEL_ID") or None,
    )
    if model.architecture not in {"sam3_image", "sam3.1_image"}:
        raise RuntimeError(
            f"Signed model {model.model_id}:{model.model_version} is not an approved SAM image backend"
        )
    policy.validate_model(str(model.model_id))
    checkpoint_path = str(model.path)
    checkpoint_sha = model.sha256
    model_id = str(model.model_id)
    model_version = str(model.model_version)
    device = os.environ.get("PVH_SAM3_DEVICE", "cuda").strip() or "cuda"

    gpu_available = False
    available_vram_mb = 0
    if device.startswith("cuda"):
        try:
            import torch
        except ImportError:
            raise RuntimeError("GPU worker image requires PyTorch; install the pinned CUDA runtime") from None
        if not torch.cuda.is_available():
            raise RuntimeError("PVH_SAM3_DEVICE selects CUDA but no CUDA device is available")
        if torch.cuda.device_count() < 1:
            raise RuntimeError("No CUDA devices were enumerated by the worker runtime")
        gpu_available = True
        available_vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
    elif os.environ.get("PVH_WORKER_ALLOW_CPU", "").lower() not in {"1", "true", "yes"}:
        raise RuntimeError(
            "Production worker defaults to CUDA. Set PVH_WORKER_ALLOW_CPU=1 only for an explicit CPU smoke test."
        )

    execution_environment = ExecutionEnvironment(
        os.environ.get("PVH_EXECUTION_ENV", "cloud").strip().lower()
    )
    profile = RuntimeProfile(
        environment=execution_environment,
        installed_capabilities=frozenset({
            "vision.segment_image",
            "geometry.mask",
            "vision.sam3.1_image",
        }),
        installed_model_roles=frozenset({ModelRole.SEGMENTER}),
        installed_backends=frozenset({"sam3.1_image"}),
        available_vram_mb=available_vram_mb,
        available_ram_mb=0,
        cpu_cores=max(1, os.cpu_count() or 1),
        gpu_available=gpu_available,
        vlm_enabled=False,
        network_available=True,
        policy_bundle_verified=runtime_bundle.policy_bundle_verified,
        agent_bundle_verified=runtime_bundle.agent_catalog_verified,
    )
    resolution = catalog.resolve("vision_segmenter", profile)
    if resolution.availability == AgentAvailability.UNAVAILABLE:
        raise RuntimeError(
            "Vision Segmentation Agent is unavailable in this runtime profile: "
            + "; ".join(resolution.degraded_reasons + resolution.missing_capabilities)
        )

    db = SaaSDatabase(database_url)
    db.create_all()
    if queue_backend == "sqs":
        queue = SqsWorkQueue(
            {"inference": _required_env("PVH_SQS_INFERENCE_QUEUE_URL")},
            region_name=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"),
        )
    elif queue_backend == "redis":
        queue = RedisWorkQueue(_required_env("PVH_REDIS_URL"))
    else:
        raise RuntimeError(f"Unsupported worker queue backend {queue_backend!r}")
    events = EventLog(db)
    secrets = EnvSecretProvider()
    connections = ConnectionFactory(db, secrets)

    backend = Sam3Backend(
        Sam3BackendConfig(
            workspace_root=str(workspace),
            image_checkpoint=CheckpointRef(
                path=checkpoint_path,
                sha256=checkpoint_sha,
            ),
            device=device,
            image_confidence_threshold=float(os.environ.get("PVH_SAM3_IMAGE_THRESHOLD", "0.5")),
            compile=os.environ.get("PVH_SAM3_COMPILE", "").lower() in {"1", "true", "yes"},
        )
    )
    proposer = Sam3MaskProposer(
        backend,
        VisionModelIdentity(model_id=model_id, version=model_version),
        max_proposals_per_frame=policy.max_proposals_per_frame,
    )
    # The verified runtime manifest must carry the agent and policy bundle in addition
    # to the model weights. Their digests are retained for worker health/audit telemetry.
    proposer.runtime_bundle_id = runtime_bundle.bundle_id
    proposer.runtime_bundle_version = runtime_bundle.version
    proposer.runtime_bundle_manifest_sha256 = runtime_bundle.manifest_sha256
    return InferenceWorker(
        db,
        queue,
        events,
        adapter=None,
        propose_fn=proposer,
        adapter_resolver=connections.get_adapter,
        run_guard=policy.validate_run,
    )


def run_worker_loop(
    worker: InferenceWorker,
    *,
    poll_interval: float = 0.5,
    lease_seconds: float = 120.0,
    max_iterations: int | None = None,
    stop_flag: list[bool] | None = None,
) -> int:
    """Poll and execute durable jobs until the container receives a stop signal."""
    processed = 0
    iterations = 0
    stopped = stop_flag if stop_flag is not None else [False]

    def _handle_stop(_signum, _frame):
        stopped[0] = True

    if stop_flag is None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_stop)
            except ValueError:
                pass

    while not stopped[0]:
        if max_iterations is not None and iterations >= max_iterations:
            break
        iterations += 1
        did_work = worker.process_one(lease_seconds=lease_seconds)
        if did_work:
            processed += 1
        else:
            time.sleep(max(0.05, poll_interval))
    return processed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pvh-inference-worker")
    parser.add_argument("--once", action="store_true", help="process at most one queued run")
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--poll-interval", type=float, default=float(os.environ.get("PVH_WORKER_POLL_SECONDS", "0.5")))
    parser.add_argument("--lease-seconds", type=float, default=float(os.environ.get("PVH_WORKER_LEASE_SECONDS", "120")))
    args = parser.parse_args(argv)

    worker = _build_worker()
    max_iterations = 1 if args.once else args.max_iterations
    count = run_worker_loop(
        worker,
        poll_interval=args.poll_interval,
        lease_seconds=args.lease_seconds,
        max_iterations=max_iterations,
    )
    print(f"CVAT-HARNESS SAM inference worker exited after processing {count} run(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
