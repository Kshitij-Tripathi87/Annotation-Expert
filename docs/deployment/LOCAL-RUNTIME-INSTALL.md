# CVAT-HARNESS local and on-prem runtime

**Status:** Runtime architecture and worker prototype; not yet a turnkey production installer.

The cloud and on-prem installations use the same agent catalogue, signed model/policy bundle format,
worker entry point, CVAT adapter and proposal/writeback contracts. On-prem is not a reduced client
that calls SAM in AWS: the intended execution path runs the model inside the customer environment.

## What is included in this branch

- Signed Ed25519 runtime manifest verifier for model, agent-catalogue and policy assets.
- Release-side manifest signer helper at `scripts/sign_runtime_bundle.py`.
- CUDA worker image at `deploy/Dockerfile.worker-gpu`.
- `pvh-inference-worker` process which stages no model weights and never downloads them.
- Local execution profile `PVH_EXECUTION_ENV=on_prem` / `local_runner`.
- Redis transport for local installations; SQS FIFO for AWS.
- Per-organization/project CVAT connection resolver.
- Mandatory local policy: review required, no agent approval/write, bounded frames/chunks/proposals, model/action/geometry allow-lists.

## Hardware profiles

| Local machine | What can run | Limitations |
|---|---|---|
| CPU-only server | Context, policy, deterministic geometry, CPU-compatible trackers and QA | SAM 3.1 video Object Multiplex is not a CPU backend; choose a separately qualified light model |
| 6–12 GB GPU | Small approved segmenter/tracker profile where model manifest proves fit | Do not assume SAM 3.1 fits; profile must be measured centrally |
| 16–24 GB GPU | Selected SAM image/video configuration after VRAM qualification | Throughput/concurrency must be benchmarked |
| 48 GB+ GPU | Higher-resolution or more concurrent SAM workloads | Still subject to model-manifest VRAM and worker budgets |

A local profile without a VLM remains useful: segmentation, mask association, geometry conversion and
deterministic checks still work. Visual phrases that require language-to-scene reasoning are disabled
or sent for a human selection; the runtime must not pretend to ground them.

## Installation contract (target workflow)

1. An administrator installs Docker Engine/Compose and, for a GPU worker, the NVIDIA driver and
   NVIDIA Container Toolkit.
2. The administrator imports a release bundle from the private artifact channel. It contains the
   API/worker image digests, agent catalogue, policy, approved model artifacts, license notices,
   SBOM and manifest.
3. The administrator places the model artifacts in a controlled local directory or mounts an
   approved model volume. The bundle manifest records the real SHA-256 digest of each artifact.
4. The customer receives the trusted **public** Ed25519 release key from a separate authenticated
   channel. The private signing key is held by the CVAT-HARNESS release process and is never placed
   on the customer's machine.
5. The local worker verifies signature, expiry, paths and hashes before loading the model. It also
   checks that the signed agent-catalogue asset matches the installed code and that the signed policy
   requires human review and forbids agent approval/write.
6. The administrator configures a local PostgreSQL database, Redis queue, object store, CVAT
   connection reference and user authentication.
7. The annotator uses the HUD/web workspace. The run is dispatched to a local worker, which performs
   inference locally and returns proposals/evidence for approval.

No training, fine-tuning, benchmark run or guardrail authoring should be required on the customer's
machine. A release is centrally qualified once; the signed bundle states exactly which model,
runtime, policy, hardware profile and benchmark receipt were approved.

## Current worker configuration

The worker entry point currently requires these environment variables:

```dotenv
PVH_DATABASE_URL=postgresql+psycopg://<user>:<password>@<postgres-host>:5432/pvh
PVH_QUEUE_BACKEND=redis
PVH_REDIS_URL=redis://<redis-host>:6379/0
PVH_EXECUTION_ENV=on_prem

PVH_WORKER_WORKSPACE=/var/lib/cvat-harness/work
PVH_RUNTIME_BUNDLE_ROOT=/opt/cvat-harness/runtime
PVH_RUNTIME_BUNDLE_MANIFEST=/opt/cvat-harness/runtime/manifest.json
PVH_RUNTIME_BUNDLE_PUBLIC_KEY=<base64-ed25519-public-key>

PVH_SAM3_DEVICE=cuda
PVH_SAM3_IMAGE_MODEL_ID=sam3-image
```

AWS workers instead set `PVH_QUEUE_BACKEND=sqs` and `PVH_SQS_INFERENCE_QUEUE_URL`. The queue URLs must
be SQS FIFO queues. The worker image uses the same signed bundle verification in either placement.

## Creating a development bundle

The signer reads a JSON file list inside the bundle root. Example `files.json`:

```json
{
  "files": [
    {"path": "agents/agent-catalogue.v1.json", "kind": "agent_catalog"},
    {"path": "policies/supervised-annotation.v1.json", "kind": "policy"},
    {
      "path": "models/sam3-image.pt",
      "kind": "model",
      "model_id": "sam3-image",
      "model_version": "sam3.1-image-<immutable-release>",
      "role": "segmenter",
      "architecture": "sam3.1_image"
    }
  ]
}
```

The release signer expects a raw 32-byte Ed25519 private key encoded as base64 in the signing
environment. A development invocation looks like:

```bash
PVH_RELEASE_ED25519_PRIVATE_KEY_B64=<release-key-material> \
python scripts/sign_runtime_bundle.py \
  --root ./dist/cvat-harness-runtime \
  --files files.json \
  --bundle-id cvat-harness-runtime \
  --version 1.0.0 \
  --signed-by cvat-harness-release \
  --expires-at 2027-12-31T23:59:59Z
```

This helper is a development/release-process utility, **not production key custody**. Production
signing must be moved to an HSM/KMS-backed release signer; never store a private key in Git,
container images, customer bundles or local workstation configuration. The public key is the only
key installed in the customer runtime.

## Important readiness gaps

This branch is not yet a supported end-user installer. Before pilot use, finish and qualify:

- A bootstrap flow for local organization/admin accounts, API tokens and project membership.
- A supported admin workflow/CLI to create, rotate and revoke `CvatConnection` records and resolve
  CVAT PAT references from the local secret store.
- A fully wired object-store path for large intermediate masks, previews, video chunks and evidence
  receipts; current proposal rows still retain RLE geometry for writeback.
- Staging source video into SAM 3.1 Object Multiplex sessions and wiring session propagation into
  the leased worker. The current worker uses per-frame SAM image masks plus mask-IoU association.
- A complete internal AgentLoop/ToolDispatcher handler matrix for every specialist. The current SAM
  worker calls the typed vision backend functions directly; the agent catalogue declares the broader
  capability set but does not mean every specialist handler is already connected.
- Local ASR/TTS packs and a local VLM option for disconnected multimodal use. The existing hosted
  Saaras/Bulbul path remains a cloud speech provider path until local models are installed.
- Signed release catalogue/policy/model bundle production with KMS/HSM signing, license review,
  SBOM, rollback and update procedure.
- Compose/Helm packages, backup/restore, offline import, device identity/mTLS for connected runners,
  and security hardening.
- Physical Windows HUD, local GPU, real CVAT Cloud, AWS infrastructure and on-prem acceptance tests.

Do not expose this branch as a production on-prem installer until these gates pass. The current worker
and contracts are the foundation from which that installer will be completed.
