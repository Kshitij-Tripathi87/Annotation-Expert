# CVAT-HARNESS — Agent, Vision and Worker Platform Plan

**Status:** Architecture baseline / implementation plan  
**Product:** CVAT-HARNESS (repository currently named `Project-Vision-Harness`)  
**Deployment sequence:** AWS-hosted first → connected local execution → fully on-premises / disconnected deployment

## 1. Product definition

CVAT-HARNESS is a portable, multimodal agent and execution platform that improves video annotation by coordinating open-vocabulary segmentation, mask propagation, pixel-level tracking, geometry conversion, verification and voice-driven task control.

It is not a generic chatbot, not a new annotation editor, and not a collection of unrelated model demos. CVAT remains the system of record for projects, labels, tasks, jobs and final annotations. CVAT-HARNESS provides the autonomous-but-supervised execution layer around it.

The core unit is a **versioned agent capability package** running inside a **bounded worker runtime**. The exact same agent contract must run in AWS or on a customer's workstation/private server. Only its execution environment and available model backends change.

### What this product must do

1. Interpret a natural-language or voice instruction in multiple languages, including code-mixed speech.
2. Resolve the request against a real, authorized CVAT project, task, job, frame, label schema and current image/video context.
3. Find objects from text prompts, visual prompts, user selections, exemplars or existing tracks.
4. Generate pixel-accurate masks, polygons and boxes—not only rectangles.
5. Propagate objects through video while preserving identity and handling occlusion, scene cuts, motion blur and re-entry.
6. Compose valid CVAT annotations and reviewable chunks with confidence, provenance and evidence.
7. Verify geometry, temporal consistency and label correctness before a person approves any write.
8. Write through the CVAT SDK/API, read annotations back, verify the result and retain a safe undo/reconciliation receipt.
9. Run with optional LLM/VLM services, but still provide deterministic and vision-capable operation when those services are unavailable.
10. Run in AWS first, then as an installable local runtime without requiring customers to train models or rebuild the agent system.

## 2. Architecture decisions

| Concern | Decision |
|---|---|
| Agent orchestration | CVAT-HARNESS-owned deterministic orchestrator; no MCP dependency for internal model tools |
| Internal tool calls | In-process/backend Python functions registered in a closed, typed tool registry |
| Model integration | Provider-neutral backend interfaces + versioned model registry |
| Vision foundation model | SAM 3.1 as the primary open-vocabulary segmentation/video prompt backend, subject to license and deployment qualification |
| Tracking | SAM 3.1 video Object Multiplex as primary mask tracker; pixel/optical-flow trackers as fallback, gap bridge and low-resource option |
| Geometry | First-class mask, polygon, polyline and rectangle objects; geometry conversion is a separate capability |
| Reasoning | LLM/VLM optional. Planner can operate with a constrained deterministic plan and selected visual prompts |
| Voice | Existing Sarvam ASR/TTS integration becomes a voice capability package; it never receives extra write permissions |
| CVAT integration | Official CVAT Python SDK high-level API first, low-level API only where needed; all credentials held by a connection broker |
| Worker topology | CPU control plane + asynchronous CPU and GPU worker pools |
| AWS runtime | ECS/Fargate for stateless control services; ECS on EC2 GPU capacity provider for CUDA workers |
| Durable data | RDS PostgreSQL, S3 object/evidence store, SQS job queues; Redis only for cache/ephemeral coordination where justified |
| Local runtime | Same worker protocol and agent packages via Docker Compose initially, then Helm/Kubernetes for enterprise |
| Local qualification | Models, policies, schemas and benchmark receipts are approved centrally and shipped as signed manifests; no customer-side training or repeated model evaluation |
| Safety | Local runtime enforcement is mandatory even when offline. It is part of the signed runtime, not an optional cloud service |

### Important distinction: no local training/evaluation does not mean no local guardrails

Customers must not have to train, fine-tune, benchmark or invent security rules to install CVAT-HARNESS. We qualify model/backend versions centrally and ship them with immutable digests, compatibility declarations, license details and signed benchmark receipts.

However, the installed runtime must still enforce tenant/project scope, task/frame bounds, tool allow-lists, model allow-lists, concurrency/resource limits, approval gates and audit receipts locally. These protections must work when disconnected from AWS. They are shipped with the runtime and policy bundle; they are not delegated to an LLM or a cloud-only service.

## 3. Agent catalogue and capabilities

An agent is a bounded specialist with a declared input contract, output contract, model requirements, tool allow-list, permissions, resource profile and execution compatibility. A model does not itself become an agent. The orchestrator owns task assignment and state transitions.

### A. Mission / Run Orchestrator

**Purpose:** Turn a user goal into a bounded workflow and coordinate specialists.

Capabilities:
- Normalize typed and voice-confirmed goals.
- Resolve project/task/job/frame context.
- Select the execution target (AWS worker, connected local runner, or local standalone).
- Build a typed plan and DAG; split large videos into resumable chunks.
- Assign specialist agents and choose approved model/backend versions.
- Track checkpoints, leases, retries, cancellation and budgets.
- Request clarification when scope, target or operation is ambiguous.

Restrictions:
- Cannot directly create or edit CVAT annotations.
- Cannot invoke hidden human-only approval/write/undo functions.
- Cannot widen project, task or frame scope.
- Cannot change its own policy or model allow-list.

### B. Voice / Intent Agent

**Purpose:** Convert multilingual speech into an explicit task intent and conversational clarification.

Capabilities:
- Push-to-talk and later streaming speech input.
- Automatic language detection and code-mixed transcription.
- Preserve numbers, negation, directions, labels, IDs and frame ranges.
- Return a structured intent with target description, action, scope, constraints and uncertainty.
- Speak a concise plan/progress result in a configured locale.
- Request clarification instead of guessing.

Backend choices:
- Saaras ASR and Bulbul TTS already have an initial hosted adapter in the voice branch.
- Local ASR/TTS can be installed as optional model packs for disconnected use.
- Speech does not have its own tool permissions. It passes a confirmed intent to the orchestrator.

### C. CVAT Context Agent

**Purpose:** Ground all work in authoritative CVAT context.

Capabilities:
- Read organization/project/task/job metadata, frame bounds, frame rate, dimensions and label schema.
- Read existing annotations and track IDs.
- Resolve label names/IDs and label attributes.
- Load approved project guidelines and exemplars.
- Detect stale context, expired credentials and permission mismatch.
- Produce a context/evidence snapshot pinned to the run.

Restrictions:
- Read-only.
- Browser cookies are never copied to the backend.
- CVAT credentials are looked up by secret reference from the server-side or local credential store.

### D. Scene / Visual Grounding Agent (VLM optional)

**Purpose:** Resolve natural visual references such as “the second red component from the left”.

Capabilities:
- Describe the active frame and candidate objects.
- Ground relative descriptions, visual attributes, part/whole relationships and scene context.
- Return candidate regions with evidence coordinates and uncertainty.
- Ask the user to select when multiple targets are plausible.

Backends:
- Cloud: approved hosted VLM endpoint (Bedrock or an approved OpenAI-compatible serving endpoint).
- On-prem: optional local VLM model server (for example, a centrally packaged Qwen-VL-family model if its hardware and license are approved).
- **No-VLM mode:** disabled cleanly. User selection, labels, text prompts, task context and deterministic geometry remain available. The system must never pretend it performed visual-language grounding when it did not.

### E. Detection and Segmentation Agent

**Purpose:** Find objects and produce pixel geometry.

Capabilities:
- Text-prompted open-vocabulary instance segmentation.
- Point, box and mask prompted segmentation.
- Batch frame inference and multi-object proposal.
- Return one mask per instance, tight bounding box, score and backend provenance.
- Handle negative prompts/no detections explicitly.
- Refine masks from user points/boxes and approved exemplars.

Backend plan:
- Primary: SAM 3.1 local inference on AWS GPU workers.
- Optional managed API adapter for baseline experiments only; customer data policy must explicitly permit external processing.
- Alternative local/edge backends: SAM 2, detector+segmenter combinations, and lighter segmentation models selected by a model profile.
- No MCP server. The agent calls typed Python backend methods through the harness registry.

### F. Video Tracking Agent

**Purpose:** Maintain object identity and mask continuity through video.

Capabilities:
- Seed from a mask, box, point or user selection.
- Propagate masks forward/backward over authorized frame ranges.
- Use temporal memory and object IDs.
- Detect lost tracks, occlusion, scene cuts and reappearance.
- Produce per-frame track confidence and explicit gaps.
- Reinitialize from a SAM segmentation proposal when a lightweight tracker drifts.

Backend choices:
- SAM 3.1 Object Multiplex for joint multi-object mask tracking.
- Pixel/optical-flow and lightweight trackers for low-resource and gap-bridging modes (e.g. KLT/CSRT/RAFT-family implementation after license/performance review).
- Tracking must preserve stable IDs across chunk boundaries using durable checkpoints and overlap windows.

### G. Geometry / Annotation Composer Agent

**Purpose:** Convert vision outputs into clean, valid CVAT annotation geometry.

Capabilities:
- Mask → CVAT mask representation.
- Mask → contour/polygon conversion with topology-aware simplification.
- Polygon → mask rasterization for verification.
- Tight box generation, polygon winding/closure, duplicate and self-intersection checks.
- Preserve holes or use mask output when polygon conversion would destroy topology.
- Convert frame-local shapes into track-aware annotations and CVAT frame/track semantics.
- Attach source, model version, run ID, track ID, confidence and review attributes.

This agent is deterministic geometry code first; it does not require an LLM/VLM.

### H. Verification / QA Agent

**Purpose:** Catch bad geometry and temporal mistakes before human review.

Capabilities:
- Geometry bounds, shape validity and minimum-area checks.
- Mask/polygon consistency and topology checks.
- Temporal jitter, drift, disappearance, ID switches and track fragmentation detection.
- Class/label membership against the CVAT schema.
- Confidence calibration and disagreement routing.
- Optional independent VLM review.
- Generate per-chunk evidence, uncertainty reasons and unresolved frame lists.

A verifier cannot convert an uncertain result to accepted purely because a planner requested it.

### I. Project Memory / Exemplar Agent

**Purpose:** Reuse only approved, project-scoped annotation knowledge.

Capabilities:
- Retrieve approved examples and guidelines by project/class.
- Store accepted exemplars and reviewer corrections with provenance.
- Keep draft guidelines separate from approved guidelines.
- No cross-tenant or cross-project learning by default.
- No autonomous promotion of a model, class map or guideline.

### J. Review / Evidence Agent

**Purpose:** Prepare a concise explanation of what will be written and why.

Capabilities:
- Render proposed masks/polygons and tracking trails.
- Show uncertain frames, unresolved areas and model disagreements.
- Produce chunk-level evidence manifests and digests.
- Explain changes in the annotator's language.
- Collect approve/reject/edit actions through human UI only.

## 4. Internal backend tool surface (not MCP)

The model/agent sees only tools explicitly published by the capability registry. Tools are normal backend functions with typed inputs/outputs, execution budgets, evidence and audit receipts.

Initial tool families:

| Family | Tools | Mutability |
|---|---|---|
| Context | `get_project_context`, `get_job_context`, `get_frame`, `get_labels`, `get_existing_annotations` | Read-only |
| Vision | `describe_frame`, `segment_frame`, `detect_instances`, `refine_mask` | Compute-only |
| Tracking | `start_track`, `propagate_track`, `reinitialize_track`, `close_track` | Compute-only |
| Geometry | `mask_to_polygon`, `polygon_to_mask`, `simplify_geometry`, `validate_geometry` | Compute-only |
| QA | `verify_chunk`, `compare_temporal_consistency`, `score_uncertainty` | Read/compute |
| Memory | `retrieve_project_exemplars`, `retrieve_approved_guidelines` | Read-only |
| Review | `prepare_chunk_preview`, `get_evidence_manifest` | Read-only |
| Human actions | `approve_chunk`, `reject_chunk`, `write_approved_chunk`, `undo_verified_mutation` | Human-only |

The LLM may request a compute/read tool. The dispatcher checks its closed registry, specialist role, authorization, schema, resource budget, output schema and audit policy. Human-only actions are not included in the planner's tool list.

## 5. Real worker backend — required shape

The current `run_worker.py` placeholder constructs `MockCVAT` and an empty proposer. That is not a production worker. Replace it with a real runtime; do not extend the placeholder into a production claim.

### Worker job envelope

Every job must carry:
- Protocol version, job/run IDs, tenant/project/task/job references.
- Authorized frame interval and label-schema snapshot digest.
- User-confirmed intent and validated plan.
- Execution target (cloud/local/standalone).
- Required agent IDs and capability versions.
- Model artifact IDs, versions, digests and resource profile.
- Policy bundle digest and approval mode.
- Idempotency key, lease/fencing token, trace ID and deadline.

### Worker lifecycle

1. Lease job; verify message signature, lease/fencing token and protocol version.
2. Load tenant/project/job scope and signed policy bundle.
3. Resolve CVAT connection and credential reference from the appropriate secret provider.
4. Select an installed, approved backend set; never auto-download a model.
5. Stream video frames in bounded chunks; do not load full videos into memory.
6. Run the agent DAG: context → visual grounding if configured → segmentation/detection → tracking → geometry → QA.
7. Persist masks and intermediate artifacts to object storage; persist small summaries, digests and checkpoints in Postgres.
8. Produce immutable, reviewable chunks and evidence receipts.
9. Pause for human approval. No agent or worker can approve its own output.
10. After approval only: perform the CVAT write, read back annotations, verify semantic equality and issue a receipt.
11. On timeout or uncertain write outcome, enter reconciliation. Never blindly retry a mutation.
12. Ack only after a durable terminal/checkpoint state; nack/requeue idempotently on recoverable compute failures.

### Split the worker pools

- CPU control/coordination workers: decode planning, job validation, geometry conversion, indexing, evidence generation, low-resource tracking.
- GPU inference workers: SAM 3.1, detector/segmenter, optional VLM and heavy optical-flow models.
- Voice workers: ASR/TTS endpoints or local speech processes, isolated from CVAT credentials.
- Reconciliation workers: readback and mutation recovery, separate from model inference.

The API/control plane must not own the long-lived GPU model process.

## 6. Portable execution model

One agent package, three runtime placements:

### Cloud-managed
- Control plane and workers hosted on AWS.
- API leases work to AWS CPU/GPU pools.
- Model weights are staged in controlled artifact storage and cached on worker volumes.
- Tenant data and inference remain inside the chosen AWS deployment boundary, except for explicitly approved external model APIs.

### Connected local runner (the bridge to on-prem)
- Customer installs CVAT-HARNESS Runtime on a workstation or private GPU server.
- Runner registers with an organization using a one-time enrollment token and obtains a device identity/certificate.
- Runner makes outbound mTLS connections only; no inbound port or browser-cookie access is required.
- Cloud control plane can assign the job to `local_runner`; the cloud sends the signed job envelope and model/policy manifest, not arbitrary shell instructions.
- The runner downloads only approved model artifacts or uses pre-staged artifacts, executes locally, and uploads evidence/proposals. Large media can be read through a customer-side CVAT connector or mounted storage.
- The customer can set a policy that prohibits media or model egress and requires all inference on the local runner.

### Fully on-prem / disconnected
- Install the same API, Postgres, object store, queue and worker containers in the customer's infrastructure.
- Import signed agent/model/policy bundles through an offline admin workflow.
- Local licensing/entitlement and policy verification must work without contacting AWS.
- Updates are promoted through signed release bundles with rollback support.
- Optional VLM/LLM/ASR/TTS components can be omitted; vision segmentation/tracking still work through installed non-VLM backends.

The local runner is an execution runtime, not a different product and not a thin remote call proxy. The same protocol, checkpoints, tool schemas, agent versions and evidence contract are used in every placement.

## 7. AWS full-stack target

### Recommended first deployment: ECS, not EKS

For the initial product deployment, use ECS because the platform currently has a small set of containerized services and a single AWS region. Avoid adding Kubernetes control-plane overhead before measured need. EKS/Helm becomes an enterprise/on-prem packaging path later.

| Layer | AWS service / artifact | Responsibility |
|---|---|---|
| DNS/TLS/edge | Route 53 + ACM + ALB | Public HTTPS ingress and TLS termination |
| Control API | ECS Fargate service | Auth, tenant/project API, agent/worker registry, job creation, run/event APIs |
| CPU workers | ECS Fargate or EC2 capacity provider | Preprocessing coordination, geometry, QA and evidence |
| GPU workers | ECS on EC2 GPU capacity provider | SAM 3.1, detector/segmenter, video tracker and optional VLM |
| Queue | SQS + dead-letter queues | Durable job and stage dispatch; database remains authoritative |
| Database | RDS PostgreSQL | Tenants, policies, jobs, agent/model manifests, run state, chunks, audit |
| Object/media store | S3 | Source references, bounded frame chunks, masks, polygon artifacts, checkpoints, receipts, signed bundles |
| Secrets | Secrets Manager + KMS | CVAT credentials, provider keys, database credentials and encryption |
| Container artifacts | ECR | Versioned API, CPU-worker, GPU-worker and local-runner images |
| Observability | CloudWatch + OpenTelemetry/X-Ray | Logs, traces, per-agent latency, queue delay, GPU memory/utilization, failure budgets |
| Cache/ephemeral | ElastiCache Redis (optional) | Presence, short-lived cache, event fanout; not sole durable job state |
| Network | VPC private subnets, security groups, VPC endpoints/NAT | Keep databases, buckets and workers private; restrict egress |

GPU tasks must use EC2-backed ECS capacity providers; ECS supports GPU resource declarations and GPU-optimized container instances. Start with one bounded pilot pool and autoscale from queue depth and GPU utilization; choose the actual G6/G6e/P-series size only after SAM 3.1 VRAM and throughput tests in the target region. Do not reserve a multi-H100 fleet before capacity testing. [AWS ECS GPU task guidance](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ecs-gpu.html)

### AWS service boundaries

- Public API and tenant control stay stateless and separate from the GPU pool.
- GPU worker tasks receive only a queue lease, short-lived access to the relevant artifacts and scoped CVAT credentials.
- GPU workers cannot read secrets for another tenant.
- S3 objects use tenant/project/run prefixes, private access, encryption and lifecycle policies.
- The Postgres schema remains tenant-owned with explicit organization/project keys and production RLS.
- Model registry entries and model deployment assignments are distinct: a registered model is not automatically deployed or enabled for every tenant.
- A worker pool may host several model services, but per-tenant allowed model policies determine use.

### Region and budget

Initial AWS target: **ap-south-1 (Mumbai)** if the customer/data-residency contract permits it. Confirm actual GPU instance availability, service quotas, endpoint support and per-model VRAM in that region before provisioning. Keep GPU capacity at zero in development when not running tests; use a small, explicitly capped on-demand pilot pool for live tests. Measure cost per video minute, per segmented frame and per accepted annotation before setting production minimum capacity.

## 8. Model and runtime packaging

A signed model manifest must include:
- Model ID and immutable version/commit.
- SHA-256 of weights/artifact and container image.
- License identifier, source, terms URL and redistribution permission.
- Supported tasks/modalities, precision, quantization and device constraints.
- Minimum and peak VRAM/RAM, batch size and max parallel sessions.
- Supported runtime/API versions and hardware architecture.
- Central benchmark receipt: dataset/version, metrics, evaluation commit and approval status.
- Safety restrictions and data-egress requirements.

Do not bundle SAM 3.1 weights or distribute them before license review. The official repository uses Meta's SAM License; redistribution is governed by that license and has additional use restrictions. Access to model checkpoints is gated through Hugging Face. The local runtime must import approved, access-authorized model artifacts and verify their digest. [SAM 3 license](https://github.com/facebookresearch/sam3/blob/main/LICENSE) · [SAM 3.1 release notes](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)

### Hardware profiles

| Profile | Target | Enabled execution |
|---|---|---|
| CPU-only | Basic laptop / VM | Context, deterministic planner, geometry QA, lightweight optical-flow/tracker, optional remote inference only if policy permits |
| Edge GPU | 6–12 GB VRAM | Lightweight detector/segmenter and pixel tracker; SAM 3.1 only after explicit VRAM qualification |
| Workstation GPU | 16–24 GB VRAM | Selected local vision models and bounded image/video inference |
| Server GPU | 24–48 GB VRAM | SAM 3.1 image/video workers, several concurrent jobs after benchmarking |
| Multi-GPU | 80 GB+ or multiple cards | High-throughput SAM 3.1 Object Multiplex / model serving, optional VLM inference |

These are planning profiles, not promises that every model fits. The runtime probes device capacity and chooses only a manifest-compatible backend; it never silently downloads or changes precision.

## 9. Cloud-first rollout

### Gate 0 — Platform contracts (first)
- Agent catalogue and capability manifests.
- Versioned job envelope and environment/capability handshake.
- Internal typed tool registry with no MCP dependency.
- Model registry and deployment registry separated.
- Geometry contract supports masks/polygons/boxes.
- Worker protocol, heartbeat, lease, checkpoint, retry and evidence contracts.

### Gate 1 — Real vision backend
- Implement SAM 3.1 backend interface and internal tools for image/video segmentation and prompt refinement.
- Add deterministic mask validation, mask-to-polygon conversion and CVAT-compatible mask encoding.
- Add fake-backend tests and a GPU smoke test.
- Verify model license and checkpoints before packaging.

### Gate 2 — Real worker
- Replace MockCVAT/empty proposer worker startup with runtime configuration and tenant-aware CVAT connector.
- Implement bounded streaming frame reader, CPU/GPU worker roles, lease fencing, resumable checkpoints, artifact persistence and reconciliation.
- Wire agent specialist functions into ToolDispatcher.
- Execute synthetic fixture first, then a live CVAT Cloud job with read-only rehearsal.

### Gate 3 — AWS pilot
- Terraform/IaC: VPC, RDS, S3, SQS/DLQ, ECR, Secrets Manager/KMS, ECS API, CPU workers and one GPU pool.
- Deploy a single region with strict budget caps and zero public database access.
- Run a live job end-to-end: selection → SAM3.1 mask → tracking → polygon/mask QA → human review → CVAT draft write → readback/receipt/undo.
- Measure 1–2 annotators first; load-test 5, 10 and 30–40 separately. Never infer capacity from the small test.

### Gate 4 — Portable local runner
- Package worker runtime and model manifest as signed OCI/offline bundle.
- Add device registration, outbound mTLS, model cache, local credentials and policy snapshot.
- Test local execution while cloud control plane is reachable, then with internet disconnected.
- Same test vectors and accepted-output contracts as cloud.

### Gate 5 — On-prem enterprise
- Docker Compose for single node; Helm/Kubernetes for multi-node.
- Support local S3-compatible object storage, PostgreSQL, queue, GPU workers, optional local LLM/VLM/ASR/TTS.
- Air-gap artifact import, signed updates, backup/restore, local audit export and version rollback.

## 10. Acceptance criteria

A capability is not “done” because a class or wrapper exists. Each gate requires:

1. Contract tests with fake backends.
2. Integration tests against the real installed SDK/model version.
3. Deterministic synthetic video fixtures covering motion, occlusion, scene cuts, re-entry and empty detections.
4. Frozen, human-reviewed reference frames and track IDs; evaluation fixtures are not reused for tuning.
5. Geometry tests: IoU/Dice, contour validity, polygon simplicity, mask round-trip and temporal flicker.
6. A full CVAT Cloud job with exact label mapping, no unintended writes, successful readback and undo.
7. Repeat with a local runner using the same bundle and compare identical request/output digests where deterministic.
8. Record throughput (frames/s), p50/p95 latency, VRAM peak, failure/retry rate, accepted proposal precision/recall and cost per accepted frame.
9. Zero unauthorized writes, zero cross-tenant access and zero queued ambiguous/out-of-scope commands.

## 11. Immediate implementation sequence

1. Land the agent catalogue and capability/runtime contracts.
2. Implement the SAM 3.1 image/video backend wrapper as normal backend Python functions.
3. Wire segmentation/tracking/geometry handlers into the existing specialist tool registry.
4. Introduce an actual configured worker factory and tenant-scoped CVAT adapter; remove MockCVAT/empty proposer from production worker entry point.
5. Expand proposal and writeback records from box-only JSON to typed geometry with masks/polygons.
6. Add a worker image profile for Python 3.12 + pinned PyTorch/CUDA/SAM 3.1 and keep the API image lean.
7. Add IaC for AWS once the real worker runs locally against test fixtures.
8. Deploy cloud pilot; only after its receipt and benchmark pass, package the exact same worker and agent capabilities for local installation.

**Do not start by deploying a large AWS GPU cluster.** Build the runtime and real worker contract first, prove SAM 3.1 and CVAT end-to-end on one bounded job, then provision the smallest GPU pool that meets measured latency and VRAM requirements.
