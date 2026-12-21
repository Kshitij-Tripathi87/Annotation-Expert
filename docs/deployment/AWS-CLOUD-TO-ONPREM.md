# CVAT-HARNESS AWS → Local → On-Prem Deployment Blueprint

## Deployment targets

The system exposes one deployment protocol with an execution-location setting:

- `cloud`: AWS workers execute the job.
- `local_runner`: a registered workstation/server executes locally, while AWS may coordinate the run.
- `standalone`: an on-prem control plane and workers operate together.
- `disconnected`: standalone mode with offline signed bundle updates and no cloud dependency.

This prevents a cloud-only agent from being recreated later. Cloud and local installations run the same signed runtime image, agent catalogue, worker protocol and model manifest format.

## AWS service topology

```mermaid
flowchart TB
  User[HUD / Web Workspace / CLI] --> ALB[Route 53 + ACM + ALB]
  ALB --> API[ECS Fargate API + Control Plane]
  API --> RDS[(RDS PostgreSQL)]
  API --> SQS[SQS Queues + DLQ]
  API --> S3[(S3 Media / Masks / Evidence / Bundles)]
  API --> SM[Secrets Manager + KMS]
  SQS --> CPU[ECS CPU Workers]
  SQS --> GPU[ECS EC2 GPU Capacity Provider]
  GPU --> SAM[SAM 3.1 / Detector / Video Tracking]
  CPU --> QA[Geometry / Verification / Evidence]
  SAM --> S3
  QA --> RDS
  QA --> S3
  CPU --> CVAT[Scoped CVAT SDK Connector]
  GPU --> CVAT
  Local[Customer Local Runner] <--> |Outbound mTLS / leased jobs| API
  Local --> LocalGPU[Local SAM / Tracker / Geometry]
  LocalGPU --> CVATLocal[Customer CVAT / Media]
  LocalGPU --> |proposal + receipts| S3
```

The diagram is a logical view; the local runner path can be configured so source media and proposals never leave the customer network.

### Service selection

| Purpose | AWS choice | Notes |
|---|---|---|
| API/control plane | ECS Fargate | Stateless containers; no GPU dependencies |
| Durable jobs | SQS FIFO + DLQ | Idempotency and checkpoints remain in Postgres |
| Database | RDS PostgreSQL | Tenant isolation, RLS, PITR and backups |
| Media and evidence | S3 | Versioned objects, KMS, lifecycle rules |
| GPU inference | ECS on EC2 GPU capacity provider | GPU task placement; not Fargate |
| Secrets and encryption | Secrets Manager + KMS | Tenant CVAT credentials are secret references |
| Images | ECR | Separate API, CPU worker, GPU worker and local runner |
| Metrics/logging | CloudWatch + OpenTelemetry | Trace each run/stage/tool/model |
| Cache | ElastiCache Redis if needed | Not source of truth for durable run state |
| IaC | Terraform | Environment-specific configuration and budget guardrails |

ECS supports GPU-backed tasks on EC2 container instances and GPU-optimized AMIs. Start with a single small pilot capacity provider; size the instance only after measuring SAM 3.1 peak VRAM and video throughput. The first worker entry point can consume either SQS FIFO in AWS or Redis in local/on-prem deployments. [AWS ECS GPU docs](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ecs-gpu.html)

## Container profiles

1. **API image:** Python application + FastAPI + database/queue clients. No CUDA, PyTorch or SAM package.
2. **CPU worker image:** CVAT SDK, OpenCV/video decode, geometry, tracking fallback, QA and evidence.
3. **GPU worker image:** dedicated Python 3.12+ environment, pinned PyTorch/CUDA, SAM 3.1 code and approved backend adapters.
4. **Voice image/service:** ASR/TTS provider adapters or optional local speech runtime.
5. **Local runner bundle:** worker images, control-plane connector, signed policy and model manifests, credential store integration and health/diagnostics CLI.

SAM 3.1's current official repository lists Python 3.12+, PyTorch 2.7+ and CUDA 12.6+ as prerequisites; its current install instructions pin PyTorch 2.10 with CUDA 12.8. Do not install this stack into the lightweight API environment. [SAM 3.1 setup](https://github.com/facebookresearch/sam3)

## Worker placement and media boundaries

- API writes a durable job envelope and dispatches a queue message.
- A worker leases the message, verifies the signed policy/model manifest, and claims the job with a fencing token.
- Cloud worker reads the source using the tenant's scoped CVAT connector or approved S3 object reference.
- Local runner uses its local CVAT connector or mounted media path; it receives no tenant-wide credential.
- Worker emits chunk proposals, masks and evidence artifacts, then stores small metadata/checkpoints in Postgres.
- Human approval is routed to the HUD/workspace; agent code cannot approve or commit its own proposals.
- On approval, writeback uses the same connector and readback/undo contract in whichever runtime owns the job.

## Local runner security and lifecycle

1. Admin creates a deployment/runner registration and a short-lived enrollment token.
2. Local runtime creates a device key pair, registers its public key and receives a device certificate.
3. Runner connects outbound with mutual TLS. Do not expose an inbound customer firewall port.
4. Each lease includes organization, project, job, frame scope, agent versions, model manifest digests, policy digest, lease/fencing token and expiry.
5. Local policy engine verifies the bundle and clamps model, tool, memory, compute, frame, network and storage scope.
6. Runner reads CVAT data locally, runs models locally, and emits proposals/evidence.
7. Customer chooses whether proposals/frames/masks may be uploaded, only digests may leave, or no egress is permitted.
8. Revocation invalidates its device certificate, leases and local credentials.
9. Updates are signed and staged; runtime supports health check, rollback and audit export.

## On-prem packaging

- Single server: Docker Compose bundle with Postgres, S3-compatible storage (or filesystem object store), queue, API, CPU workers and one GPU worker.
- Multi-server: Helm chart with separate CPU and GPU node pools, network policy, persistent volumes and secrets integration.
- Air-gapped: offline bundle containing image digests, agent catalogue, model manifest, policy bundle, SBOM, license notices, signatures and checksums.
- Model weights are not downloaded during installation. They are pre-staged by the administrator through the approved artifact-import path.
- Same agent protocol, job contract, checkpoint semantics and evidence receipts as AWS.

## Cost and capacity controls

- Development: scale GPU pool to zero outside test windows; set AWS budgets, alarms and hard worker concurrency limits.
- Pilot: one bounded GPU worker; record throughput and peak VRAM. Do not provision H100 instances until SAM 3.1 benchmarks show a need.
- Production: scale from queue depth, queue age, GPU utilization and p95 completion time; reserve capacity only if measured SLOs require it.
- Track GPU minutes per video minute, ASR/TTS cost per voice job, storage per annotated frame and cost per accepted annotation.
- Verify GPU instance availability and quotas in ap-south-1 at deploy time; the architecture must allow a region or instance-family override.

## Gates

- G0: signed capability catalogue and worker protocol.
- G1: real SAM 3.1 image/video adapter behind internal tool functions.
- G2: real CVAT connector + CPU/GPU worker; remove MockCVAT/empty proposer from production startup.
- G3: masks/polygons and tracks round-trip to CVAT with human approval/readback/undo.
- G4: AWS IaC and cloud pilot on one real job.
- G5: local runner executes the exact same job/model/policy bundle.
- G6: standalone/on-prem and disconnected deployment.
