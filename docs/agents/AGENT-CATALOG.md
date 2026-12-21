# CVAT-HARNESS Agent Catalogue

This is the initial capability catalogue. The canonical implementation lives in the backend registry, not in model prompts or MCP manifests.

## Roles and ownership

| Agent ID | Specialist | Main responsibility | Required capability | Optional model |
|---|---|---|---|---|
| `mission_orchestrator` | Orchestrator | Plan DAG, assign specialists, budgets, checkpoint and recovery | `workflow.orchestrate` | LLM planner |
| `voice_intent` | Voice | ASR, language detection, confirmed intent, TTS response | `voice.transcribe`, `voice.intent` | Local/hosted ASR, TTS |
| `cvat_context` | Context | Authoritative CVAT job, frame and label schema | `cvat.read_context` | None |
| `scene_grounding` | Perception | Resolve natural visual references against frame | `vision.describe`, `vision.ground_target` | VLM |
| `vision_segmenter` | Vision | Promptable object proposals and masks | `vision.segment_image`, `vision.segment_video` | SAM 3.1 |
| `video_tracker` | Tracking | Stable IDs, mask propagation, occlusion recovery | `tracking.propagate`, `tracking.reinitialize` | SAM 3.1 Object Multiplex, optical flow |
| `geometry_composer` | Geometry | Mask/polygon/rectangle conversion and validation | `geometry.convert`, `geometry.validate` | None |
| `annotation_verifier` | Verification | Geometry, temporal and label QA | `qa.verify_geometry`, `qa.verify_temporal` | VLM |
| `project_memory` | Memory | Approved project-scoped examples and guidelines | `memory.retrieve` | Embedding model |
| `review_evidence` | Review | Chunk previews, uncertainty and provenance receipts | `review.preview`, `evidence.publish` | VLM summary |

## Hard boundaries

- The orchestrator is the only component allowed to advance the run workflow.
- Specialists return typed data; they do not call other specialists or write to CVAT.
- Tool execution occurs only through the backend ToolDispatcher and its closed registry.
- Model outputs are untrusted proposals. Model output cannot change the allowed tools, identity, tenant, project, job, frame interval or policy.
- CVAT writeback, approval and undo are separate human-controlled services.
- Voice has no additional authority relative to typed input.
- VLM is optional; the agent definition must declare which capabilities degrade gracefully without it.
- Segmentation and tracking are separate capabilities, even when SAM 3.1 can provide both. This lets the runtime switch a tracker without rewriting the agent.

## Runtime capability profiles

### Cloud vision profile
- SAM 3.1 image/video model.
- Optional VLM for natural-language visual grounding.
- GPU-backed detector and tracker.
- Centralized approved ASR/TTS and planner endpoints.
- Geometry and verification code local to CPU worker.

### Local no-VLM profile
- SAM 3.1 only if the device is qualified and the model artifact is licensed/imported.
- Otherwise an approved lightweight detector/segmenter or selected-region mask backend.
- Pixel tracker/optical-flow for low-resource propagation.
- Deterministic intent schemas; user selection and explicit text prompts.
- Deterministic geometry and QA.
- Optional local ASR/TTS model pack.
- No network requirement after installation, except configured CVAT access.

### Local multimodal profile
- Local SAM 3.1 plus a compatible local VLM and local speech models.
- Same versioned agent definitions and policy pack as cloud.
- No retraining or manual evaluation required at install time; central model certification is verified from signed receipts.
