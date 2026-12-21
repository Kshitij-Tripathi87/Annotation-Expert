# Portable Multi-Agent Architecture (`Project-Vision-Harness`)

Provider-neutral, cloud-agnostic annotation harness designed to qualify on AWS and run identically on-premises (Linux/Kubernetes GPU servers + Windows annotator HUD) with zero permanent cloud or LLM lock-in.

## Operating modes
- **Mode A (`mode_a_no_vlm`)**: Offline concept-prompted or seeded segmentation & tracking without any LLM or VLM (`workers/portable_sam3_worker.py`). Generates tight bounding boxes, lossless row-major RLE masks, and fidelity-checked polygons directly from masks (`geometry.py`).
- **Mode B (`mode_b_llm_assisted`)**: Text LLM (Amazon Bedrock or local vLLM) compiles commands into validated tool requests (`server/agent_loop.py`), while dedicated vision workers execute perception, segmentation, and tracking.
- **Mode C (`mode_c_multimodal`)**: Optional VLM (`describe_frame`, `verify_proposal`) assists with scene grounding, classification checks, and review evidence.

## Internal tool harness (no MCP required)
All tools execute directly inside `ToolDispatcher` (`server/tool_dispatcher.py`, `server/specialists.py`) with strict Pydantic schemas, org/project/RBAC enforcement, per-call timeouts, idempotency, and a hard `agent_callable=False` barrier on `approve_chunk`, `write_approved_chunk`, and `undo_verified_run`.

Ported geometry & portable-worker capabilities from `CVAT-Harness` (`cb0244530333`) and cross-platform hardened:
- Lossless RLE (`encode_mask_rle` / `decode_mask_rle`) and hole/disconnect-aware polygon extraction (`mask_to_polygon` returns `None` when holes or multiple regions exist so details are never silently dropped).
- `CheckpointPin` digest + license verification before execution.
- Manifest & frame SHA-256 verification, EXIF normalization checks, and pixel budgets.
- Cross-platform exclusive journal locking (`msvcrt` on Windows, `fcntl` on POSIX).
- Pause, resume, 2,000+ frame windowed streaming, and divergent-replay blocking.

## Current limitations (honest accounting)
- Actual `sam3` / `sam3.1` CUDA GPU inference requires installing SAM3 weights, CUDA PyTorch, and running on a single-GPU worker host (`require_single_gpu=True` in production). All local verification runs use fixture backends over real JPEG manifests.
- Production PostgreSQL, Redis, MinIO, AWS Bedrock/AgentCore, and live CVAT Cloud canary qualification remain subsequent staging steps.
