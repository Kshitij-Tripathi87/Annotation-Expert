# Vision Harness

Vision Harness is a local-first foundation for a supervised multimodal desktop
agent.  This repository starts with the execution core described in the
product blueprint: typed task envelopes, explicit agent and tool manifests,
policy gates, bounded plans, independent postcondition verification, and
evidence records.

The repository cloned from the supplied GitHub URL had no commits or files, so
this implementation establishes the first runnable milestone without claiming
that CVAT, Windows UI Automation, voice, or local vision models are already
integrated.

## What is implemented

- `TaskEnvelope` with the lifecycle from `CREATED` through `VERIFYING` to a
  terminal state.
- `AgentManifest` and `AgentRegistry` for capability and tool boundaries.
- `ToolDefinition`, JSON-like argument validation, and a typed dispatcher.
- `PolicyEngine` with denied permissions, approval gates, scoped tools, and an
  emergency stop.
- `Supervisor` with maximum-step budgets, cancellation, structured results, and
  a planner seam that can later be backed by a local model.
- `VerificationEngine` for postconditions that inspect actual tool outputs or
  external application state.
- In-memory and JSONL evidence stores for audit trails.
- A deterministic CLI demo that runs without a model, GPU, desktop, or network.

## Quickstart

Requires Python 3.11 or newer.  No runtime dependencies are required.

```powershell
python -m unittest discover -v
python -m vision_harness demo
```

The demo writes a local proposal marker through a registered tool, records the
tool result and policy/evidence events, and only reports `SUCCEEDED` after the
postcondition confirms the value was actually written.

## Architecture boundary

The model gateway, Windows UI Automation adapter, voice backends, vision
workers, CVAT adapter, and desktop HUD are intentionally separate future
integrations.  They should call the same contracts and dispatcher rather than
receive unrestricted operating-system access.  A model may propose a plan;
the runtime and policy engine decide whether each operation is allowed, and
verification establishes whether it worked.

## Next milestone

The next implementation step is a harmless Windows computer-use qualification
adapter (for example, Notepad) that emits real UI evidence and verifies each
state change.  After that, add a local task store and connect the supervisor to
the first model-backed planner, then qualify vision workers and a disposable
CVAT canary.
