# Vision Harness

Vision Harness is a local-first foundation for a supervised multimodal desktop
agent.  This repository starts with the execution core described in the
product blueprint: typed task envelopes, explicit agent and tool manifests,
policy gates, bounded plans, independent postcondition verification, and
evidence records.

The repository cloned from the supplied GitHub URL had no commits or files, so
this implementation establishes the first runnable milestone. CVAT browser
automation is the next integration boundary; the runtime does not claim that a
CVAT instance, browser session, voice backend, or local vision model is already
connected.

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
- A browser session contract with origin scoping and approval-gated browser
  tools.
- An optional Playwright backend supporting Chromium, installed Chrome, Edge,
  Firefox, and WebKit without making Playwright a core dependency.
- A CVAT browser workflow seam for opening a job, inspecting labels and
  proposals, applying an approved proposal, and verifying readback.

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

The model gateway, browser adapter, voice backends, vision workers, CVAT
adapter, and desktop HUD are separate integration boundaries. They should call
the same contracts and dispatcher rather than receive unrestricted operating
system access. A model may propose a plan; the runtime and policy engine decide
whether each operation is allowed, and verification establishes whether it
worked.

## Next milestone: live CVAT in a browser

The browser-backed CVAT workflow is now scaffolded and tested with an
in-memory browser. The next acceptance test must run against a disposable,
real CVAT job. The browser choice remains configurable (Chromium, Chrome,
Edge, Firefox, or WebKit), while the CVAT workflow stays application specific.
The canary should:

1. open an approved CVAT task or job;
2. inspect the task, labels, frame or image context, and current annotations;
3. create an annotation proposal without saving it;
4. show the proposal and require approval before any write;
5. apply the approved proposal through the browser;
6. read the annotation back from CVAT and verify the saved state.

The Playwright adapter records browser action evidence and optional screenshots
for consequential steps. The live canary must add deployment-specific CVAT
selectors or locators, stop on authentication or target-selection failures,
and verify the saved annotation state by reading it back. A disposable CVAT job
is the first real acceptance test.
