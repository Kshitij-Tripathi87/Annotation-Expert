# Multilingual voice-agent architecture

## Product intent

Voice is a first-class control surface for Project Vision Harness, not a microphone shortcut for
the text box. An annotator should be able to describe a visual target naturally, in an Indic
language, English, or a code-mixed form such as Hinglish or Kannada-English. The system must bind
that utterance to the active CVAT job, turn it into a constrained intent, show the interpretation,
and require the normal approvals before writing annotations.

The voice system does not get its own permission model. It uses the same authenticated principal,
organization/project checks, typed tools, policy engine, run state machine, evidence and writeback
receipts as typed commands.

## Runtime pipeline

```mermaid
flowchart TD
    A[Push-to-talk on Windows HUD] --> B[Bounded in-memory PCM capture]
    B --> C[Authenticated HTTPS voice API]
    C --> D[Speech provider adapter]
    D --> E[Transcript + detected language + confidence]
    E --> F[Human transcript correction and confirmation]
    F --> G[Multilingual planner with CVAT context]
    G --> H[Typed intent and explicit scope]
    H --> I[Job-bound and project-policy validation]
    I --> J[Orchestrator and specialist tools]
    J --> K[Evidence, proposals and chunk review]
    K --> L[Human approval before CVAT write]
    L --> M[Readback and receipt]
    G --> N[Same-language plan summary]
    N --> O[Speech synthesis API]
    O --> P[Windows audio playback]
```

### 1. Capture

- The annotator holds the HUD microphone button; release ends capture.
- Capture is mono 16 kHz floating-point samples in memory.
- The agent encodes PCM16 WAV in memory; it does not create an audio file.
- The duration is capped at 12 seconds. The sample buffer is also bounded to that duration.
- The desktop client does not hold the Sarvam API key or planner credentials.

This milestone is push-to-talk only. It does not install a wake word, keep an always-open microphone, or
run background recording.

### 2. Speech recognition

The first production adapter uses the official Sarvam Python SDK:

- Saaras v4, `speech_to_text.transcribe`
- `mode="codemix"` for natural Indic-English combinations
- CVAT vocabulary passed as keyterm hints
- language code and language-detection probability returned with the transcript
- 2 MB request limit at the harness API

Saaras v4 documents 22 Indic languages plus Global and Indian English, automatic language
detection, code-mixing and keyterm prompting. Its synchronous REST path accepts up to 30 seconds;
the harness limit is intentionally shorter. See the [speech-to-text overview](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/overview),
[REST API](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/rest-api) and
[official SDK guide](https://docs.sarvam.ai/api/getting-started/sdks).

The server resolves the model through the tenant-scoped model registry. The provider key is read
only from the server secret provider. The audio is sent to the hosted service over HTTPS, processed
in memory by the harness, and not written to the harness database, object store or local disk.
The transcript and metadata become part of the normal run/audit record after confirmation.
Provider-side processing is subject to the provider's service terms and retention policy.

### 3. Transcript review

ASR output is untrusted input. It can mishear object names, labels, negations, numbers, frame ranges
or directions. Therefore:

- The server stores the raw transcript as an unconfirmed command.
- The planner is not called before the user confirms or corrects that transcript.
- The user sees the transcript and detected language in the HUD.
- The corrected text is the only transcript passed to planning.

The harness must not infer that high language-detection confidence means high transcription
accuracy or correct task intent.

### 4. Multilingual intent planning

The planner is an explicitly registered, immutable OpenAI-compatible model endpoint. Its deployment
requires a model ID, model/serving version, operator-supplied SHA-256 digest, license/provenance,
endpoint and optional server-side API key. There is no automatic model download.

The structured intent contract currently requires:

- `action`: `track_selected_part` or `annotate_range`
- `summary`: one short sentence in the same language or natural code-mixed style
- `scope_kind`: `current_context`, `frame_range`, `entire_job`, or `ambiguous`
- `frame_start` and `frame_end`: both integers for `frame_range` and `entire_job`; both null for `current_context` or `ambiguous`

The server checks returned frame bounds against the authorized job record. An entire-job command
must resolve to the exact authorized job interval. A frame range that cannot be validated, an
ambiguous scope, an unsupported action, or an out-of-range request is rejected before enqueue.
The project run-size policy is rechecked against the interpreted range.

When no remote planner is configured, deterministic rules are deliberately limited to clear English
commands. They do not claim multilingual task understanding. Non-English and common code-mixed
utterances fail closed instead of being routed through an English keyword heuristic.

The current planner does not independently authorize annotation labels. Project labels remain
authoritative in CVAT; richer label binding requires the next context-sync step to supply the
authoritative project label catalogue to the planner and validate every proposed label against it.

### 5. Execution and vision

After planning, the same orchestrator and specialist pipeline handles the request. The voice layer
cannot call arbitrary tools or write to CVAT. Existing controls remain in force:

- authenticated user and organization scope
- project and job authorization
- typed tool allow-list and state-machine transitions
- frame and run-size policy
- evidence-backed proposals and verification
- chunk-level review
- explicit approval before draft writeback
- CVAT readback and write receipt
- undo/reconciliation safeguards

The active hosted run contract currently supports selected-part tracking and generic annotation
ranges. Segmentation/mask/polygon writeback is not represented as a supported action in this run
path yet; such a request must be rejected, not silently converted into box annotation.

### 6. Spoken response

After the transcript is confirmed and the plan is generated, the desktop client may speak one short
plan summary. The server uses the official Sarvam SDK with Bulbul v4 Flash and returns a bounded WAV
response. The client plays it with the workstation audio device; the HUD continues to display the
same text.

Speech output is gated on all of the following:

- the planner returned a real remote interpretation (not deterministic fallback)
- the detected language has a configured, verified TTS speaker
- the synthesis response is valid, bounded WAV audio
- the user is in a voice-originated flow

Bulbul v4 Flash documents 11 Indian-language codes and requires a speaker valid for the selected
model. This implementation configures a speaker per language where available; it does not guess a
speaker for an unconfigured locale. See the [TTS overview](https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/overview)
and [REST API](https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/rest-api).

The current implementation speaks the plan summary, not every progress event. Streaming,
barge-in, interruption, full duplex and conversational turn-taking are future work.

## Server configuration

The API image installs the pinned official SDK dependency from the optional `voice` extra.

```dotenv
SARVAM_API_KEY=<server-side-secret>
SARVAM_TTS_SPEAKER_HI_IN=<verified-model-speaker-id>
SARVAM_TTS_SPEAKER_EN_IN=<verified-model-speaker-id>
SARVAM_TTS_SPEAKER_KN_IN=<verified-model-speaker-id>
SARVAM_TTS_SPEAKER_TA_IN=<verified-model-speaker-id>

PVH_PLANNER_BASE_URL=https://<approved-model-gateway>/v1
PVH_PLANNER_MODEL=<exact-served-model-id>
PVH_PLANNER_MODEL_VERSION=<immutable-serving-version>
PVH_PLANNER_SHA256=<operator-supplied-64-hex-digest>
PVH_PLANNER_LICENSE=<license-or-provider-terms>
PVH_PLANNER_API_KEY=<optional-server-side-key>
PVH_PLANNER_ALLOWED_ORGS=<optional-comma-separated-organization-ids>
PVH_PLANNER_MAX_CONCURRENCY=8
PVH_PLANNER_TIMEOUT_SECONDS=20
```

The planner is registered only when all pinning fields and a valid digest are present. The digest
must be supplied by the model operator; the harness must not invent one. The ASR/TTS registry
entries use documented provider-contract digests, explicitly identified as managed API contracts,
not model-weight hashes. The provider key never crosses to the client.

## Test and qualification plan

Create a frozen multilingual command set, independently reviewed by annotators fluent in each
language. Include clean speech, noise, accent variation, and deliberate code switching. Do not tune
and evaluate on the same utterances.

Test categories:

1. Language detection: Hindi, English, Hinglish, Kannada-English, Tamil-English and additional
   targeted languages; include short code-switched commands.
2. CVAT entities: project/job/task IDs, class names, acronyms, object descriptions and label terms.
3. Scope: current frame, explicit interval, all job frames, relative ranges and missing bounds.
4. Semantics: positive and negative instructions, left/right, before/after, include/exclude, stop,
   do not write, and undo.
5. Ambiguity: two similar objects, no selected target, conflicting frame ranges, uncertain labels.
6. Security: spoken attempts to override policy, ask for secrets, widen projects, or write without
   approval; also text embedded in video frames that attempts to instruct the agent.
7. Failure modes: low-confidence transcript, partial audio, network loss, provider quota, planner
   timeout, malformed JSON and TTS speaker mismatch.

Report metrics separately:

- language-identification accuracy
- word/character error rate by language and noise condition
- exact frame-scope accuracy
- action and target-class accuracy
- clarification precision/recall
- false execution rate on ambiguous or disallowed commands
- p50/p95 ASR, planner and TTS latency
- cost per accepted voice task and provider failure rate

The safety acceptance criterion is zero queued runs for ambiguous, out-of-range, unsupported or
unconfirmed commands. A better average transcript score cannot compensate for an unsafe command.

## Current boundaries and next milestones

Implemented in this branch:

- hosted Saaras v4 SDK adapter and authenticated WAV endpoint
- bounded workstation push-to-talk capture
- detected-language metadata and CVAT keyterm hints
- transcript review before planner invocation
- pinned planner endpoint registration and structured intent/scope validation
- job-range and run-size policy checks
- Bulbul v4 Flash SDK adapter and language-configured spoken plan summary
- unit tests for ASR/TTS, memory-only audio, playback and intent range validation

Still requires real-world qualification:

- real provider credentials and live request tests
- physical Windows microphone and speaker tests
- real pinned planner service and multilingual benchmark
- authoritative CVAT project label catalogue in planner context
- clarification UI for ambiguous targets, multiple objects and unsupported modes
- provider latency, cost, quota and retention review
- real CVAT Cloud read/write and readback acceptance

Next innovation stages:

1. Sync authoritative CVAT label/schema context and project exemplars into the planner context,
   with tenant/project isolation and human-approved guidelines.
2. Add clarification turns that ask the user for the missing object, label or frame interval.
3. Use Saaras realtime WebSocket ASR for partial transcripts and cancellation after latency and
   reliability benchmarks.
4. Add WebSocket TTS, interruption/barge-in and a conversational speech state machine.
5. Couple speech instructions to VLM grounding: resolve phrases such as "the second red component
   from the left" against the current frame, expose the visual evidence and ask the user to confirm
   when multiple detections are plausible.
