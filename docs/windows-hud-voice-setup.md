# Windows HUD and multilingual voice-agent setup

The native PySide6 HUD is a thin, authenticated client. In hosted mode, the Windows process
captures audio and sends a short WAV to the Project Vision Harness API. Speech-provider and
planner credentials remain on the server; the client never receives them.

## 1. Install the workstation

Run in PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel
python -m pip install -e ".[agent,dev]"
```

The `agent` extra installs PySide6, pynput, mss, Faster-Whisper and sounddevice. The microphone
uses PortAudio through sounddevice. Windows microphone privacy settings must allow desktop
applications to access the selected input device.

## 2. Choose the speech path

**Recommended: hosted multilingual voice.** Leave `PVH_WHISPER_MODEL_PATH` unset. The HUD
captures mono 16 kHz audio and encodes PCM16 WAV in memory. It does not load local speech weights.
Audio is sent over authenticated HTTPS to `POST /v1/voice/transcribe`, processed by the hosted
speech provider, and not written to the API's disk or object store. This is a deliberate cloud
processing path: the audio does leave the workstation and is sent to the hosted API/provider.

The initial input provider adapter is Sarvam Saaras v4, with `codemix` mode by default and CVAT terms
sent as keyterm hints. Saaras v4 documents 22 Indic languages plus Global/Indian English,
automatic language detection, code-mixing and keyterm prompting. Its synchronous REST path
supports audio up to 30 seconds; this application caps recording at 12 seconds. See the
[official Speech-to-Text guide](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/overview)
and [Python SDK guide](https://docs.sarvam.ai/api/getting-started/sdks).

The hosted API container installs the official SDK using `pip install -e ".[voice]"` (the Docker
image does this automatically). Configure the provider key only in the server secret environment:

```dotenv
SARVAM_API_KEY=<secret-from-provider-dashboard>
SARVAM_TTS_SPEAKER_HI_IN=shubh_enhi_ads
SARVAM_TTS_SPEAKER_EN_IN=shubh_enhi_ads
# For other Bulbul-supported languages, configure a speaker verified for that language:
SARVAM_TTS_SPEAKER_KN_IN=<verified-kannada-speaker-id>
SARVAM_TTS_SPEAKER_TA_IN=<verified-tamil-speaker-id>
```

Do not put this key in the Windows environment, client config, chat, or Git. The API registers
Saaras and Bulbul models only when this server variable exists. The Bulbul v4 Flash REST API supports
11 documented Indian-language codes and requires an explicit speaker ID valid for the chosen model.
Check `GET /v1/voice/status` using an authenticated annotator token; it reports both ASR readiness
and the exact TTS languages with configured speakers. The HUD disables hosted microphone input when
ASR is unavailable. The default speaker should be verified with representative speakers before
customer rollout.

**Optional local fallback.** To run Faster-Whisper locally, provision a model through your
approved workstation process and set:

```powershell
$env:PVH_WHISPER_MODEL_PATH = "C:\Models\faster-whisper-base"
```

Do not use an English-only model/language setting for multilingual evaluation. The current local
override is retained for offline development, but hosted Saaras is the multilingual default.
Never commit model weights.

## 3. Configure multilingual task reasoning

Speech recognition produces text and language metadata. It is not, by itself, task understanding.
For real multilingual instruction interpretation, register a pinned OpenAI-compatible planner
endpoint on the hosted API. The endpoint must implement `POST <base-url>/chat/completions` and
return a JSON object in the `choices[0].message.content` field. It must understand the requested
Indic and mixed-language instruction set and must be tested against the CVAT command benchmark.

Configure these server-side variables:

```dotenv
PVH_PLANNER_BASE_URL=https://<approved-model-gateway>/v1
PVH_PLANNER_MODEL=<exact-model-id-served-by-gateway>
PVH_PLANNER_MODEL_VERSION=<immutable-model-or-serving-version>
PVH_PLANNER_SHA256=<64-hex-digest-for-the-pinned-model-or-serving-artifact>
PVH_PLANNER_LICENSE=<license-or-provider-terms>
PVH_PLANNER_API_KEY=<optional-server-side-key>
PVH_PLANNER_MAX_CONCURRENCY=8
PVH_PLANNER_TIMEOUT_SECONDS=20
PVH_PLANNER_ALLOWED_ORGS=<optional-comma-separated-org-ids>
```

All four fields `BASE_URL`, `MODEL`, `MODEL_VERSION`, and a valid 64-hex `SHA256` are required
for registration. Use the real immutable model/serving artifact digest supplied by your model
operator; do not copy a placeholder or invent a digest. An empty org allow-list means the model
is available to all authenticated organizations in this deployment; set it explicitly for
restricted pilots. The API never downloads models at runtime.

Without an approved planner endpoint, the service falls back to deterministic rules. That fallback
is useful for basic English demo commands, but it is **not** evidence of multilingual intent
understanding and must not be presented as such.

## 4. Start the hosted HUD

```powershell
$env:PVH_USER_TOKEN = "<short-lived-user-token-from-approved-credential-store>"
harness-agent --server-url https://<your-hosted-api> --token-env PVH_USER_TOKEN
```

Do not paste tokens into chat, commit them, or place CVAT PATs or browser cookies on the workstation.

## 5. Voice interaction and safety

1. Hold **Hold to speak** and give one instruction. Release to stop capture.
2. The HUD submits the short WAV in memory. No workstation audio file is created.
3. The API returns transcript, detected language and language-confidence metadata.
4. The HUD shows the transcript for correction. The server does not ask the planner to interpret
   unconfirmed ASR output.
5. After the user confirms the corrected transcript, the orchestrator regenerates the plan from
   that exact text and the authorized task/job/frame context.
6. The same specialist tools, tenant/project checks, limits, evidence and chunk review gates
   apply as for typed commands. Agents cannot approve, write or undo annotations themselves.

The current input path is push-to-talk, capped at 12 seconds and a 2 MB WAV request. The voice
agent speaks one short plan summary after transcript and plan confirmation, using Bulbul v4 Flash
and a speaker configured for the detected language. Playback is asynchronous; text remains visible
in the HUD. TTS is skipped unless the planner produced a real remote interpretation and a speaker
is configured for that language.

Short commands are the target; longer instructions should be split into turns. Raw audio is not
persisted by the harness, but is sent to the hosted API/provider over authenticated HTTPS. The
confirmed transcript, language metadata and run metadata are stored as normal run/audit data. The
hosted provider processes audio according to its own service terms and retention policy; review
those terms before using customer-confidential audio.

## 6. What is not yet qualified

This is an integration milestone, not production qualification. Still required:

- Real Sarvam account/key test and provider-specific latency/error/credit measurements.
- Physical Windows microphone and headset acceptance on the target laptop.
- Multilingual and code-switched CVAT command benchmark across Hindi, English, Hinglish,
  Kannada-English and other target languages, including negatives, ranges, labels and IDs.
- Real hosted planner model registration, benchmark and tenant-isolation test.
- Prompt-injection tests against speech transcripts and visual text in frames.
- End-to-end clarification UI for ambiguous targets, operation types and frame scopes.
- Verify speaker IDs and pronunciation for every configured TTS locale.
- Realtime streaming ASR/TTS, interruption and barge-in are future latency/interaction milestones.

## 7. HUD placement

The current HUD opens in the selected corner (top-right by default) of the primary monitor. Use
**Calibrate** to map the CVAT image canvas for the transparent overlay. Multi-monitor active-window
anchoring, per-monitor DPI behavior, persistent drag-to-position and a full settings dialog remain
follow-up UI work; do not assume the HUD is already anchored to the active Chrome window.
