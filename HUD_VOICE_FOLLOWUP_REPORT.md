# Hosted HUD and Push-to-Talk Follow-up

Date: 2026-12-19
Branch: `feat/agentic-core-and-hud`

## Implemented in this follow-up

- Replaced the hosted HUD's click-to-record behavior with a press-and-hold microphone control.
- Added `VoiceInput.start_recording()` and `stop_recording()` using a live `sounddevice.InputStream`.
- Capture is buffered in memory only; release closes the stream and starts transcription.
- Transcription runs on a background thread so the Qt event loop is not blocked.
- Voice commands are submitted with `input_source="voice_confirmed"`; the server transcript-review state remains mandatory before plan confirmation/execution.
- Applied the same held-PTT interaction to the local HUD controller.
- Hosted mode accepts an explicit `--voice-model-path` or `PVH_WHISPER_MODEL_PATH`; it loads only a local model directory and does not automatically download model weights.
- Default hosted speech settings are English, CPU and INT8 so the laptop's 6 GB RTX 4050 remains available for UI/integration and small model experiments.
- Added a fake-device contract test for capture lifecycle, duplicate start and safe stop.
- Added Windows workstation installation and configuration instructions.
- Added a Python/desktop CI workflow.

## Workstation setup

Install:

```powershell
python -m pip install -e ".[agent,dev]"
```

Provision a local Faster-Whisper model directory outside Git and set:

```powershell
$env:PVH_WHISPER_MODEL_PATH = "C:\Models\faster-whisper-base.en"
$env:PVH_USER_TOKEN = "<short-lived-user-token>"
harness-agent --server-url https://<hosted-api> --token-env PVH_USER_TOKEN
```

The user token must come from the approved credential store. Do not put CVAT PATs or model provider secrets on the workstation.

## Verification status

- Added automated fake-audio tests; they have **not yet been executed in this environment**.
- CI workflow has been added; no Actions run was visible when this report was written.
- No physical microphone was available to this session. Windows device selection, microphone privacy, audio levels, PTT responsiveness and transcription accuracy remain unverified.
- No live hosted API or live CVAT write was exercised by this follow-up.
- No screenshot from a physical Windows desktop was captured.

## HUD items still outstanding

- Settings dialog and persistent per-user preferences.
- Active-CVAT-window anchoring and per-monitor placement persistence.
- Drag-to-move and snap-to-corner behavior.
- Per-monitor DPI and negative-origin monitor verification on Windows.
- Physical microphone selection/test page and device-change handling.
- Installer/package and clean-machine installation test.
- Continuous event stream/reconnect qualification remains a backend integration gate.

## Safety notes

- The HUD remains supervised.
- Voice transcripts require explicit user review.
- Raw audio is not written to disk or sent to the hosted service.
- Speech model files stay outside Git and must be provisioned explicitly.
