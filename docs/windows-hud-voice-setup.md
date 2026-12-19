# Windows HUD and local push-to-talk setup

The native HUD is a PySide6 desktop client. In hosted mode it talks only to the authenticated
Project Vision Harness API; CVAT credentials and model credentials stay on the server.

## Install workstation dependencies

Run in PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel
python -m pip install -e ".[agent,dev]"
```

The `agent` extra installs PySide6, pynput, mss, faster-whisper and sounddevice.
The microphone uses PortAudio through sounddevice. Windows microphone privacy settings must
allow desktop applications to access the selected input device.

## Provision speech model explicitly

The app does not download a speech model at startup. Provision a Faster-Whisper model directory
through an approved workstation setup process, then set:

```powershell
$env:PVH_WHISPER_MODEL_PATH = "C:\Models\faster-whisper-base.en"
```

The hosted HUD loads this local model using CPU INT8 by default. This avoids consuming the
RTX 4050's 6 GB VRAM and avoids first-launch network downloads. Do not put model weights in Git.

## Start hosted HUD

```powershell
$env:PVH_USER_TOKEN = "<user-token-from-approved-secret-store>"
harness-agent --server-url https://<your-hosted-api> --token-env PVH_USER_TOKEN
```

Use a short-lived user token from the approved credential store. Do not paste tokens into chat,
commit them, or put CVAT PATs on the workstation.

## Push-to-talk behavior

Hold the HUD's **Hold to speak** button while speaking; release it to stop capture. Transcription
runs on a background thread. The transcript is sent to the hosted API as an unconfirmed voice
command and must be reviewed and confirmed in the HUD before the plan is executed. Raw audio is
kept in memory only and is not written to disk or uploaded.

The current implementation has a hard maximum recording duration (12 seconds by default).
A physical microphone, Windows audio privacy, device selection and real-world transcription
quality still require acceptance testing on the target workstation.

## HUD placement

The current HUD opens in the selected corner (top-right by default) of the primary monitor.
Use **Calibrate** to map the CVAT image canvas for the transparent overlay. Multi-monitor
active-window anchoring, per-monitor DPI behavior, persistent drag-to-position and a full
settings dialog remain follow-up UI work; do not assume the HUD is already anchored to the
active Chrome window.
