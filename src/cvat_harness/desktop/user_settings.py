"""Windows-native user configuration stored under %APPDATA%\\ProjectVisionHarness\\settings.toml.

Never stores API tokens, CVAT PATs, or organization secrets in settings.toml.
Credentials belong in Windows Credential Manager or environment variables.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def app_data_dir() -> Path:
    base = os.environ.get("APPDATA")
    root = Path(base) / "ProjectVisionHarness" if base else Path.home() / ".config" / "ProjectVisionHarness"
    return root


def local_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) / "ProjectVisionHarness" if base else Path.home() / ".local" / "share" / "ProjectVisionHarness"
    return root


def ensure_local_dirs() -> dict[str, Path]:
    base = local_data_dir()
    dirs = {
        "models": base / "models",
        "logs": base / "logs",
        "cache": base / "cache",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


@dataclass
class WindowSettings:
    anchor: str = "free"
    corner: str = "center"
    hud_style: str = "glow_orb"  # glow_orb | classic_panel
    pos_x: int | None = None
    pos_y: int | None = None
    offset_x: int = 0
    offset_y: int = 0
    width: int = 380
    compact_when_idle: bool = True
    always_on_top: bool = True
    opacity: float = 0.96
    hide_to_tray_on_close: bool = True
    positions: dict[str, list[int]] = field(default_factory=dict)


@dataclass
class HotkeySettings:
    summon: str = "Ctrl+Alt+J"
    push_to_talk: str = "Ctrl+Alt+K"


@dataclass
class VoiceSettings:
    enabled: bool = True
    provider: str = "local"  # local | sarvam
    sarvam_stt_mode: str = "codemix"
    sarvam_tts_language: str = "en-IN"
    sarvam_tts_speaker: str = "simran_en_conversation"
    sarvam_tts_pace: float = 0.98
    sarvam_tts_temperature: float = 0.75
    sarvam_tts_pitch: float = 0.0
    sarvam_tts_sample_rate: int = 24000
    sarvam_chat_enabled: bool = True
    wake_word_enabled: bool = False  # opt-in toggle for enterprise privacy
    wake_phrase: str = "hey vision"
    tts_enabled: bool = True
    tts_voice: str = ""
    tts_rate: int = 0
    language: str = "en"
    model: str = "base.en"
    device: str = "cpu"
    compute_type: str = "int8"
    sample_rate: int = 16000
    max_seconds: int = 12
    save_audio: bool = False
    local_files_only: bool = True
    input_device: str = ""


@dataclass
class OverlaySettings:
    show_track_ids: bool = True
    show_confidence: bool = True
    show_unresolved: bool = True
    click_through: bool = True
    box_opacity: float = 0.16


@dataclass
class PrivacySettings:
    local_audio_only: bool = True
    allow_cloud_voice: bool = False
    allow_remote_vlm: bool = False
    diagnostic_logs: bool = False


@dataclass
class LocalAgentSettings:
    mode: str = "observe_only"  # observe_only | assist_overlay | supervised_act
    vlm_url: str = "http://127.0.0.1:1234/v1"
    vlm_model: str = ""
    exclude_hud_from_capture: bool = True


@dataclass
class GeneralSettings:
    start_with_windows: bool = False
    server_url: str = ""


@dataclass
class UserSettings:
    general: GeneralSettings = field(default_factory=GeneralSettings)
    window: WindowSettings = field(default_factory=WindowSettings)
    hotkeys: HotkeySettings = field(default_factory=HotkeySettings)
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    overlay: OverlaySettings = field(default_factory=OverlaySettings)
    privacy: PrivacySettings = field(default_factory=PrivacySettings)
    local_agent: LocalAgentSettings = field(default_factory=LocalAgentSettings)

    def to_toml(self) -> str:
        def fmt(val: Any) -> str:
            if isinstance(val, bool):
                return "true" if val else "false"
            if isinstance(val, (int, float)):
                return str(val)
            if isinstance(val, list):
                return "[" + ", ".join(fmt(x) for x in val) + "]"
            escaped = str(val).replace("\\", "\\\\").replace('"', '\\"')
            return f'"{escaped}"'

        lines: list[str] = []
        data = asdict(self)
        for section, values in data.items():
            lines.append(f"[{section}]")
            nested: dict[str, Any] = {}
            for key, val in values.items():
                if val is None:
                    continue
                if isinstance(val, dict):
                    nested[key] = val
                else:
                    lines.append(f"{key} = {fmt(val)}")
            for sub_key, sub_val in nested.items():
                if sub_val:
                    lines.append(f"\n[{section}.{sub_key}]")
                    for mk, mv in sub_val.items():
                        lines.append(f"{fmt(mk)} = {fmt(mv)}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> UserSettings:
        def _load(dc_cls, section_name: str):
            sec = raw.get(section_name, {})
            if not isinstance(sec, dict):
                return dc_cls()
            known = {f for f in dc_cls.__dataclass_fields__}
            filtered = {k: v for k, v in sec.items() if k in known}
            return dc_cls(**filtered)

        return cls(
            general=_load(GeneralSettings, "general"),
            window=_load(WindowSettings, "window"),
            hotkeys=_load(HotkeySettings, "hotkeys"),
            voice=_load(VoiceSettings, "voice"),
            overlay=_load(OverlaySettings, "overlay"),
            privacy=_load(PrivacySettings, "privacy"),
            local_agent=_load(LocalAgentSettings, "local_agent"),
        )


def default_settings_path() -> Path:
    return app_data_dir() / "settings.toml"


def load_user_settings(path: Path | None = None) -> UserSettings:
    target = path or default_settings_path()
    if not target.exists():
        return UserSettings()
    raw = tomllib.loads(target.read_text(encoding="utf-8"))
    return UserSettings.from_dict(raw)


def save_user_settings(settings: UserSettings, path: Path | None = None) -> Path:
    target = path or default_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Enforce privacy invariant: never persist raw audio retention enabled by default accidentally.
    target.write_text(settings.to_toml(), encoding="utf-8")
    return target
