"""Desktop client settings. Never stores CVAT PATs, browser cookies, or plaintext tokens."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DesktopSettings:
    server_url: str
    token_env: str = "PVH_USER_TOKEN"
    corner: str = "top-right"
    hotkey: str = "<ctrl>+<alt>+j"
    ptt_hotkey: str = "<ctrl>+<alt>+k"
    request_timeout_seconds: float = 30.0
    supervised_only: bool = True

    def __post_init__(self) -> None:
        if not self.server_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise ValueError("Hosted backend URL must use HTTPS (or loopback for local tests)")
