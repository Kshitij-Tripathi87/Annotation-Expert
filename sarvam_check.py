"""Minimal Sarvam AI chat completion check (reads SARVAM_API_KEY from env / .env)."""
from __future__ import annotations

import os
from pathlib import Path

from sarvamai import SarvamAI


def _load_key() -> str:
    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if key:
        return key
    env_path = Path(__file__).with_name(".env")
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("SARVAM_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def main() -> None:
    api_key = _load_key()
    if not api_key:
        raise SystemExit("SARVAM_API_KEY is missing. Paste your key into .env and re-run.")
    client = SarvamAI(api_subscription_key=api_key)
    response = client.chat.completions(
        model="sarvam-105b-conversations",
        messages=[{"role": "user", "content": "Reply in one short sentence: Sarvam AI connection confirmed."}],
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
