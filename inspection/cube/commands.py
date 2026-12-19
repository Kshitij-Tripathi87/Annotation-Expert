"""Bounded command normalization for Day 1 read-only inspection."""
from __future__ import annotations

import re

COMMAND = "track_selected_part"

COMMAND_PHRASES: dict[str, str] = {
    "track this part through the remaining frames": "Track this part through the remaining frames.",
    "follow this object to the end": "Follow this object to the end.",
    "track the selected part": "Track the selected part.",
}


def normalize_command(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError("Command must be text")
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip(".!?")


def command_action(text: object) -> str:
    normalized = normalize_command(text)
    if normalized not in COMMAND_PHRASES:
        raise ValueError(
            "Unsupported command. Supported phrases: "
            "“Track this part through the remaining frames”, "
            "“Follow this object to the end”, or “Track the selected part”."
        )
    return COMMAND


def canonical_display(text: object) -> str:
    normalized = normalize_command(text)
    if normalized not in COMMAND_PHRASES:
        raise ValueError("Unsupported inspection command")
    return COMMAND_PHRASES[normalized]
