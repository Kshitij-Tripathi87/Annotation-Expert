"""Local-first capable agents core: llama-server runtime, VLM tool-calling brain,
DPI-aware Win32 + UIA computer-use engine, SQLite memory, and multi-step supervisor.
"""
from __future__ import annotations

from .computer_use import (
    ActionResult,
    ComputerUseEngine,
    UiElement,
    WindowInfo,
    classify_action_risk,
    compute_change_score,
)
from .memory_store import LocalMemoryStore
from .runtime_manager import LlamaServerManager, LocalRuntimeStatus, default_model_dir
from .supervisor import LocalAgentStep, LocalAgentTrace, LocalCapableSupervisor
from .vision_brain import LocalBrainDecision, LocalBrainUnavailableError, LocalVisionBrain

__all__ = [
    "ActionResult",
    "ComputerUseEngine",
    "LlamaServerManager",
    "LocalAgentStep",
    "LocalAgentTrace",
    "LocalBrainDecision",
    "LocalBrainUnavailableError",
    "LocalCapableSupervisor",
    "LocalMemoryStore",
    "LocalRuntimeStatus",
    "LocalVisionBrain",
    "UiElement",
    "WindowInfo",
    "classify_action_risk",
    "compute_change_score",
    "default_model_dir",
]
