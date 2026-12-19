"""Probe configured remote model endpoints without printing API keys."""
from __future__ import annotations

import os
import sys

import httpx


def main() -> int:
    endpoints = {
        "planner_llm": (os.environ.get("PVH_PLANNER_URL"), os.environ.get("PVH_PLANNER_API_KEY")),
        "verifier_vlm": (os.environ.get("PVH_VERIFIER_URL"), os.environ.get("PVH_VERIFIER_API_KEY")),
        "detector": (os.environ.get("PVH_DETECTOR_URL"), os.environ.get("PVH_DETECTOR_API_KEY")),
    }
    configured = 0
    failed = 0
    for role, (url, key) in endpoints.items():
        if not url:
            print(f"{role}: NOT_CONFIGURED")
            continue
        configured += 1
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            r = httpx.get(url.rstrip("/") + "/models", headers=headers, timeout=10.0)
            print(f"{role}: HTTP {r.status_code}")
            if r.status_code >= 400:
                failed += 1
        except Exception as exc:
            print(f"{role}: ERROR ({type(exc).__name__})")
            failed += 1
    if configured == 0:
        print("No remote model endpoints configured in environment.")
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
