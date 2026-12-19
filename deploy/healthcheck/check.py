"""Simple HTTP healthcheck script for container orchestrators."""
from __future__ import annotations

import os
import sys

import httpx


def main() -> int:
    url = os.environ.get("PVH_HEALTH_URL", "http://127.0.0.1:8080/health")
    try:
        r = httpx.get(url, timeout=5.0)
        if r.status_code == 200 and r.json().get("ok"):
            print(f"OK {url}")
            return 0
        print(f"UNHEALTHY {url} status={r.status_code}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR {url}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
