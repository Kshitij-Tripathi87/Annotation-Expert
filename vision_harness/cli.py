"""Command-line entrypoint for the local Vision Harness runtime."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from .demo import run_demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vision-harness", description="Local Vision Harness agent runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo", help="run a deterministic policy and verification smoke test")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        task = run_demo()
        print(json.dumps(task.to_dict(), indent=2, sort_keys=True))
        return 0 if task.state.value == "SUCCEEDED" else 1
    return 2
