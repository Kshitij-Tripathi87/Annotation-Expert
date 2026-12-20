"""CVAT JSONL Dataset Manifest builder and backup .zip integrity verifier."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any


def build_jsonl_manifest(
    *,
    media_type: str,  # "images" | "video"
    items: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Write a CVAT-compatible JSONL Dataset Manifest for Tier 3 S3/cloud-mounted datasets."""
    if media_type not in {"images", "video"}:
        raise ValueError(f"Unsupported manifest media_type: {media_type!r}")
    out = Path(output_path)
    lines = [
        json.dumps({"version": "1.1"}),
        json.dumps({"type": media_type}),
    ]
    for item in items:
        if "name" not in item and "number" not in item:
            raise ValueError("Each manifest entry requires 'name' or 'number'")
        lines.append(json.dumps(item, separators=(",", ":")))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def validate_cvat_backup_zip(zip_path: str | Path, *, lightweight: bool = False) -> dict[str, Any]:
    """Validate canonical CVAT Project or Task backup .zip archive structure."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f"Backup archive not found: {zp}")
    with zipfile.ZipFile(zp, "r") as zf:
        names = set(zf.namelist())
        if "project.json" in names:
            kind = "project"
            project_meta = json.loads(zf.read("project.json").decode("utf-8"))
            task_prefixes = sorted({n.split("/", 1)[0] for n in names if n.startswith("task_") and "/" in n})
            for tp in task_prefixes:
                for req in (f"{tp}/task.json", f"{tp}/annotations.json"):
                    if req not in names:
                        raise ValueError(f"Project backup missing {req}")
                if not lightweight and not any(n.startswith(f"{tp}/data/") for n in names):
                    raise ValueError(f"Non-lightweight project backup missing media under {tp}/data/")
            return {
                "kind": kind,
                "name": project_meta.get("name"),
                "task_count": len(task_prefixes),
                "lightweight": lightweight,
            }
        if "task.json" in names and "annotations.json" in names:
            task_meta = json.loads(zf.read("task.json").decode("utf-8"))
            if not lightweight and not any(n.startswith("data/") for n in names):
                raise ValueError("Non-lightweight task backup missing media under data/")
            return {
                "kind": "task",
                "name": task_meta.get("name"),
                "task_count": 1,
                "lightweight": lightweight,
            }
        raise ValueError("Archive is neither a canonical CVAT Project backup nor Task backup")
