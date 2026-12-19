"""Administrator-controlled approved operators, source profiles, and CVAT jobs.

Secrets come from environment variables named by ``token_env``, never from YAML.
Only hashed token digests are retained in memory and compared with ``secrets.compare_digest``.
Disabled jobs are never returned or processed.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SUPPORTED_OPERATIONS = frozenset({"track_selected_part"})
ALLOWED_ORIGIN = "https://app.cvat.ai"
DEFAULT_SOURCES: dict[str, dict[str, int | str]] = {
    "visp-cube-16": {"width": 640, "height": 480, "frame_count": 16},
}


class RegistryError(ValueError):
    """Invalid or unsafe administrator configuration."""


class JobAccessError(LookupError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class SourceProfile:
    id: str
    width: int
    height: int
    frame_count: int
    digest: str
    hashes_path: Path | None = None
    reference_path: Path | None = None


@dataclass(frozen=True)
class Operator:
    id: str
    cvat_user_id: str
    token_env: str
    token_digest: str = field(repr=False)


@dataclass(frozen=True)
class Job:
    id: str
    display_name: str
    task_id: int
    job_id: int
    operator_ids: tuple[str, ...]
    source: SourceProfile
    frame_start: int
    frame_end: int
    operations: tuple[str, ...]
    enabled: bool = True

    def public(self) -> dict:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "task_id": self.task_id,
            "job_id": self.job_id,
            "source_id": self.source.id,
            "source_digest": self.source.digest,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "frame_width": self.source.width,
            "frame_height": self.source.height,
            "operations": list(self.operations),
            "write_to_cvat": False,
        }


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", value):
        raise RegistryError(f"{label} must be a lowercase identifier")
    return value


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise RegistryError(f"{label} must be a positive integer")
    return value


def _build_sources(raw_sources: object, source_root: Path) -> dict[str, SourceProfile]:
    profiles: dict[str, SourceProfile] = {}
    items: list[dict] = []
    if raw_sources is None:
        items = [{"id": sid, **meta} for sid, meta in DEFAULT_SOURCES.items()]
    elif isinstance(raw_sources, list):
        items = raw_sources
    else:
        raise RegistryError("sources must be a list when provided")

    for entry in items:
        if not isinstance(entry, dict):
            raise RegistryError("Each source profile must be an object")
        sid = _identifier(entry.get("id"), "source id")
        if sid in profiles:
            raise RegistryError(f"Duplicate source id: {sid}")
        width = _positive_int(entry.get("width"), f"{sid} width")
        height = _positive_int(entry.get("height"), f"{sid} height")
        frame_count = _positive_int(entry.get("frame_count"), f"{sid} frame_count")

        hashes_path: Path | None = None
        reference_path: Path | None = None
        manifest_bytes = b""
        if entry.get("hashes_file"):
            hashes_path = Path(source_root) / str(entry["hashes_file"])
            if hashes_path.exists():
                manifest_bytes = hashes_path.read_bytes()
        elif sid == "visp-cube-16":
            candidate = Path(source_root) / "frames.sha256"
            if candidate.exists():
                hashes_path = candidate
                manifest_bytes = candidate.read_bytes()
        if entry.get("reference_file"):
            ref_candidate = Path(source_root) / str(entry["reference_file"])
            if ref_candidate.exists():
                reference_path = ref_candidate
        elif sid == "visp-cube-16":
            ref_candidate = Path(source_root) / "reference.json"
            if ref_candidate.exists():
                reference_path = ref_candidate

        descriptor = {
            "id": sid,
            "width": width,
            "height": height,
            "frame_count": frame_count,
        }
        explicit_digest = entry.get("digest")
        if isinstance(explicit_digest, str) and explicit_digest.strip():
            descriptor["declared_digest"] = explicit_digest.strip()
        digest = hashlib.sha256(
            manifest_bytes + json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        profiles[sid] = SourceProfile(
            id=sid,
            width=width,
            height=height,
            frame_count=frame_count,
            digest=digest,
            hashes_path=hashes_path,
            reference_path=reference_path,
        )
    return profiles


def hash_token(token: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", token.encode("ascii"), salt, 240_000)
    return f"pbkdf2_sha256$240000${salt.hex()}${digest.hex()}"


def verify_token(token: str, encoded: str) -> bool:
    try:
        algo, rounds, salt_hex, digest_hex = encoded.split("$")
        if algo != "pbkdf2_sha256":
            return False
        actual = hashlib.pbkdf2_hmac(
            "sha256", token.encode("ascii"), bytes.fromhex(salt_hex), int(rounds)
        ).hex()
        return hmac.compare_digest(actual, digest_hex)
    except (ValueError, TypeError, UnicodeEncodeError):
        return False


class Registry:
    def __init__(
        self,
        path: os.PathLike | str,
        environ: Mapping[str, str] | None = None,
        source_root: os.PathLike | str | None = None,
    ):
        self.path = Path(path)
        self.source_root = Path(source_root) if source_root is not None else self.path.resolve().parent.parent
        env = os.environ if environ is None else environ
        data = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != "approved-jobs.v1":
            raise RegistryError("Expected schema_version: approved-jobs.v1")
        cvat = data.get("cvat")
        if not isinstance(cvat, dict) or cvat.get("origin") != ALLOWED_ORIGIN:
            raise RegistryError(f"Only {ALLOWED_ORIGIN} is an approved CVAT origin")
        self.origin = cvat["origin"]

        self.sources = _build_sources(data.get("sources"), self.source_root)
        # Ensure built-in visp-cube-16 is always valid unless overridden.
        if "visp-cube-16" not in self.sources and data.get("sources") is None:
            self.sources.update(_build_sources(None, self.source_root))

        raw_operators = data.get("operators")
        raw_jobs = data.get("jobs")
        if not isinstance(raw_operators, list) or not raw_operators:
            raise RegistryError("At least one operator is required")
        if not isinstance(raw_jobs, list) or not raw_jobs:
            raise RegistryError("At least one job is required")

        self.operators: dict[str, Operator] = {}
        token_digests: set[str] = set()
        token_envs: set[str] = set()
        for item in raw_operators:
            if not isinstance(item, dict):
                raise RegistryError("Each operator must be an object")
            oid = _identifier(item.get("id"), "operator id")
            if oid in self.operators:
                raise RegistryError(f"Duplicate operator id: {oid}")
            cvat_user_id = item.get("cvat_user_id")
            if isinstance(cvat_user_id, int) and not isinstance(cvat_user_id, bool):
                cvat_user_id = str(cvat_user_id)
            if (
                not isinstance(cvat_user_id, str)
                or not cvat_user_id.strip()
                or cvat_user_id.strip().upper() == "CHANGE_ME"
                or cvat_user_id.strip().startswith("<")
            ):
                raise RegistryError(f"Configure a real CVAT user id for operator {oid}")
            token_env = item.get("token_env")
            if not isinstance(token_env, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]{2,80}", token_env):
                raise RegistryError(f"Operator {oid} needs a valid token_env")
            if token_env in token_envs:
                raise RegistryError(f"Duplicate token environment variable: {token_env}")
            token = env.get(token_env, "")
            if len(token) < 32 or not token.isascii():
                raise RegistryError(f"Set {token_env} to a private ASCII token of at least 32 characters")
            digest = hashlib.sha256(token.encode("ascii")).hexdigest()
            if digest in token_digests:
                raise RegistryError("Each operator must have a distinct application token")
            token_digests.add(digest)
            token_envs.add(token_env)
            self.operators[oid] = Operator(oid, cvat_user_id.strip(), token_env, digest)

        self.jobs: dict[str, Job] = {}
        cvat_job_ids: set[int] = set()
        for item in raw_jobs:
            if not isinstance(item, dict):
                raise RegistryError("Each job must be an object")
            jid = _identifier(item.get("id"), "job id")
            if jid in self.jobs:
                raise RegistryError(f"Duplicate job id: {jid}")
            task_id = _positive_int(item.get("task_id"), f"{jid} task_id")
            cvat_job_id = _positive_int(item.get("job_id"), f"{jid} job_id")
            if cvat_job_id in cvat_job_ids:
                raise RegistryError(f"Duplicate CVAT job id: {cvat_job_id}")
            cvat_job_ids.add(cvat_job_id)
            display_name = item.get("display_name")
            if not isinstance(display_name, str) or not display_name.strip():
                raise RegistryError(f"{jid} needs a display name")
            operator_ids = item.get("operator_ids")
            if (
                not isinstance(operator_ids, list)
                or not operator_ids
                or any(not isinstance(o, str) for o in operator_ids)
                or len(set(operator_ids)) != len(operator_ids)
            ):
                raise RegistryError(f"{jid} needs unique operator_ids")
            unknown = set(operator_ids) - set(self.operators)
            if unknown:
                raise RegistryError(f"{jid} has unknown operators: {sorted(unknown)}")
            enabled = item.get("enabled")
            if type(enabled) is not bool:
                raise RegistryError(f"{jid} enabled must be true or false")
            source_id = item.get("source_id")
            if not isinstance(source_id, str) or source_id not in self.sources:
                raise RegistryError(f"Unknown source profile: {source_id!r}")
            source = self.sources[source_id]
            start, end = item.get("frame_start"), item.get("frame_end")
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start <= end < source.frame_count
            ):
                raise RegistryError(f"{jid} frame range must be inside 0..{source.frame_count - 1}")
            operations = item.get("operations")
            if (
                not isinstance(operations, list)
                or not operations
                or any(not isinstance(op, str) for op in operations)
                or set(operations) != SUPPORTED_OPERATIONS
                or len(operations) != 1
            ):
                raise RegistryError(f"{jid} supports only track_selected_part")
            self.jobs[jid] = Job(
                jid,
                display_name.strip(),
                task_id,
                cvat_job_id,
                tuple(operator_ids),
                source,
                start,
                end,
                tuple(operations),
                enabled,
            )

        self.enabled: dict[str, Job] = {jid: job for jid, job in self.jobs.items() if job.enabled}
        canonical = {
            "schema_version": data["schema_version"],
            "cvat": cvat,
            "sources": {
                sid: {"width": s.width, "height": s.height, "frame_count": s.frame_count, "digest": s.digest}
                for sid, s in sorted(self.sources.items())
            },
            "operators": raw_operators,
            "jobs": raw_jobs,
        }
        self.config_digest = hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def authenticate(self, authorization: str) -> Operator | None:
        if not authorization.startswith("Bearer "):
            return None
        token = authorization[7:]
        if not token.isascii() or len(token) < 32:
            return None
        candidate = hashlib.sha256(token.encode("ascii")).hexdigest()
        for operator in self.operators.values():
            if secrets.compare_digest(candidate, operator.token_digest):
                return operator
        return None

    def jobs_for(self, operator: Operator) -> list[Job]:
        return [job for job in self.enabled.values() if operator.id in job.operator_ids]

    def job_for(self, job_id: str, operator: Operator, *, enabled_only: bool = True) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise JobAccessError(404, "Unknown inspection job")
        if not job.enabled and enabled_only:
            raise JobAccessError(403, "Inspection job is disabled")
        if operator.id not in job.operator_ids:
            raise JobAccessError(403, "Operator is not assigned to this inspection job")
        return job


def load_registry(
    path: os.PathLike | str,
    environ: Mapping[str, str] | None = None,
    source_root: os.PathLike | str | None = None,
) -> Registry:
    return Registry(path, environ, source_root)
