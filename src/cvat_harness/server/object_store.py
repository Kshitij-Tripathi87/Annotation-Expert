"""Object storage abstraction for permitted frames, crops, previews, and evidence receipts."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Protocol


class ObjectStore(Protocol):
    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str: ...
    def get_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def delete(self, key: str) -> None: ...


def _safe_key(key: str) -> str:
    cleaned = key.lstrip("/").replace("\\", "/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Unsafe object storage key: {key!r}")
    return cleaned


class LocalObjectStore:
    """Content-verified filesystem object store for dev/integration tests."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        safe = _safe_key(key)
        target = (self.root / safe).resolve()
        if self.root not in target.parents and target != self.root:
            raise ValueError("Object key escapes storage root")
        return target

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def get_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        target = self._path(key)
        if target.exists():
            target.unlink()


class S3ObjectStore:
    """S3/MinIO-compatible object store using a lazy boto3 import."""

    def __init__(
        self,
        bucket: str,
        *,
        endpoint_url: str | None = None,
        region_name: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
    ):
        import boto3  # lazy optional dependency

        self.bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region_name,
            aws_access_key_id=access_key or os.environ.get("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=secret_key or os.environ.get("AWS_SECRET_ACCESS_KEY"),
        )

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        safe = _safe_key(key)
        self._client.put_object(Bucket=self.bucket, Key=safe, Body=data, ContentType=content_type)
        return hashlib.sha256(data).hexdigest()

    def get_bytes(self, key: str) -> bytes:
        safe = _safe_key(key)
        return self._client.get_object(Bucket=self.bucket, Key=safe)["Body"].read()

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError  # lazy

        try:
            self._client.head_object(Bucket=self.bucket, Key=_safe_key(key))
            return True
        except ClientError:
            return False

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=_safe_key(key))
