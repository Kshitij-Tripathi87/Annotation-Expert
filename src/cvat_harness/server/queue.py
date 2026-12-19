"""Queue abstraction with leases, fencing tokens, and idempotent enqueueing.

PostgreSQL remains the durable source of truth; Redis is only the transport/coordination queue.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class QueueMessage:
    message_id: str
    queue_name: str
    idempotency_key: str
    payload: dict[str, Any]
    lease_token: str = ""
    fencing_number: int = 0
    leased_until: float = 0.0
    attempts: int = 0


class WorkQueue(Protocol):
    def enqueue(self, queue_name: str, idempotency_key: str, payload: dict[str, Any]) -> str: ...
    def lease(self, queue_name: str, lease_seconds: float = 60.0) -> QueueMessage | None: ...
    def ack(self, message_id: str, lease_token: str) -> bool: ...
    def nack(self, message_id: str, lease_token: str, requeue: bool = True) -> bool: ...


class InMemoryWorkQueue:
    """Thread-safe queue with lease expiry, fencing numbers, and idempotent enqueueing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, list[str]] = {}
        self._messages: dict[str, dict[str, Any]] = {}
        self._seen_keys: dict[tuple[str, str], str] = {}
        self._fencing = 0

    def enqueue(self, queue_name: str, idempotency_key: str, payload: dict[str, Any]) -> str:
        with self._lock:
            existing = self._seen_keys.get((queue_name, idempotency_key))
            if existing is not None:
                return existing
            mid = uuid.uuid4().hex
            self._messages[mid] = {
                "message_id": mid,
                "queue_name": queue_name,
                "idempotency_key": idempotency_key,
                "payload": dict(payload),
                "lease_token": "",
                "fencing_number": 0,
                "leased_until": 0.0,
                "attempts": 0,
                "acked": False,
            }
            self._seen_keys[(queue_name, idempotency_key)] = mid
            self._pending.setdefault(queue_name, []).append(mid)
            return mid

    def _reclaim_expired(self, queue_name: str, now: float) -> None:
        pending = self._pending.setdefault(queue_name, [])
        for mid, msg in self._messages.items():
            if (
                msg["queue_name"] == queue_name
                and not msg["acked"]
                and msg["lease_token"]
                and msg["leased_until"] <= now
            ):
                msg["lease_token"] = ""
                msg["leased_until"] = 0.0
                if mid not in pending:
                    pending.append(mid)

    def lease(self, queue_name: str, lease_seconds: float = 60.0) -> QueueMessage | None:
        now = time.time()
        with self._lock:
            self._reclaim_expired(queue_name, now)
            pending = self._pending.setdefault(queue_name, [])
            while pending:
                mid = pending.pop(0)
                msg = self._messages[mid]
                if msg["acked"]:
                    continue
                self._fencing += 1
                msg["lease_token"] = uuid.uuid4().hex
                msg["fencing_number"] = self._fencing
                msg["leased_until"] = now + lease_seconds
                msg["attempts"] += 1
                return QueueMessage(
                    message_id=mid,
                    queue_name=queue_name,
                    idempotency_key=msg["idempotency_key"],
                    payload=dict(msg["payload"]),
                    lease_token=msg["lease_token"],
                    fencing_number=msg["fencing_number"],
                    leased_until=msg["leased_until"],
                    attempts=msg["attempts"],
                )
            return None

    def ack(self, message_id: str, lease_token: str) -> bool:
        with self._lock:
            msg = self._messages.get(message_id)
            if msg is None or msg["acked"] or msg["lease_token"] != lease_token:
                return False
            msg["acked"] = True
            msg["lease_token"] = ""
            return True

    def nack(self, message_id: str, lease_token: str, requeue: bool = True) -> bool:
        with self._lock:
            msg = self._messages.get(message_id)
            if msg is None or msg["acked"] or msg["lease_token"] != lease_token:
                return False
            msg["lease_token"] = ""
            msg["leased_until"] = 0.0
            if requeue:
                self._pending.setdefault(msg["queue_name"], []).append(message_id)
            return True

    def redeliver_duplicate(self, queue_name: str, message_id: str) -> None:
        """Test helper simulating broker duplicate delivery of an already queued message."""
        with self._lock:
            if message_id in self._messages:
                self._messages[message_id]["acked"] = False
                self._messages[message_id]["lease_token"] = ""
                self._pending.setdefault(queue_name, []).append(message_id)


class RedisWorkQueue:
    """Redis-backed queue adapter for hosted SaaS deployments (lazy redis import)."""

    def __init__(self, redis_url: str, key_prefix: str = "pvh"):
        import redis  # lazy optional dependency

        self._r = redis.Redis.from_url(redis_url, decode_responses=True)
        self._prefix = key_prefix

    def _list_key(self, queue_name: str) -> str:
        return f"{self._prefix}:q:{queue_name}"

    def _dedup_key(self, queue_name: str) -> str:
        return f"{self._prefix}:dedup:{queue_name}"

    def _msg_key(self, message_id: str) -> str:
        return f"{self._prefix}:msg:{message_id}"

    def enqueue(self, queue_name: str, idempotency_key: str, payload: dict[str, Any]) -> str:
        existing = self._r.hget(self._dedup_key(queue_name), idempotency_key)
        if existing:
            return existing
        mid = uuid.uuid4().hex
        if not self._r.hsetnx(self._dedup_key(queue_name), idempotency_key, mid):
            return self._r.hget(self._dedup_key(queue_name), idempotency_key)
        body = json.dumps({"message_id": mid, "queue_name": queue_name, "idempotency_key": idempotency_key, "payload": payload})
        self._r.set(self._msg_key(mid), body)
        self._r.rpush(self._list_key(queue_name), mid)
        return mid

    def lease(self, queue_name: str, lease_seconds: float = 60.0) -> QueueMessage | None:
        mid = self._r.lpop(self._list_key(queue_name))
        if not mid:
            return None
        raw = self._r.get(self._msg_key(mid))
        if not raw:
            return None
        data = json.loads(raw)
        lease_token = uuid.uuid4().hex
        fencing = int(self._r.incr(f"{self._prefix}:fencing"))
        self._r.setex(f"{self._prefix}:lease:{mid}", int(lease_seconds), lease_token)
        return QueueMessage(
            message_id=mid,
            queue_name=queue_name,
            idempotency_key=data["idempotency_key"],
            payload=data["payload"],
            lease_token=lease_token,
            fencing_number=fencing,
            leased_until=time.time() + lease_seconds,
            attempts=1,
        )

    def ack(self, message_id: str, lease_token: str) -> bool:
        current = self._r.get(f"{self._prefix}:lease:{message_id}")
        if current != lease_token:
            return False
        self._r.delete(f"{self._prefix}:lease:{message_id}", self._msg_key(message_id))
        return True

    def nack(self, message_id: str, lease_token: str, requeue: bool = True) -> bool:
        current = self._r.get(f"{self._prefix}:lease:{message_id}")
        if current != lease_token:
            return False
        raw = self._r.get(self._msg_key(message_id))
        self._r.delete(f"{self._prefix}:lease:{message_id}")
        if requeue and raw:
            data = json.loads(raw)
            self._r.rpush(self._list_key(data["queue_name"]), message_id)
        return True
