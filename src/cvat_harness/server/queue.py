"""Queue abstraction with leases, fencing tokens, and idempotent enqueueing.

PostgreSQL remains the durable source of truth; Redis and SQS are transport/coordination queues.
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
    def extend(self, message_id: str, lease_token: str, lease_seconds: float = 60.0) -> bool: ...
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

    def extend(self, message_id: str, lease_token: str, lease_seconds: float = 60.0) -> bool:
        """Renew a lease only while the caller still owns its current token."""
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        with self._lock:
            msg = self._messages.get(message_id)
            if msg is None or msg["acked"] or msg["lease_token"] != lease_token:
                return False
            msg["leased_until"] = time.time() + float(lease_seconds)
            return True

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
    """Redis-backed queue with atomic enqueue, lease deadlines, and expired-lease recovery.

    Uses a sorted set ``processing`` keyed by message ID with lease expiry timestamps so
    crashed workers' unacknowledged messages are automatically reclaimed.
    """

    def __init__(self, redis_url: str, key_prefix: str = "pvh", *, client: Any | None = None):
        if client is not None:
            self._r = client
        else:
            import redis  # lazy optional dependency

            self._r = redis.Redis.from_url(redis_url, decode_responses=True)
        self._prefix = key_prefix

    def _list_key(self, queue_name: str) -> str:
        return f"{self._prefix}:q:{queue_name}"

    def _processing_key(self, queue_name: str) -> str:
        return f"{self._prefix}:proc:{queue_name}"

    def _dedup_key(self, queue_name: str) -> str:
        return f"{self._prefix}:dedup:{queue_name}"

    def _msg_key(self, message_id: str) -> str:
        return f"{self._prefix}:msg:{message_id}"

    def _attempts_key(self, message_id: str) -> str:
        return f"{self._prefix}:att:{message_id}"

    def enqueue(self, queue_name: str, idempotency_key: str, payload: dict[str, Any]) -> str:
        existing = self._r.hget(self._dedup_key(queue_name), idempotency_key)
        if existing:
            return existing
        mid = uuid.uuid4().hex
        if not self._r.hsetnx(self._dedup_key(queue_name), idempotency_key, mid):
            return self._r.hget(self._dedup_key(queue_name), idempotency_key)
        body = json.dumps(
            {
                "message_id": mid,
                "queue_name": queue_name,
                "idempotency_key": idempotency_key,
                "payload": payload,
            }
        )
        pipe = self._r.pipeline()
        pipe.set(self._msg_key(mid), body)
        pipe.rpush(self._list_key(queue_name), mid)
        pipe.execute()
        return mid

    def reclaim_expired(self, queue_name: str, now: float | None = None) -> int:
        """Move any message whose lease deadline has expired back to the pending queue."""
        ts = time.time() if now is None else now
        proc_key = self._processing_key(queue_name)
        expired = self._r.zrangebyscore(proc_key, "-inf", ts)
        reclaimed = 0
        for mid in expired:
            removed = self._r.zrem(proc_key, mid)
            if removed:
                self._r.delete(f"{self._prefix}:lease:{mid}")
                self._r.rpush(self._list_key(queue_name), mid)
                reclaimed += 1
        return reclaimed

    def lease(self, queue_name: str, lease_seconds: float = 60.0) -> QueueMessage | None:
        now = time.time()
        self.reclaim_expired(queue_name, now=now)
        mid = self._r.lpop(self._list_key(queue_name))
        if not mid:
            return None
        raw = self._r.get(self._msg_key(mid))
        if not raw:
            return None
        data = json.loads(raw)
        lease_token = uuid.uuid4().hex
        deadline = now + float(lease_seconds)
        fencing = int(self._r.incr(f"{self._prefix}:fencing"))
        attempts = int(self._r.incr(self._attempts_key(mid)))
        pipe = self._r.pipeline()
        pipe.setex(f"{self._prefix}:lease:{mid}", max(1, int(lease_seconds)), lease_token)
        pipe.zadd(self._processing_key(queue_name), {mid: deadline})
        pipe.execute()
        return QueueMessage(
            message_id=mid,
            queue_name=queue_name,
            idempotency_key=data["idempotency_key"],
            payload=data["payload"],
            lease_token=lease_token,
            fencing_number=fencing,
            leased_until=deadline,
            attempts=attempts,
        )

    def extend(self, message_id: str, lease_token: str, lease_seconds: float = 60.0) -> bool:
        """Atomically renew a Redis lease if the token still belongs to this worker."""
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        raw = self._r.get(self._msg_key(message_id))
        if not raw:
            return False
        message = json.loads(raw)
        processing_key = self._processing_key(message["queue_name"])
        lease_key = f"{self._prefix}:lease:{message_id}"
        deadline = time.time() + float(lease_seconds)
        script = (
            "if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end "
            "redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2]) "
            "redis.call('ZADD', KEYS[2], ARGV[3], ARGV[4]) return 1"
        )
        result = self._r.eval(
            script,
            2,
            lease_key,
            processing_key,
            lease_token,
            max(1, int(lease_seconds)),
            deadline,
            message_id,
        )
        return bool(result)

    def ack(self, message_id: str, lease_token: str) -> bool:
        current = self._r.get(f"{self._prefix}:lease:{message_id}")
        if current != lease_token:
            return False
        raw = self._r.get(self._msg_key(message_id))
        pipe = self._r.pipeline()
        pipe.delete(f"{self._prefix}:lease:{message_id}", self._msg_key(message_id), self._attempts_key(message_id))
        if raw:
            queue_name = json.loads(raw)["queue_name"]
            pipe.zrem(self._processing_key(queue_name), message_id)
        pipe.execute()
        return True

    def nack(self, message_id: str, lease_token: str, requeue: bool = True) -> bool:
        current = self._r.get(f"{self._prefix}:lease:{message_id}")
        if current != lease_token:
            return False
        raw = self._r.get(self._msg_key(message_id))
        pipe = self._r.pipeline()
        pipe.delete(f"{self._prefix}:lease:{message_id}")
        if raw:
            queue_name = json.loads(raw)["queue_name"]
            pipe.zrem(self._processing_key(queue_name), message_id)
            if requeue:
                pipe.rpush(self._list_key(queue_name), message_id)
        pipe.execute()
        return True


class SqsWorkQueue:
    """AWS SQS FIFO transport implementing the same worker lease contract.

    SQS visibility timeout is the lease. The receipt handle is the fencing token used by
    extend/ack/nack; stale receipt handles are rejected by AWS. Durable run idempotency remains
    in PostgreSQL; FIFO message deduplication adds a broker-level five-minute duplicate window.
    """

    def __init__(
        self,
        queue_urls: dict[str, str],
        *,
        region_name: str | None = None,
        client: Any | None = None,
    ):
        if not queue_urls:
            raise ValueError("at least one SQS queue URL is required")
        if any(not url.endswith(".fifo") for url in queue_urls.values()):
            raise ValueError("CVAT-HARNESS SQS queues must be FIFO queues")
        self._queue_urls = dict(queue_urls)
        self._leased_queue_by_message: dict[str, str] = {}
        self._leased_token_by_message: dict[str, str] = {}
        self._lock = threading.Lock()
        if client is not None:
            self._client = client
        else:
            try:
                import boto3
            except ImportError:
                raise RuntimeError("boto3 is required for SQS worker queues") from None
            self._client = boto3.client("sqs", region_name=region_name)

    def _queue_url(self, queue_name: str) -> str:
        url = self._queue_urls.get(queue_name)
        if not url:
            raise KeyError(f"No SQS URL configured for logical queue {queue_name!r}")
        return url

    def enqueue(self, queue_name: str, idempotency_key: str, payload: dict[str, Any]) -> str:
        import hashlib

        queue_url = self._queue_url(queue_name)
        deduplication_id = hashlib.sha256(
            f"{queue_name}:{idempotency_key}".encode("utf-8")
        ).hexdigest()
        tenant_scope = str(payload.get("organization_id") or "")
        project_scope = str(payload.get("project_id") or "")
        task_scope = str(payload.get("task_id") or "")
        group_seed = (
            f"{queue_name}:{tenant_scope}:{project_scope}:{task_scope}"
            if tenant_scope and project_scope
            else f"{queue_name}:{idempotency_key}"
        )
        group_id = hashlib.sha256(group_seed.encode("utf-8")).hexdigest()[:64]
        response = self._client.send_message(
            QueueUrl=queue_url,
            MessageBody=json.dumps({
                "queue_name": queue_name,
                "idempotency_key": idempotency_key,
                "payload": payload,
            }),
            MessageGroupId=group_id,
            MessageDeduplicationId=deduplication_id,
        )
        return str(response["MessageId"])

    def lease(self, queue_name: str, lease_seconds: float = 60.0) -> QueueMessage | None:
        if lease_seconds <= 0 or lease_seconds > 43200:
            raise ValueError("SQS visibility lease must be between 1 second and 12 hours")
        queue_url = self._queue_url(queue_name)
        response = self._client.receive_message(
            QueueUrl=queue_url,
            MaxNumberOfMessages=1,
            WaitTimeSeconds=1,
            VisibilityTimeout=max(1, int(lease_seconds)),
            AttributeNames=["ApproximateReceiveCount", "SentTimestamp"],
        )
        messages = response.get("Messages", [])
        if not messages:
            return None
        raw = messages[0]
        body = json.loads(raw["Body"])
        if body.get("queue_name") != queue_name or not isinstance(body.get("payload"), dict):
            # Malformed queue messages are not acknowledged as valid worker jobs.
            raise ValueError("SQS message body does not match the requested logical queue")
        message_id = str(raw["MessageId"])
        receipt_handle = str(raw["ReceiptHandle"])
        attributes = raw.get("Attributes", {}) or {}
        attempts = int(attributes.get("ApproximateReceiveCount", "1"))
        deadline = time.time() + float(lease_seconds)
        with self._lock:
            self._leased_queue_by_message[message_id] = queue_name
            self._leased_token_by_message[message_id] = receipt_handle
        return QueueMessage(
            message_id=message_id,
            queue_name=queue_name,
            idempotency_key=str(body.get("idempotency_key", "")),
            payload=dict(body["payload"]),
            lease_token=receipt_handle,
            fencing_number=attempts,
            leased_until=deadline,
            attempts=attempts,
        )

    def _leased_url(self, message_id: str) -> str | None:
        with self._lock:
            queue_name = self._leased_queue_by_message.get(message_id)
        return self._queue_urls.get(queue_name) if queue_name else None

    def _owns_lease(self, message_id: str, lease_token: str) -> bool:
        with self._lock:
            return self._leased_token_by_message.get(message_id) == lease_token

    def extend(self, message_id: str, lease_token: str, lease_seconds: float = 60.0) -> bool:
        if lease_seconds <= 0 or lease_seconds > 43200:
            raise ValueError("SQS visibility lease must be between 1 second and 12 hours")
        if not self._owns_lease(message_id, lease_token):
            return False
        queue_url = self._leased_url(message_id)
        if queue_url is None:
            return False
        try:
            self._client.change_message_visibility(
                QueueUrl=queue_url,
                ReceiptHandle=lease_token,
                VisibilityTimeout=max(1, int(lease_seconds)),
            )
            return True
        except Exception:
            return False

    def ack(self, message_id: str, lease_token: str) -> bool:
        if not self._owns_lease(message_id, lease_token):
            return False
        queue_url = self._leased_url(message_id)
        if queue_url is None:
            return False
        try:
            self._client.delete_message(QueueUrl=queue_url, ReceiptHandle=lease_token)
        except Exception:
            return False
        with self._lock:
            if self._leased_token_by_message.get(message_id) == lease_token:
                self._leased_queue_by_message.pop(message_id, None)
                self._leased_token_by_message.pop(message_id, None)
        return True

    def nack(self, message_id: str, lease_token: str, requeue: bool = True) -> bool:
        if not self._owns_lease(message_id, lease_token):
            return False
        queue_url = self._leased_url(message_id)
        if queue_url is None:
            return False
        try:
            if requeue:
                self._client.change_message_visibility(
                    QueueUrl=queue_url,
                    ReceiptHandle=lease_token,
                    VisibilityTimeout=0,
                )
            else:
                self._client.delete_message(QueueUrl=queue_url, ReceiptHandle=lease_token)
        except Exception:
            return False
        with self._lock:
            self._leased_queue_by_message.pop(message_id, None)
        return True
