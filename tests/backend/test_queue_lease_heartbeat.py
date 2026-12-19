from __future__ import annotations

from cvat_harness.server.queue import InMemoryWorkQueue


def test_in_memory_queue_lease_can_be_renewed_without_reclaim(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("cvat_harness.server.queue.time.time", lambda: now[0])
    queue = InMemoryWorkQueue()
    queue.enqueue("gpu", "run-key-1", {"run_id": "run-1"})
    message = queue.lease("gpu", lease_seconds=10)
    assert message is not None

    now[0] = 109.0
    assert queue.extend(message.message_id, message.lease_token, lease_seconds=20)
    now[0] = 115.0
    assert queue.lease("gpu", lease_seconds=10) is None

    now[0] = 130.0
    reclaimed = queue.lease("gpu", lease_seconds=10)
    assert reclaimed is not None
    assert reclaimed.message_id == message.message_id
    assert reclaimed.lease_token != message.lease_token


def test_in_memory_queue_rejects_stale_lease_extension():
    queue = InMemoryWorkQueue()
    queue.enqueue("gpu", "run-key-2", {"run_id": "run-2"})
    message = queue.lease("gpu", lease_seconds=60)
    assert message is not None
    assert not queue.extend(message.message_id, "not-the-current-token", lease_seconds=60)
