from __future__ import annotations

import json

import pytest

from cvat_harness.server.queue import SqsWorkQueue


class FakeSqs:
    def __init__(self):
        self.sent = []
        self.received = []
        self.visibility = []
        self.deleted = []

    def send_message(self, **kwargs):
        self.sent.append(kwargs)
        return {"MessageId": "sqs-msg-1"}

    def receive_message(self, **kwargs):
        self.received.append(kwargs)
        return {
            "Messages": [{
                "MessageId": "sqs-msg-1",
                "ReceiptHandle": "receipt-1",
                "Body": json.dumps({
                    "queue_name": "inference",
                    "idempotency_key": "run-1",
                    "payload": {
                        "run_id": "run-1",
                        "organization_id": "org-1",
                        "project_id": "project-1",
                    },
                }),
                "Attributes": {"ApproximateReceiveCount": "2"},
            }]
        }

    def change_message_visibility(self, **kwargs):
        self.visibility.append(kwargs)

    def delete_message(self, **kwargs):
        self.deleted.append(kwargs)


def test_sqs_fifo_enqueue_uses_tenant_project_group_and_idempotency_dedup():
    client = FakeSqs()
    queue = SqsWorkQueue({"inference": "https://sqs.us-east-1.amazonaws.com/123/pvh-inference.fifo"}, client=client)
    message_id = queue.enqueue(
        "inference",
        "run-1",
        {"run_id": "run-1", "organization_id": "org-1", "project_id": "project-1"},
    )
    assert message_id == "sqs-msg-1"
    sent = client.sent[0]
    assert sent["MessageGroupId"] != ""
    assert sent["MessageDeduplicationId"] != ""
    body = json.loads(sent["MessageBody"])
    assert body["payload"]["project_id"] == "project-1"


def test_sqs_visibility_lease_extends_and_acknowledges_receipt_handle():
    client = FakeSqs()
    queue = SqsWorkQueue({"inference": "https://sqs.us-east-1.amazonaws.com/123/pvh-inference.fifo"}, client=client)
    message = queue.lease("inference", lease_seconds=90)
    assert message is not None
    assert message.lease_token == "receipt-1"
    assert message.attempts == 2
    assert queue.extend(message.message_id, message.lease_token, lease_seconds=180)
    assert client.visibility[-1]["VisibilityTimeout"] == 180
    assert queue.ack(message.message_id, message.lease_token)
    assert client.deleted[-1]["ReceiptHandle"] == "receipt-1"


def test_sqs_nack_requeues_by_zero_visibility_and_rejects_unknown_receipt():
    client = FakeSqs()
    queue = SqsWorkQueue({"inference": "https://sqs.us-east-1.amazonaws.com/123/pvh-inference.fifo"}, client=client)
    message = queue.lease("inference")
    assert message is not None
    assert queue.nack(message.message_id, message.lease_token, requeue=True)
    assert client.visibility[-1]["VisibilityTimeout"] == 0
    assert not queue.ack("unknown-message", "unknown-receipt")


def test_sqs_requires_fifo_queue_urls_and_bounded_lease():
    with pytest.raises(ValueError, match="FIFO"):
        SqsWorkQueue({"inference": "https://sqs.example/standard-queue"}, client=FakeSqs())
    queue = SqsWorkQueue({"inference": "https://sqs.example/queue.fifo"}, client=FakeSqs())
    with pytest.raises(ValueError, match="12 hours"):
        queue.lease("inference", lease_seconds=50000)


def test_sqs_rejects_old_receipt_handle_after_reclaim():
    class ReclaimedSqs(FakeSqs):
        def __init__(self):
            super().__init__()
            self.receipts = iter(["receipt-old", "receipt-new"])

        def receive_message(self, **kwargs):
            receipt = next(self.receipts)
            return {
                "Messages": [{
                    "MessageId": "same-sqs-message",
                    "ReceiptHandle": receipt,
                    "Body": json.dumps({
                        "queue_name": "inference",
                        "idempotency_key": "run-1",
                        "payload": {"run_id": "run-1"},
                    }),
                    "Attributes": {"ApproximateReceiveCount": "1"},
                }]
            }

    client = ReclaimedSqs()
    queue = SqsWorkQueue(
        {"inference": "https://sqs.example/pvh.fifo"},
        client=client,
    )
    first = queue.lease("inference")
    second = queue.lease("inference")

    assert first is not None and second is not None
    assert first.message_id == second.message_id
    assert first.lease_token != second.lease_token
    assert not queue.extend(first.message_id, first.lease_token, lease_seconds=60)
    assert not queue.ack(first.message_id, first.lease_token)
    assert queue.ack(second.message_id, second.lease_token)
