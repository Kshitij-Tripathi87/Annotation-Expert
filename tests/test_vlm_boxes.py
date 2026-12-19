import json

import numpy as np
import pytest

from cvat_harness.backends import vlm_boxes
from cvat_harness.backends.base import build_proposers
from cvat_harness.backends.vlm_boxes import VLMBoxProposer, parse_boxes
from cvat_harness.config import BackendSpec, load_config


def reply(content):
    return {"choices": [{"message": {"content": content}}]}


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def fake_urlopen(monkeypatch, payload):
    calls = []

    def fn(req, timeout=0):
        calls.append((req, timeout))
        return FakeResponse(payload)

    monkeypatch.setattr(vlm_boxes.urllib.request, "urlopen", fn)
    return calls


BOXES = """```json
{"boxes": [
  {"x_min": 0.1, "y_min": 0.1, "x_max": 0.2, "y_max": 0.2, "label": "crate", "score": 0.9},
  {"x_min": 0.5, "y_min": 0.5, "x_max": 0.75, "y_max": 0.75, "label": "ball", "score": 0.8},
  {"x_min": 0.0, "y_min": 0.0, "x_max": 0.1, "y_max": 0.1, "label": "dragon", "score": 0.9},
  {"x_min": 0.0, "y_min": 0.0, "x_max": 0.1, "y_max": 0.1, "label": "cone", "score": 1.5},
  {"x_min": 0.4, "y_min": 0.1, "x_max": 0.2, "y_max": 0.3, "label": "cone", "score": 0.7},
  {"x_min": 0.0, "y_min": 0.0, "x_max": 1.2, "y_max": 0.1, "label": "cone", "score": 0.7}
]}
```"""


def test_parse_boxes_valid_and_drops_invalid(cfg):
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    cands, dropped = parse_boxes(BOXES, cfg.classes, img.shape)
    assert dropped == 4 and len(cands) == 2
    crate = next(c for c in cands if c.label == "crate")
    assert crate.model_box == (20, 10, 40, 20)          # normalized -> 200x100 pixels
    assert crate.mask.shape == (100, 200)
    assert crate.mask.sum() == 20 * 10                   # rectangular mask, box-from-mask downstream
    assert crate.score == 0.9 and crate.source == "vlm_boxes"
    ys, xs = np.where(crate.mask)
    assert (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) == crate.model_box


def test_parse_boxes_requires_envelope(cfg):
    with pytest.raises(ValueError):
        parse_boxes('{"detections": []}', cfg.classes, (10, 10, 3))


def test_proposer_end_to_end_with_fake_transport(cfg, monkeypatch):
    calls = fake_urlopen(monkeypatch, reply(BOXES))
    p = VLMBoxProposer(cfg, base_url="http://localhost:1234/v1", model="m", name="vlm_test")
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    out = p.propose(img, 7)
    assert len(out) == 2 and p.dropped == 4 and p.errors == 0
    assert all(c.source == "vlm_test" for c in out)
    req, timeout = calls[0]
    body = json.loads(req.data)
    assert req.full_url == "http://localhost:1234/v1/chat/completions" and timeout == 60.0
    assert body["model"] == "m" and body["temperature"] == 0.0
    text = body["messages"][1]["content"][0]["text"]
    assert "Frame index: 7" in text and "crate" in text and "Do not confuse with: cone" in text


def test_proposer_endpoint_down_returns_zero_and_counts(cfg, monkeypatch):
    def down(req, timeout=0):
        raise OSError("offline")

    monkeypatch.setattr(vlm_boxes.urllib.request, "urlopen", down)
    p = VLMBoxProposer(cfg, base_url="http://offline/v1", model="m")
    assert p.propose(np.zeros((10, 10, 3), dtype=np.uint8), 0) == []
    assert p.errors == 1                                  # never fabricates detections


def test_proposer_unparseable_reply_returns_zero(cfg, monkeypatch):
    fake_urlopen(monkeypatch, reply("I see several objects but refuse to output JSON."))
    p = VLMBoxProposer(cfg, base_url="http://x/v1", model="m")
    assert p.propose(np.zeros((10, 10, 3), dtype=np.uint8), 0) == []
    assert p.errors == 1


def test_registered_and_demo_config_loads(cfg):
    cfg.proposers = [BackendSpec("vlm_boxes", {"base_url": "http://x/v1", "model": "m"})]
    (p,) = build_proposers(cfg)
    assert isinstance(p, VLMBoxProposer)

    import os
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "demo_org.yaml")
    demo = load_config(path)
    assert demo.chunk_frames == 300
    assert demo.proposers[0].backend == "vlm_boxes"
    assert demo.verifier.backend == "openai_compat"
