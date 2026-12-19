"""The same verifier code serves a local vLLM/Ollama or a cloud endpoint. Prove it against a mock server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from cvat_harness.backends.openai_compat import OpenAICompatVerifier, build_messages, extract_json
from cvat_harness.types import VerifyRequest

REPLIES = []


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REPLIES.append(body)
        text = 'Sure!\n```json\n{"class": "ball", "is_whole_object": true, "boundary_quality": "good", ' \
               '"occluded": false, "confidence": 0.91, "reason": "matches definition"}\n```'
        out = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_extract_json_tolerates_chatter():
    assert extract_json('blah {"a": {"b": 1}} trailing')["a"]["b"] == 1


def test_openai_compat_roundtrip(cfg):
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    v = OpenAICompatVerifier(cfg, base_url=f"http://127.0.0.1:{srv.server_port}/v1", model="local-vlm")
    img = np.zeros((16, 16, 3), np.uint8)
    req = VerifyRequest(img, img, img, "ball", ["ball", "crate"], ["[definition:ball] round"],
                        [{"class": "crate", "is_negative": True, "crop": img}])
    out = v.verify(req)
    srv.shutdown()
    assert out["class"] == "ball" and out["confidence"] == 0.91
    sent = REPLIES[-1]
    assert sent["model"] == "local-vlm" and sent["temperature"] == 0.0
    kinds = [c["type"] for c in sent["messages"][1]["content"]]
    assert kinds.count("image_url") == 3                              # crop, outlined frame, exemplar
