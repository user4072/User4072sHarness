"""Tests for the Ollama engine payload construction (fake local endpoint)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ach.inference.llm import OllamaEngine


class FakeGenerate(BaseHTTPRequestHandler):
    """Records the last request body and answers a canned completion."""

    requests: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeGenerate.requests.append(body)
        response = {
            "response": "exact rfl",
            "prompt_eval_count": 10,
            "eval_count": 3,
        }
        payload = json.dumps(response).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # silence request logging
        pass


@pytest.fixture()
def server():
    FakeGenerate.requests = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeGenerate)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_default_payload(server):
    engine = OllamaEngine(model="m", base_url=server)
    result = engine.infer("hello")
    assert result.text == "exact rfl"
    body = FakeGenerate.requests[-1]
    assert body["model"] == "m"
    assert body["prompt"] == "hello"
    assert body["stream"] is False
    assert body["options"]["num_predict"] == 1024
    assert "template" not in body


def test_extra_payload_top_level_fields(server):
    engine = OllamaEngine(
        model="m",
        base_url=server,
        extra_payload={"template": "{{ .Prompt }}", "keep_alive": "60m"},
    )
    engine.infer("hello")
    body = FakeGenerate.requests[-1]
    assert body["template"] == "{{ .Prompt }}"
    assert body["keep_alive"] == "60m"


def test_options_and_extra_payload_coexist(server):
    engine = OllamaEngine(
        model="m",
        base_url=server,
        num_predict=2048,
        extra_payload={"template": "{{ .Prompt }}"},
        temperature=1.0,
        top_p=0.95,
    )
    engine.infer("hello")
    body = FakeGenerate.requests[-1]
    assert body["options"] == {"num_predict": 2048, "temperature": 1.0, "top_p": 0.95}
    assert body["template"] == "{{ .Prompt }}"


def test_format_still_applied(server):
    engine = OllamaEngine(model="m", base_url=server, response_format="json")
    engine.infer("hello")
    assert FakeGenerate.requests[-1]["format"] == "json"
