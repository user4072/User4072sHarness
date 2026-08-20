"""Tests for the OpenAI-compatible engine against a local fake endpoint."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ach.inference.openai_compat import OpenAICompatEngine


class FakeCompletions(BaseHTTPRequestHandler):
    """Records the last request and answers a canned chat completion."""

    requests: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeCompletions.requests.append(
            {"path": self.path, "headers": dict(self.headers), "body": body}
        )
        if "bogus" in self.path:
            payload = b'{"error": "boom"}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        response = {
            "choices": [{"message": {"role": "assistant", "content": '{"action": "ANSWER", "content": "42"}'}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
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
    FakeCompletions.requests = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeCompletions)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


def test_infer_roundtrip(server):
    engine = OpenAICompatEngine("gpt-4o-mini", base_url=server, api_key="sk-test")
    result = engine.infer("What is 6*7?", response_format="json")

    assert "42" in result.text
    assert result.stats.prompt_tokens == 11
    assert result.stats.completion_tokens == 7
    assert result.stats.total_tokens == 18
    assert result.stats.latency_ms > 0

    sent = FakeCompletions.requests[-1]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer sk-test"
    assert sent["body"]["model"] == "gpt-4o-mini"
    assert sent["body"]["messages"] == [{"role": "user", "content": "What is 6*7?"}]
    assert sent["body"]["response_format"] == {"type": "json_object"}
    assert sent["body"]["stream"] is False


def test_budget_caps_max_tokens(server):
    engine = OpenAICompatEngine(
        "gpt-4o-mini", base_url=server, api_key="sk-test", max_tokens=1024
    )
    engine.infer("prompt", budget=1.0)
    sent = FakeCompletions.requests[-1]
    # budget 1.0 -> max(64, 1024 * 0.2) = 204
    assert sent["body"]["max_tokens"] == 204


def test_token_cost_accounting(server):
    engine = OpenAICompatEngine(
        "gpt-4o-mini", base_url=server, api_key="sk-test",
        fixed_cost=0.5, token_cost=0.1,
    )
    result = engine.infer("prompt")
    assert result.stats.cost == pytest.approx(0.5 + 0.1 * 7)


def test_missing_api_key_rejected(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAICompatEngine("gpt-4o-mini")


def test_http_error_is_wrapped(server):
    engine = OpenAICompatEngine("gpt-4o-mini", base_url=server, api_key="sk-test")
    # The fake endpoint answers 500 on paths containing "bogus".
    engine.base_url = server + "/bogus"
    with pytest.raises(RuntimeError, match="HTTP 500"):
        engine.infer("prompt")
