"""Tests for the OpenAI-compatible engine against a local fake endpoint."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ach.inference.openai_compat import OpenAICompatEngine


class FakeCompletions(BaseHTTPRequestHandler):
    """Records the last request and answers a canned chat completion."""

    requests: list[dict] = []
    flaky_remaining: int = 0
    error_payload_remaining: int = 0
    error_str_remaining: int = 0
    error_content_remaining: int = 0
    slow_remaining: int = 0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeCompletions.requests.append(
            {"path": self.path, "headers": dict(self.headers), "body": body}
        )
        if "flaky" in self.path and FakeCompletions.flaky_remaining > 0:
            FakeCompletions.flaky_remaining -= 1
            payload = b'{"error": "rate limited"}'
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if "errpayload" in self.path and FakeCompletions.error_payload_remaining > 0:
            FakeCompletions.error_payload_remaining -= 1
            # HTTP 200 but the body is an error object (gateway behavior).
            response = {"error": {"message": "The server had an error while processing"}}
            payload = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if "errstr" in self.path and FakeCompletions.error_str_remaining > 0:
            FakeCompletions.error_str_remaining -= 1
            # HTTP 200 with a *string* error payload (observed in the wild).
            response = {"error": "The model was interrupted before completing"}
            payload = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if "errcontent" in self.path and FakeCompletions.error_content_remaining > 0:
            FakeCompletions.error_content_remaining -= 1
            # A normal envelope whose message content is itself an error JSON.
            response = {
                "choices": [{"message": {"role": "assistant",
                                          "content": '{"error": "The model produced an invalid response"}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
            payload = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if "slow" in self.path and FakeCompletions.slow_remaining > 0:
            FakeCompletions.slow_remaining -= 1
            # Stall past the client's read timeout, then answer normally.
            time.sleep(1.0)
        if "bogus" in self.path:
            payload = b'{"error": "boom"}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if "reason" in self.path:
            response = {
                "choices": [{"message": {"role": "assistant", "content": "4",
                                          "reasoning_content": "2+2 is 4"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }
            payload = json.dumps(response).encode("utf-8")
            self.send_response(200)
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
    FakeCompletions.flaky_remaining = 0
    FakeCompletions.error_payload_remaining = 0
    FakeCompletions.error_str_remaining = 0
    FakeCompletions.error_content_remaining = 0
    FakeCompletions.slow_remaining = 0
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
    # A full step (budget >= 1.0) gets the full generation cap: reasoning
    # models spend tokens on their chain of thought before the answer.
    engine.infer("prompt", budget=1.0)
    assert FakeCompletions.requests[-1]["body"]["max_tokens"] == 1024
    # Sub-1.0 budgets are probes: scaled down, floored at 256 so the JSON
    # protocol object survives.
    engine.infer("prompt", budget=0.5)
    assert FakeCompletions.requests[-1]["body"]["max_tokens"] == 512
    engine.infer("prompt", budget=0.1)
    assert FakeCompletions.requests[-1]["body"]["max_tokens"] == 256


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
    engine = OpenAICompatEngine(
        "gpt-4o-mini", base_url=server, api_key="sk-test", max_retries=0
    )
    # The fake endpoint answers 500 on paths containing "bogus".
    engine.base_url = server + "/bogus"
    with pytest.raises(RuntimeError, match="HTTP 500"):
        engine.infer("prompt")


def test_retries_on_rate_limit(server):
    FakeCompletions.flaky_remaining = 1
    engine = OpenAICompatEngine(
        "gpt-4o-mini",
        base_url=server,
        api_key="sk-test",
        retry_base_delay=0.01,
    )
    engine.base_url = server + "/flaky"
    result = engine.infer("prompt")

    assert "42" in result.text
    flaky_hits = [r for r in FakeCompletions.requests if "flaky" in r["path"]]
    assert len(flaky_hits) == 2


def test_rate_limit_exhausts_retries(server):
    FakeCompletions.flaky_remaining = 10
    engine = OpenAICompatEngine(
        "gpt-4o-mini",
        base_url=server,
        api_key="sk-test",
        max_retries=2,
        retry_base_delay=0.01,
    )
    engine.base_url = server + "/flaky"
    with pytest.raises(RuntimeError, match="HTTP 429"):
        engine.infer("prompt")
    flaky_hits = [r for r in FakeCompletions.requests if "flaky" in r["path"]]
    assert len(flaky_hits) == 3


def test_pacing_spaces_requests(server):
    engine = OpenAICompatEngine(
        "gpt-4o-mini", base_url=server, api_key="sk-test", min_interval=0.3
    )
    start = time.monotonic()
    engine.infer("prompt")
    engine.infer("prompt")
    assert time.monotonic() - start >= 0.28


def test_reasoning_content_surfaced(server):
    engine = OpenAICompatEngine("gpt-4o-mini", base_url=server, api_key="sk-test")
    engine.base_url = server + "/reason"
    result = engine.infer("prompt")
    assert result.text == "4"
    assert result.reasoning == "2+2 is 4"


def test_error_payload_in_200_is_retried(server):
    FakeCompletions.error_payload_remaining = 1
    engine = OpenAICompatEngine(
        "gpt-4o-mini", base_url=server, api_key="sk-test", retry_base_delay=0.01
    )
    engine.base_url = server + "/errpayload"
    result = engine.infer("prompt")
    assert "42" in result.text
    hits = [r for r in FakeCompletions.requests if "errpayload" in r["path"]]
    assert len(hits) == 2

def test_string_error_payload_in_200_is_retried(server):
    FakeCompletions.error_str_remaining = 1
    engine = OpenAICompatEngine(
        "gpt-4o-mini", base_url=server, api_key="sk-test", retry_base_delay=0.01
    )
    engine.base_url = server + "/errstr"
    result = engine.infer("prompt")
    assert "42" in result.text
    hits = [r for r in FakeCompletions.requests if "errstr" in r["path"]]
    assert len(hits) == 2

def test_error_content_in_choices_is_retried(server):
    FakeCompletions.error_content_remaining = 1
    engine = OpenAICompatEngine(
        "gpt-4o-mini", base_url=server, api_key="sk-test", retry_base_delay=0.01
    )
    engine.base_url = server + "/errcontent"
    result = engine.infer("prompt")
    assert "42" in result.text
    hits = [r for r in FakeCompletions.requests if "errcontent" in r["path"]]
    assert len(hits) == 2

def test_read_timeout_is_retried(server):
    FakeCompletions.slow_remaining = 1
    engine = OpenAICompatEngine(
        "gpt-4o-mini",
        base_url=server,
        api_key="sk-test",
        timeout=0.2,
        retry_base_delay=0.01,
    )
    engine.base_url = server + "/slow"
    result = engine.infer("prompt")
    assert "42" in result.text
    hits = [r for r in FakeCompletions.requests if "slow" in r["path"]]
    assert len(hits) == 2

def test_read_timeout_exhausts_retries(server):
    FakeCompletions.slow_remaining = 10
    engine = OpenAICompatEngine(
        "gpt-4o-mini",
        base_url=server,
        api_key="sk-test",
        timeout=0.2,
        max_retries=1,
        retry_base_delay=0.01,
    )
    engine.base_url = server + "/slow"
    with pytest.raises(RuntimeError, match="timed out|Timeout"):
        engine.infer("prompt")
