"""Tests for the OpenAI chat-completions backend (future.openai_backend).

A queue-driven fake provider (stdlib http.server) serves canned responses
on 127.0.0.1, so the full adapter path — request shape, error mapping,
usage accounting — runs without network access or real keys.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from future import nodes
from future.backend import BackendConfigError, BackendError, ToolCall
from future.openai_backend import OpenAIBackend


class FakeProvider:
    """Queue-driven fake chat-completions server bound to 127.0.0.1."""

    def __init__(self):
        self.requests = []
        self.auth_headers = []
        self.responses = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                outer.requests.append(json.loads(body))
                outer.auth_headers.append(
                    self.headers.get("Authorization", "")
                )
                if not outer.responses:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b'{"error": {"message": "queue empty"}}')
                    return
                status, payload = outer.responses.pop(0)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread.start()

    @property
    def url(self):
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def queue(self, status, body):
        self.responses.append((status, body))

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def provider():
    server = FakeProvider()
    yield server
    server.close()


def completion(
    content="hello", prompt_tokens=10, completion_tokens=5, tool_calls=None
):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


ARGS = {
    "agent_name": "A",
    "system": "be brief",
    "prompt": "hello world",
    "yields_type": "string",
    "schema": None,
    "granted": (),
}

SCHEMA = nodes.SchemaDecl(
    name="S",
    fields=(
        nodes.SchemaField(name="summary", type_name="string", line=1, col=1),
        nodes.SchemaField(name="confidence", type_name="number", line=1, col=1),
    ),
    line=1,
    col=1,
)


def make_backend(provider, **overrides):
    params = {
        "api_key": "test-key",
        "base_url": provider.url,
        "model": "test-model",
        "usd_per_mtok": 2.0,
        "http_timeout": 5.0,
    }
    params.update(overrides)
    return OpenAIBackend(**params)


class TestRequestShape:
    def test_request_shape_and_auth(self, provider):
        provider.queue(200, completion())
        make_backend(provider).respond(
            ARGS["agent_name"],
            ARGS["system"],
            ARGS["prompt"],
            ARGS["yields_type"],
            ARGS["schema"],
            (("web.search", "read"),),
        )
        request = provider.requests[0]
        assert request["model"] == "test-model"
        assert request["messages"] == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello world"},
        ]
        assert request["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "web.search",
                    "description": (
                        "Search the web (mock: deterministic results)"
                    ),
                    "parameters": {"type": "object"},
                },
            }
        ]
        assert provider.auth_headers == ["Bearer test-key"]

    def test_no_tools_without_grants(self, provider):
        provider.queue(200, completion())
        make_backend(provider).respond(**ARGS)
        assert "tools" not in provider.requests[0]

    @pytest.mark.parametrize(
        "yields_type,phrase,content",
        [
            ("map", "single JSON object", '{"summary": "s"}'),
            ("number", "single JSON number", "42"),
            ("bool", "single JSON boolean", "true"),
            ("list", "single JSON array", '["a"]'),
        ],
    )
    def test_shape_instruction_added(
        self, provider, yields_type, phrase, content
    ):
        provider.queue(200, completion(content=content))
        make_backend(provider).respond(
            **{**ARGS, "yields_type": yields_type}
        )
        system = provider.requests[0]["messages"][0]
        assert system["role"] == "system"
        assert phrase in system["content"]

    def test_schema_fields_in_instruction(self, provider):
        provider.queue(
            200, completion(content='{"summary": "s", "confidence": 0.5}')
        )
        make_backend(provider).respond(
            **{**ARGS, "yields_type": "map", "schema": SCHEMA}
        )
        system = provider.requests[0]["messages"][0]["content"]
        assert "summary (string), confidence (number)" in system

    def test_string_yields_get_no_instruction(self, provider):
        provider.queue(200, completion())
        make_backend(provider).respond(**ARGS)  # yields_type: string
        messages = provider.requests[0]["messages"]
        assert messages[0]["content"] == "be brief"


class TestResponseParsing:
    def test_string_passthrough(self, provider):
        provider.queue(200, completion(content="hello"))
        turn = make_backend(provider).respond(**ARGS)
        assert turn.response == "hello"
        assert turn.tool_calls == ()
        assert turn.usage.prompt_tokens == 10
        assert turn.usage.response_tokens == 5
        assert abs(turn.usage.usd - 15 / 1_000_000 * 2.0) < 1e-12
        assert turn.usage.seconds >= 0

    @pytest.mark.parametrize(
        "yields_type,content,value",
        [
            (
                "map",
                '{"summary": "s", "confidence": 0.5}',
                {"summary": "s", "confidence": 0.5},
            ),
            ("number", "42", 42),
            ("bool", "true", True),
            ("list", '["a", "b"]', ["a", "b"]),
        ],
    )
    def test_json_yields_parsed(self, provider, yields_type, content, value):
        provider.queue(200, completion(content=content))
        turn = make_backend(provider).respond(
            **{**ARGS, "yields_type": yields_type}
        )
        assert turn.response == value

    def test_fenced_json_parsed(self, provider):
        provider.queue(
            200, completion(content='```json\n{"summary": "s"}\n```')
        )
        turn = make_backend(provider).respond(**{**ARGS, "yields_type": "map"})
        assert turn.response == {"summary": "s"}

    def test_prose_wrapped_json_parsed(self, provider):
        provider.queue(
            200, completion(content='Sure! {"summary": "s"} hope this helps')
        )
        turn = make_backend(provider).respond(**{**ARGS, "yields_type": "map"})
        assert turn.response == {"summary": "s"}

    def test_tool_calls_parsed(self, provider):
        raw_calls = [
            {
                "id": "1",
                "type": "function",
                "function": {
                    "name": "web.search",
                    "arguments": '{"query": "cats"}',
                },
            }
        ]
        provider.queue(200, completion(content=None, tool_calls=raw_calls))
        turn = make_backend(provider).respond(**ARGS)
        assert turn.tool_calls == (
            ToolCall(tool="web.search", args={"query": "cats"}),
        )
        assert turn.response is None  # tool-call-only turn

    def test_invalid_json_is_retryable(self, provider):
        provider.queue(200, completion(content="not json at all"))
        with pytest.raises(BackendError) as caught:
            make_backend(provider).respond(**{**ARGS, "yields_type": "map"})
        assert caught.value.retryable

    def test_empty_content_for_json_yields_is_retryable(self, provider):
        provider.queue(200, completion(content=""))
        with pytest.raises(BackendError) as caught:
            make_backend(provider).respond(**{**ARGS, "yields_type": "map"})
        assert caught.value.retryable

    def test_malformed_tool_arguments_are_retryable(self, provider):
        raw_calls = [
            {
                "id": "1",
                "type": "function",
                "function": {"name": "web.search", "arguments": "{bad"},
            }
        ]
        provider.queue(200, completion(tool_calls=raw_calls))
        with pytest.raises(BackendError) as caught:
            make_backend(provider).respond(**ARGS)
        assert caught.value.retryable
        assert "malformed JSON" in str(caught.value)


class TestErrorMapping:
    def test_http_500_is_retryable(self, provider):
        provider.queue(500, {"error": {"message": "upstream exploded"}})
        with pytest.raises(BackendError) as caught:
            make_backend(provider).respond(**ARGS)
        assert caught.value.retryable
        assert "HTTP 500" in str(caught.value)
        assert "upstream exploded" in str(caught.value)

    def test_http_429_is_retryable(self, provider):
        provider.queue(429, {"error": {"message": "rate limited"}})
        with pytest.raises(BackendError) as caught:
            make_backend(provider).respond(**ARGS)
        assert caught.value.retryable

    def test_http_401_is_hard(self, provider):
        provider.queue(401, {"error": {"message": "bad key"}})
        with pytest.raises(BackendError) as caught:
            make_backend(provider).respond(**ARGS)
        assert not caught.value.retryable
        assert "bad key" in str(caught.value)

    def test_http_404_is_hard(self, provider):
        provider.queue(404, {"error": {"message": "nope"}})
        with pytest.raises(BackendError) as caught:
            make_backend(provider).respond(**ARGS)
        assert not caught.value.retryable

    def test_connection_refused_is_retryable(self):
        backend = OpenAIBackend(
            api_key="k",
            base_url="http://127.0.0.1:1",
            model="m",
            usd_per_mtok=2.0,
            http_timeout=2.0,
        )
        with pytest.raises(BackendError) as caught:
            backend.respond(**ARGS)
        assert caught.value.retryable

    def test_missing_usage_is_retryable(self, provider):
        body = completion()
        del body["usage"]
        provider.queue(200, body)
        with pytest.raises(BackendError) as caught:
            make_backend(provider).respond(**ARGS)
        assert caught.value.retryable

    def test_missing_choices_is_retryable(self, provider):
        provider.queue(200, {"id": "x"})
        with pytest.raises(BackendError) as caught:
            make_backend(provider).respond(**ARGS)
        assert caught.value.retryable

    def test_api_key_never_leaks_into_errors(self, provider):
        provider.queue(401, {"error": {"message": "bad key"}})
        with pytest.raises(BackendError) as caught:
            make_backend(provider, api_key="super-secret-key").respond(**ARGS)
        assert "super-secret-key" not in str(caught.value)
        refused = OpenAIBackend(
            api_key="super-secret-key",
            base_url="http://127.0.0.1:1",
            model="m",
            usd_per_mtok=2.0,
            http_timeout=2.0,
        )
        with pytest.raises(BackendError) as caught:
            refused.respond(**ARGS)
        assert "super-secret-key" not in str(caught.value)


class TestBudgets:
    def test_estimate_covers_actual_usage(self, provider):
        provider.queue(
            200,
            completion(content="hello", prompt_tokens=10, completion_tokens=5),
        )
        backend = make_backend(provider)
        estimate = backend.estimate_usage(**ARGS)
        turn = backend.respond(**ARGS)
        for unit in ("tokens", "usd", "seconds"):
            assert estimate.for_unit(unit) >= turn.usage.for_unit(unit), unit

    def test_estimate_counts_granted_tools(self):
        backend = OpenAIBackend(api_key="k", base_url="http://127.0.0.1:1")
        bare = backend.estimate_usage(**ARGS)
        armed = backend.estimate_usage(
            **{**ARGS, "granted": (("web.search", "read"),)}
        )
        assert armed.prompt_tokens > bare.prompt_tokens


class TestConfiguration:
    def test_from_env_requires_key(self, monkeypatch):
        monkeypatch.delenv("FUTURE_API_KEY", raising=False)
        with pytest.raises(BackendConfigError, match="FUTURE_API_KEY"):
            OpenAIBackend.from_env()

    def test_from_env_reads_overrides(self, monkeypatch):
        monkeypatch.setenv("FUTURE_API_KEY", "sk-test")
        monkeypatch.setenv("FUTURE_MODEL", "gpt-test")
        monkeypatch.setenv("FUTURE_BASE_URL", "http://127.0.0.1:9")
        monkeypatch.setenv("FUTURE_USD_PER_MTOK", "3.5")
        backend = OpenAIBackend.from_env()
        assert backend._model == "gpt-test"
        assert backend._base_url == "http://127.0.0.1:9"
        assert backend._usd_per_mtok == 3.5

    def test_from_env_rejects_bad_numbers(self, monkeypatch):
        monkeypatch.setenv("FUTURE_API_KEY", "sk-test")
        monkeypatch.setenv("FUTURE_USD_PER_MTOK", "not-a-number")
        with pytest.raises(BackendConfigError, match="FUTURE_USD_PER_MTOK"):
            OpenAIBackend.from_env()

    @pytest.mark.parametrize(
        "kwargs,fragment",
        [
            ({"api_key": ""}, "api_key"),
            ({"api_key": "k", "base_url": "ftp://x"}, "http"),
            ({"api_key": "k", "usd_per_mtok": 0}, "usd_per_mtok"),
            ({"api_key": "k", "http_timeout": 0}, "http_timeout"),
        ],
    )
    def test_constructor_validates(self, kwargs, fragment):
        with pytest.raises(BackendConfigError, match=fragment):
            OpenAIBackend(**kwargs)
