"""OpenAI chat-completions backend (SPEC.md §6) — opt-in, fail-closed.

Selected per agent with `model: openai`. Configuration comes from the
environment, never from the program: FUTURE_API_KEY (required),
FUTURE_MODEL (default gpt-4o-mini), FUTURE_BASE_URL (default
https://api.openai.com/v1), FUTURE_USD_PER_MTOK (default 2.0, a
deliberately conservative ceiling), FUTURE_HTTP_TIMEOUT (default 60s).
Only the Python standard library is used.

Budgets stay fail-closed: estimate_usage reports a conservative worst
case (chars/3 prompt tokens plus framing and tool-definition
allowances, a fixed response allowance, and the full HTTP timeout as
elapsed time), so the pre-call budget check refuses turns that might
exceed a cap. A single turn can still overshoot its estimate; the next
turn is then refused. The API key lives only in the Authorization
header — it never appears in error messages or journals.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import time
import urllib.error
import urllib.request

from future import nodes
from future import tools as toolreg
from future.backend import (
    BackendConfigError,
    BackendError,
    ModelTurn,
    ToolCall,
    Usage,
)

_RESPONSE_TOKEN_ALLOWANCE = 512
_FRAMING_TOKENS = 16  # message envelopes, role markers, delimiters
_TOOL_DEF_TOKENS = 60  # per granted tool's function definition
_DEFAULT_MODEL = "gpt-4o-mini"
_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_USD_PER_MTOK = 2.0
_DEFAULT_HTTP_TIMEOUT = 60.0

_SHAPE_INSTRUCTIONS = {
    "map": "Respond with a single JSON object.",
    "number": "Respond with a single JSON number.",
    "bool": "Respond with a single JSON boolean.",
    "list": "Respond with a single JSON array.",
}


class OpenAIBackend:
    """Chat-completions adapter; the runtime still enforces every gate."""

    def __init__(
        self,
        api_key: str,
        base_url: str = _DEFAULT_BASE_URL,
        model: str = _DEFAULT_MODEL,
        usd_per_mtok: float = _DEFAULT_USD_PER_MTOK,
        http_timeout: float = _DEFAULT_HTTP_TIMEOUT,
    ) -> None:
        if not api_key:
            raise BackendConfigError("api_key must not be empty")
        if not base_url.startswith(("http://", "https://")):
            raise BackendConfigError(
                f"base_url must be an http(s) URL, got {base_url!r}"
            )
        if usd_per_mtok <= 0:
            raise BackendConfigError("usd_per_mtok must be positive")
        if http_timeout <= 0:
            raise BackendConfigError("http_timeout must be positive")
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._usd_per_mtok = usd_per_mtok
        self._http_timeout = http_timeout

    @classmethod
    def from_env(cls) -> "OpenAIBackend":
        """Build the backend from FUTURE_* env vars; fail closed."""
        api_key = os.environ.get("FUTURE_API_KEY", "")
        if not api_key:
            raise BackendConfigError(
                "FUTURE_API_KEY is not set; agents with model: openai "
                "need a key (real backends are opt-in)"
            )
        return cls(
            api_key=api_key,
            base_url=os.environ.get("FUTURE_BASE_URL", _DEFAULT_BASE_URL),
            model=os.environ.get("FUTURE_MODEL", _DEFAULT_MODEL),
            usd_per_mtok=_env_float(
                "FUTURE_USD_PER_MTOK", _DEFAULT_USD_PER_MTOK
            ),
            http_timeout=_env_float(
                "FUTURE_HTTP_TIMEOUT", _DEFAULT_HTTP_TIMEOUT
            ),
        )

    # -- Backend protocol ---------------------------------------------------

    def estimate_usage(
        self,
        agent_name: str,
        system: str | None,
        prompt: str,
        yields_type: str | None,
        schema: nodes.SchemaDecl | None,
        granted: tuple[tuple[str, str], ...],
    ) -> Usage:
        """Conservative worst case, so the pre-call budget check holds."""
        chars = len((system or "") + prompt)
        prompt_tokens = (
            max(1, math.ceil(chars / 3))
            + _FRAMING_TOKENS
            + _TOOL_DEF_TOKENS * len(granted)
        )
        total = prompt_tokens + _RESPONSE_TOKEN_ALLOWANCE
        return Usage(
            prompt_tokens=prompt_tokens,
            response_tokens=_RESPONSE_TOKEN_ALLOWANCE,
            usd=self._usd(total),
            seconds=self._http_timeout,
        )

    def respond(
        self,
        agent_name: str,
        system: str | None,
        prompt: str,
        yields_type: str | None,
        schema: nodes.SchemaDecl | None,
        granted: tuple[tuple[str, str], ...],
    ) -> ModelTurn:
        """One chat-completions call; raises BackendError on failure."""
        payload = self._payload(system, prompt, yields_type, schema, granted)
        started = time.monotonic()
        body = self._post(payload)
        elapsed = time.monotonic() - started
        message = self._message(body)
        tool_calls = self._tool_calls(message.get("tool_calls"))
        response = self._content(message.get("content"), yields_type)
        usage = self._usage(body, elapsed)
        return ModelTurn(tool_calls=tool_calls, response=response, usage=usage)

    # -- request construction -------------------------------------------------

    def _payload(
        self,
        system: str | None,
        prompt: str,
        yields_type: str | None,
        schema: nodes.SchemaDecl | None,
        granted: tuple[tuple[str, str], ...],
    ) -> dict:
        system_parts: list[str] = []
        if system:
            system_parts.append(system)
        instruction = self._shape_instruction(yields_type, schema)
        if instruction:
            system_parts.append(instruction)
        messages: list[dict] = []
        if system_parts:
            messages.append(
                {"role": "system", "content": "\n\n".join(system_parts)}
            )
        messages.append({"role": "user", "content": prompt})
        payload: dict = {"model": self._model, "messages": messages}
        tools = self._tools(granted)
        if tools:
            payload["tools"] = tools
        return payload

    def _shape_instruction(
        self, yields_type: str | None, schema: nodes.SchemaDecl | None
    ) -> str | None:
        if yields_type not in _SHAPE_INSTRUCTIONS:
            return None
        parts = [_SHAPE_INSTRUCTIONS[yields_type]]
        if schema is not None:
            fields = ", ".join(
                f"{spec.name} ({spec.type_name})" for spec in schema.fields
            )
            parts.append(f"It must contain the fields: {fields}.")
        return " ".join(parts)

    def _tools(self, granted: tuple[tuple[str, str], ...]) -> list[dict]:
        tools: list[dict] = []
        for name, _scope in granted:
            spec = toolreg.spec_for(name)
            if spec is None:
                continue  # the static checker already rejected unknown grants
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": {"type": "object"},
                    },
                }
            )
        return tools

    # -- transport ---------------------------------------------------------------

    def _post(self, payload: dict) -> dict:
        url = self._base_url + "/chat/completions"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self._http_timeout
            ) as raw:
                body = json.loads(raw.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except json.JSONDecodeError as exc:
            raise BackendError(
                "response body is not JSON", retryable=True
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            # URLError, timeouts, refused connections, truncated bodies
            raise BackendError(
                f"request failed: {exc}", retryable=True
            ) from exc
        if not isinstance(body, dict):
            raise BackendError(
                "response body is not a JSON object", retryable=True
            )
        return body

    def _http_error(self, exc: urllib.error.HTTPError) -> BackendError:
        status = exc.code
        retryable = status == 429 or status >= 500
        return BackendError(
            f"HTTP {status}: {self._error_detail(exc)}", retryable
        )

    def _error_detail(self, exc: urllib.error.HTTPError) -> str:
        try:
            raw = exc.read()
            body = json.loads(raw.decode("utf-8", "replace"))
        except (OSError, ValueError):
            return "request failed"
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        return "request failed"

    # -- response parsing -----------------------------------------------------------

    def _message(self, body: dict) -> dict:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BackendError("response has no choices", retryable=True)
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict):
            raise BackendError("response has no message", retryable=True)
        return message

    def _tool_calls(self, raw: object) -> tuple[ToolCall, ...]:
        if not isinstance(raw, list):
            return ()
        calls: list[ToolCall] = []
        for entry in raw:
            if not isinstance(entry, dict):
                raise BackendError("tool call is malformed", retryable=True)
            function = entry.get("function")
            if not isinstance(function, dict):
                raise BackendError("tool call is malformed", retryable=True)
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise BackendError(
                    "tool call has no function name", retryable=True
                )
            calls.append(ToolCall(tool=name, args=self._call_args(name, function)))
        return tuple(calls)

    def _call_args(self, name: str, function: dict) -> dict:
        args = function.get("arguments", "{}")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError as exc:
                raise BackendError(
                    f"tool call {name!r} has malformed JSON arguments",
                    retryable=True,
                ) from exc
        if not isinstance(args, dict):
            raise BackendError(
                f"tool call {name!r} arguments must be a JSON object",
                retryable=True,
            )
        return args

    def _content(self, content: object, yields_type: str | None) -> object:
        if yields_type is None or yields_type == "string":
            return content
        if not isinstance(content, str) or not content.strip():
            raise BackendError(
                "model returned no parsable content", retryable=True
            )
        return self._parse_json(content)

    def _parse_json(self, text: str) -> object:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        stripped = self._strip_surroundings(text)
        if stripped is not None:
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                pass
        raise BackendError("model response is not valid JSON", retryable=True)

    @staticmethod
    def _strip_surroundings(text: str) -> str | None:
        """Extract the first balanced JSON object/array from prose/fences."""
        in_string = False
        escaped = False
        start = -1
        opener = ""
        closer = ""
        depth = 0
        for index, char in enumerate(text):
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif start < 0 and char in "{[":
                start = index
                opener = char
                closer = "}" if char == "{" else "]"
                depth = 1
            elif start >= 0 and char == opener:
                depth += 1
            elif start >= 0 and char == closer:
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        return None

    def _usage(self, body: dict, elapsed: float) -> Usage:
        reported = body.get("usage")
        if not isinstance(reported, dict):
            raise BackendError("response has no usage", retryable=True)
        prompt_tokens = reported.get("prompt_tokens")
        response_tokens = reported.get("completion_tokens")
        if not isinstance(prompt_tokens, int) or not isinstance(
            response_tokens, int
        ):
            raise BackendError(
                "response usage lacks token counts", retryable=True
            )
        return Usage(
            prompt_tokens=prompt_tokens,
            response_tokens=response_tokens,
            usd=self._usd(prompt_tokens + response_tokens),
            seconds=round(elapsed, 3),
        )

    def _usd(self, total_tokens: int) -> float:
        return round(total_tokens / 1_000_000 * self._usd_per_mtok, 9)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise BackendConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise BackendConfigError(f"{name} must be positive, got {raw!r}")
    return value
