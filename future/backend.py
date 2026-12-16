"""Backend seam: shared types, errors, and the seeded mock (SPEC.md §1, §6).

The mock derives every response from a PRNG seeded by (seed, agent name,
prompt hash), so identical inputs produce identical runs — no API keys,
no network, full reproducibility. It also proposes tool calls
(prompt-triggered, granted-only); the runtime enforces grants before
execution. Backends are untrusted seams: real transports are opt-in,
never the default. KNOWN_MODELS is the closed set of model names a
program may declare; the static checker rejects anything else.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Protocol

from future import nodes


@dataclass(frozen=True)
class ToolCall:
    """A tool call proposed by the backend; the runtime checks grants."""

    tool: str
    args: dict


@dataclass(frozen=True)
class Usage:
    """Resource usage for one model turn, per SPEC.md budget units."""

    prompt_tokens: int
    response_tokens: int
    usd: float
    seconds: float

    def for_unit(self, unit: str) -> float:
        """Return usage expressed in a budget unit (tokens/usd/seconds)."""
        if unit == "tokens":
            return float(self.prompt_tokens + self.response_tokens)
        if unit == "usd":
            return self.usd
        if unit == "seconds":
            return self.seconds
        raise ValueError(f"unknown budget unit {unit!r}")


@dataclass(frozen=True)
class ModelTurn:
    """One model turn: proposed tool calls, the response, and usage."""

    tool_calls: tuple[ToolCall, ...]
    response: object
    usage: Usage


KNOWN_MODELS = ("mock", "openai")


class BackendError(Exception):
    """A backend transport or response failure.

    Retryable errors honor the step's retry policy; hard errors fail the
    step immediately. Messages must never contain credentials.
    """

    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class BackendConfigError(Exception):
    """The backend is misconfigured (missing key, bad URL) — exit 2."""


class Backend(Protocol):
    """The seam real providers plug into; mock-backed by default."""

    def estimate_usage(
        self,
        agent_name: str,
        system: str | None,
        prompt: str,
        yields_type: str | None,
        schema: nodes.SchemaDecl | None,
        granted: tuple[tuple[str, str], ...],
    ) -> Usage: ...

    def respond(
        self,
        agent_name: str,
        system: str | None,
        prompt: str,
        yields_type: str | None,
        schema: nodes.SchemaDecl | None,
        granted: tuple[tuple[str, str], ...],
    ) -> ModelTurn: ...


_PRICE_PER_TOKEN = 0.000005
_VERDICTS = ("plausible", "well-supported", "contested", "promising")
_TRIGGERS: dict[str, tuple[str, ...]] = {
    "web.search": ("search", "find", "sources"),
    "web.fetch": ("fetch", "url", "page"),
    "web.download": ("download",),
    "fs.read": ("read file", "read from"),
    "fs.write": ("write", "save"),
    "fs.list": ("list", "directory", "files"),
    "http.post": ("post", "publish", "send"),
    "http.get": ("get url", "retrieve", "http get"),
}


class MockBackend:
    """Seeded, content-keyed mock model with deterministic behavior."""

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed

    def estimate_usage(
        self,
        agent_name: str,
        system: str | None,
        prompt: str,
        yields_type: str | None,
        schema: nodes.SchemaDecl | None,
        granted: tuple[tuple[str, str], ...],
    ) -> Usage:
        """Fail-closed pre-check input: the exact usage respond() reports."""
        return self.respond(
            agent_name, system, prompt, yields_type, schema, granted
        ).usage

    def respond(
        self,
        agent_name: str,
        system: str | None,
        prompt: str,
        yields_type: str | None,
        schema: nodes.SchemaDecl | None,
        granted: tuple[tuple[str, str], ...],
    ) -> ModelTurn:
        """Produce the deterministic turn for (seed, agent, prompt)."""
        rng = self._rng(agent_name, prompt, system)
        calls = self._propose_calls(prompt, granted)
        response = self._response(rng, prompt, yields_type, schema)
        usage = self._usage(rng, system, prompt, response)
        return ModelTurn(tool_calls=calls, response=response, usage=usage)

    # ------------------------------------------------------------------

    def _rng(
        self, agent_name: str, prompt: str, system: str | None
    ) -> random.Random:
        key = hashlib.sha256(
            (system or "").encode("utf-8") + b"\x00" + prompt.encode("utf-8")
        )
        return random.Random(f"{self._seed}|{agent_name}|{key.hexdigest()}")

    def _propose_calls(
        self, prompt: str, granted: tuple[tuple[str, str], ...]
    ) -> tuple[ToolCall, ...]:
        lower = prompt.lower()
        calls: list[ToolCall] = []
        for tool, _scope in granted:
            triggers = _TRIGGERS.get(tool, ())
            if not any(word in lower for word in triggers):
                continue
            calls.append(ToolCall(tool=tool, args=self._call_args(tool, prompt)))
        return tuple(calls)

    def _call_args(self, tool: str, prompt: str) -> dict:
        keywords = " ".join(prompt.split()[:8]) or "query"
        if tool == "web.search":
            return {"query": keywords}
        if tool == "web.fetch":
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
            return {"url": f"https://example.com/{digest}"}
        if tool == "fs.read":
            return {"path": "input.txt"}
        if tool == "fs.write":
            return {"path": "report.md", "content": f"Mock report:\n{keywords}\n"}
        if tool == "fs.list":
            return {"path": "."}
        if tool == "web.download":
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
            return {"url": f"https://example.com/{digest}", "path": "page.html"}
        if tool == "http.get":
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
            return {"url": f"https://example.com/{digest}"}
        return {"url": "https://example.com/api", "payload": {"prompt": keywords}}

    def _response(
        self,
        rng: random.Random,
        prompt: str,
        yields_type: str | None,
        schema: nodes.SchemaDecl | None,
    ) -> object:
        if yields_type == "map":
            return self._map_response(rng, prompt, schema)
        if yields_type == "string":
            keywords = " ".join(prompt.split()[:6]) or "the query"
            return f"Mock analysis of {keywords}: {rng.choice(_VERDICTS)}."
        if yields_type == "number":
            return round(rng.uniform(0.0, 1.0), 3)
        if yields_type == "bool":
            return rng.random() < 0.5
        if yields_type == "list":
            count = rng.randint(2, 4)
            keywords = " ".join(prompt.split()[:4]) or "topic"
            return [f"{keywords} — source {i}" for i in range(1, count + 1)]
        return f"Mock turn for: {prompt[:60]}"

    def _map_response(
        self,
        rng: random.Random,
        prompt: str,
        schema: nodes.SchemaDecl | None,
    ) -> dict:
        keywords = " ".join(prompt.split()[:4]) or "the topic"
        if schema is None:
            return {
                "summary": f"Mock summary of {keywords}.",
                "confidence": round(rng.uniform(0.0, 1.0), 3),
            }
        fields: dict[str, object] = {}
        for spec in schema.fields:
            fields[spec.name] = self._field_value(
                rng, spec.name, spec.type_name, keywords
            )
        fields["note"] = f"mock response for {keywords}"  # extra: journaled
        return fields

    def _field_value(
        self,
        rng: random.Random,
        name: str,
        type_name: str,
        keywords: str,
    ) -> object:
        if type_name == "string":
            return f"mock {name} about {keywords}"
        if type_name == "number":
            return round(rng.uniform(0.0, 1.0), 3)
        if type_name == "bool":
            return rng.random() < 0.5
        if type_name == "list":
            return [f"{keywords} item {i}" for i in (1, 2)]
        return {"detail": f"mock {name}"}

    def _usage(
        self,
        rng: random.Random,
        system: str | None,
        prompt: str,
        response: object,
    ) -> Usage:
        prompt_words = len(((system or "") + " " + prompt).split())
        response_words = len(json.dumps(response, default=str).split())
        tokens_in = max(1, prompt_words)
        tokens_out = max(1, response_words)
        usd = round((tokens_in + tokens_out) * _PRICE_PER_TOKEN, 6)
        return Usage(
            prompt_tokens=tokens_in,
            response_tokens=tokens_out,
            usd=usd,
            seconds=round(rng.uniform(0.05, 0.5), 3),
        )
