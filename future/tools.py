"""Built-in tool registry and mock tool executions (SPEC.md §7).

Every tool declares a class — read or mutate. The static checker rejects
mutate grants on read-class tools up front; the runtime re-verifies every
call against grants before execution (defense in depth). fs.read/fs.write
are real but sandboxed to the run directory; web/http tools are
deterministic mocks.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass


class ToolError(Exception):
    """Raised when a tool execution fails (missing file, sandbox escape)."""


READ = "read"
MUTATE = "mutate"


@dataclass(frozen=True)
class ToolSpec:
    """Registry entry: a tool's name, class, and description."""

    name: str
    tool_class: str
    description: str


_REGISTRY: dict[str, ToolSpec] = {
    "web.search": ToolSpec(
        "web.search", READ, "Search the web (mock: deterministic results)"
    ),
    "web.fetch": ToolSpec(
        "web.fetch", READ, "Fetch a page as text (mock: deterministic)"
    ),
    "fs.read": ToolSpec("fs.read", READ, "Read a file inside the run directory"),
    "fs.write": ToolSpec("fs.write", MUTATE, "Write a file inside the run directory"),
    "http.post": ToolSpec("http.post", MUTATE, "POST a payload (mock transport)"),
}


def spec_for(name: str) -> ToolSpec | None:
    """Return the registry spec for a tool name, or None if unknown."""
    return _REGISTRY.get(name)


def registered_tools() -> tuple[str, ...]:
    """Return all registered tool names."""
    return tuple(_REGISTRY)


class MockTools:
    """Deterministic, sandboxed tool executor for mock mode."""

    def __init__(self, run_dir: str) -> None:
        self._run_dir = os.path.abspath(run_dir)
        self.posts: list[dict] = []

    def execute(self, name: str, args: dict) -> object:
        """Execute a tool call; raises ToolError on failure."""
        if name == "web.search":
            return self._web_search(args)
        if name == "web.fetch":
            return self._web_fetch(args)
        if name == "fs.read":
            return self._fs_read(args)
        if name == "fs.write":
            return self._fs_write(args)
        if name == "http.post":
            return self._http_post(args)
        raise ToolError(f"unknown tool {name!r}")

    # -- sandbox -----------------------------------------------------------

    def _resolve(self, path: object) -> str:
        """Confine a relative path inside the run directory (fail-closed)."""
        if not isinstance(path, str) or not path:
            raise ToolError("fs tools require a non-empty 'path' string")
        if os.path.isabs(path):
            raise ToolError(f"absolute paths are not allowed: {path!r}")
        full = os.path.normpath(os.path.join(self._run_dir, path))
        if full != self._run_dir and not full.startswith(self._run_dir + os.sep):
            raise ToolError(f"path escapes the run directory: {path!r}")
        return full

    # -- mock web -----------------------------------------------------------

    def _web_search(self, args: dict) -> list[dict]:
        query = str(args.get("query", ""))
        digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:8]
        base = " ".join(query.split()[:5]) or "query"
        return [
            {
                "title": f"{base} — result {i}",
                "url": f"https://example.com/{digest}/{i}",
                "snippet": f"Mock snippet {i} about {base}.",
            }
            for i in (1, 2, 3)
        ]

    def _web_fetch(self, args: dict) -> str:
        url = str(args.get("url", ""))
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
        return (
            f"Mock page for {url}\n\n"
            f"Paragraph one covers the introduction (content hash {digest}).\n"
            "Paragraph two covers the findings. Paragraph three covers "
            "the limitations and cites three mock references."
        )

    # -- sandboxed filesystem -------------------------------------------------

    def _fs_read(self, args: dict) -> str:
        full = self._resolve(args.get("path"))
        if not os.path.isfile(full):
            raise ToolError(f"file not found: {args.get('path')!r}")
        with open(full, "r", encoding="utf-8") as handle:
            return handle.read()

    def _fs_write(self, args: dict) -> dict:
        full = self._resolve(args.get("path"))
        content = str(args.get("content", ""))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(content)
        return {"path": args.get("path", ""), "bytes": len(content.encode("utf-8"))}

    def _http_post(self, args: dict) -> dict:
        record = {"url": str(args.get("url", "")), "payload": args.get("payload")}
        self.posts.append(record)
        return {"status": 200, "mock": True, "url": record["url"]}
