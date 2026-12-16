"""Tests for the tool registry and mock tool executions (future.tools)."""

from __future__ import annotations

import pytest

from future import tools


class TestRegistry:
    def test_all_builtin_tools_registered(self):
        assert set(tools.registered_tools()) == {
            "web.search",
            "web.fetch",
            "fs.read",
            "fs.write",
            "http.post",
        }

    def test_tool_classes(self):
        assert tools.spec_for("web.search").tool_class == tools.READ
        assert tools.spec_for("web.fetch").tool_class == tools.READ
        assert tools.spec_for("fs.read").tool_class == tools.READ
        assert tools.spec_for("fs.write").tool_class == tools.MUTATE
        assert tools.spec_for("http.post").tool_class == tools.MUTATE

    def test_unknown_tool_returns_none(self):
        assert tools.spec_for("web.delete") is None


class TestMockWebTools:
    def test_web_search_deterministic(self):
        executor = tools.MockTools(".")
        first = executor.execute("web.search", {"query": "quantum computing"})
        second = executor.execute("web.search", {"query": "quantum computing"})
        assert first == second

    def test_web_search_shape(self):
        results = tools.MockTools(".").execute(
            "web.search", {"query": "quantum computing"}
        )
        assert len(results) == 3
        for i, item in enumerate(results, start=1):
            assert set(item) == {"title", "url", "snippet"}
            assert str(i) in item["title"]

    def test_web_search_differs_by_query(self):
        executor = tools.MockTools(".")
        a = executor.execute("web.search", {"query": "cats"})
        b = executor.execute("web.search", {"query": "dogs"})
        assert a != b

    def test_web_fetch_contains_url(self):
        text = tools.MockTools(".").execute("web.fetch", {"url": "https://x.io"})
        assert "https://x.io" in text


class TestSandboxedFsTools:
    def test_write_then_read_roundtrip(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        executor.execute(
            "fs.write", {"path": "note.txt", "content": "hello future"}
        )
        assert (
            executor.execute("fs.read", {"path": "note.txt"}) == "hello future"
        )

    def test_write_creates_nested_directories(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        executor.execute(
            "fs.write", {"path": "out/report.md", "content": "report"}
        )
        assert (tmp_path / "out" / "report.md").read_text() == "report"

    def test_read_missing_file_rejected(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        with pytest.raises(tools.ToolError, match="file not found"):
            executor.execute("fs.read", {"path": "ghost.txt"})

    def test_absolute_path_rejected(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        with pytest.raises(tools.ToolError, match="absolute paths"):
            executor.execute(
                "fs.write", {"path": "/etc/evil", "content": "no"}
            )

    def test_parent_escape_rejected(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        with pytest.raises(tools.ToolError, match="escapes the run directory"):
            executor.execute(
                "fs.write", {"path": "../evil.txt", "content": "no"}
            )

    def test_indirect_escape_rejected(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        with pytest.raises(tools.ToolError, match="escapes the run directory"):
            executor.execute(
                "fs.write", {"path": "sub/../../evil.txt", "content": "no"}
            )

    def test_empty_path_rejected(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        with pytest.raises(tools.ToolError, match="non-empty"):
            executor.execute("fs.read", {"path": ""})


class TestHttpPost:
    def test_post_records_payload_and_returns_status(self):
        executor = tools.MockTools(".")
        result = executor.execute(
            "http.post", {"url": "https://api", "payload": {"a": 1}}
        )
        assert result["status"] == 200
        assert result["mock"] is True
        assert executor.posts == [
            {"url": "https://api", "payload": {"a": 1}}
        ]

    def test_unknown_tool_rejected(self):
        with pytest.raises(tools.ToolError, match="unknown tool"):
            tools.MockTools(".").execute("time.travel", {})
