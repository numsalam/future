"""Tests for the tool registry and mock tool executions (future.tools)."""

from __future__ import annotations

import pytest

from future import tools


class TestRegistry:
    def test_all_builtin_tools_registered(self):
        assert set(tools.registered_tools()) == {
            "web.search",
            "web.fetch",
            "web.download",
            "fs.read",
            "fs.write",
            "fs.list",
            "http.post",
            "http.get",
        }

    def test_tool_classes(self):
        assert tools.spec_for("web.search").tool_class == tools.READ
        assert tools.spec_for("web.fetch").tool_class == tools.READ
        assert tools.spec_for("web.download").tool_class == tools.MUTATE
        assert tools.spec_for("fs.read").tool_class == tools.READ
        assert tools.spec_for("fs.write").tool_class == tools.MUTATE
        assert tools.spec_for("fs.list").tool_class == tools.READ
        assert tools.spec_for("http.post").tool_class == tools.MUTATE
        assert tools.spec_for("http.get").tool_class == tools.READ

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

    def test_list_returns_sorted_entries(self, tmp_path):
        (tmp_path / "b.txt").write_text("b")
        (tmp_path / "a.txt").write_text("a")
        (tmp_path / "nested").mkdir()
        executor = tools.MockTools(str(tmp_path))
        assert executor.execute("fs.list", {"path": "."}) == [
            "a.txt",
            "b.txt",
            "nested",
        ]

    def test_list_subdirectory(self, tmp_path):
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "report.md").write_text("r")
        executor = tools.MockTools(str(tmp_path))
        assert executor.execute("fs.list", {"path": "out"}) == ["report.md"]

    def test_list_empty_directory(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        assert executor.execute("fs.list", {"path": "."}) == []

    def test_list_missing_directory_rejected(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        with pytest.raises(tools.ToolError, match="not a directory"):
            executor.execute("fs.list", {"path": "ghost"})

    def test_list_escape_rejected(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        with pytest.raises(tools.ToolError, match="escapes the run directory"):
            executor.execute("fs.list", {"path": ".."})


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


class TestWebDownload:
    def test_download_writes_deterministic_page(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        result = executor.execute(
            "web.download", {"url": "https://x.io", "path": "page.html"}
        )
        assert result["path"] == "page.html"
        saved = (tmp_path / "page.html").read_text()
        assert "Mock page for https://x.io" in saved
        assert result["bytes"] == len(saved.encode("utf-8"))

    def test_download_is_deterministic(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        executor.execute(
            "web.download", {"url": "https://x.io", "path": "a.html"}
        )
        executor.execute(
            "web.download", {"url": "https://x.io", "path": "b.html"}
        )
        assert (tmp_path / "a.html").read_text() == (tmp_path / "b.html").read_text()

    def test_download_creates_nested_directories(self, tmp_path):
        tools.MockTools(str(tmp_path)).execute(
            "web.download", {"url": "https://x.io", "path": "dl/page.html"}
        )
        assert (tmp_path / "dl" / "page.html").exists()

    def test_download_escape_rejected(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        with pytest.raises(tools.ToolError, match="escapes the run directory"):
            executor.execute(
                "web.download", {"url": "https://x.io", "path": "../evil.html"}
            )

    def test_download_requires_path(self, tmp_path):
        executor = tools.MockTools(str(tmp_path))
        with pytest.raises(tools.ToolError, match="non-empty"):
            executor.execute("web.download", {"url": "https://x.io"})


class TestHttpGet:
    def test_get_returns_mock_response(self):
        result = tools.MockTools(".").execute("http.get", {"url": "https://api"})
        assert result["status"] == 200
        assert result["mock"] is True
        assert result["url"] == "https://api"
        assert "Mock page for https://api" in result["body"]

    def test_get_is_deterministic(self):
        executor = tools.MockTools(".")
        first = executor.execute("http.get", {"url": "https://api"})
        second = executor.execute("http.get", {"url": "https://api"})
        assert first == second

    def test_get_differs_by_url(self):
        executor = tools.MockTools(".")
        first = executor.execute("http.get", {"url": "https://a"})
        second = executor.execute("http.get", {"url": "https://b"})
        assert first != second

    def test_get_records_urls(self):
        executor = tools.MockTools(".")
        executor.execute("http.get", {"url": "https://api"})
        assert executor.gets == ["https://api"]
