"""Tests for the deterministic mock model backend (future.backend)."""

from __future__ import annotations

from future import nodes
from future.backend import MockBackend, ToolCall, Usage


def _kw(**overrides):
    base = {
        "agent_name": "Researcher",
        "system": None,
        "prompt": "Find sources on quantum computing",
        "yields_type": "list",
        "schema": None,
        "granted": (("web.search", "read"),),
    }
    base.update(overrides)
    return base


def _schema(*fields):
    specs = [
        nodes.SchemaField(name=name, type_name=type_name, line=1, col=1)
        for name, type_name in fields
    ]
    return nodes.SchemaDecl(name="S", fields=tuple(specs), line=1, col=1)


class TestDeterminism:
    def test_same_seed_same_turn(self):
        first = MockBackend(42).respond(**_kw())
        second = MockBackend(42).respond(**_kw())
        assert first == second

    def test_different_seed_different_turn(self):
        first = MockBackend(1).respond(**_kw(yields_type="number"))
        second = MockBackend(2).respond(**_kw(yields_type="number"))
        assert first != second

    def test_different_prompt_different_turn(self):
        backend = MockBackend(42)
        first = backend.respond(**_kw(prompt="Find sources on cats"))
        second = backend.respond(**_kw(prompt="Find sources on dogs"))
        assert first != second

    def test_estimate_matches_respond(self):
        backend = MockBackend(7)
        estimate = backend.estimate_usage(**_kw())
        actual = backend.respond(**_kw()).usage
        assert estimate == actual


class TestResponseGeneration:
    def test_string_yield(self):
        response = MockBackend(42).respond(**_kw(yields_type="string")).response
        assert isinstance(response, str)
        assert response

    def test_number_yield(self):
        response = MockBackend(42).respond(**_kw(yields_type="number")).response
        assert isinstance(response, float)
        assert 0.0 <= response <= 1.0

    def test_bool_yield(self):
        response = MockBackend(42).respond(**_kw(yields_type="bool")).response
        assert isinstance(response, bool)

    def test_list_yield(self):
        response = MockBackend(42).respond(**_kw(yields_type="list")).response
        assert isinstance(response, list)
        assert 2 <= len(response) <= 4

    def test_map_without_schema(self):
        response = MockBackend(42).respond(**_kw(yields_type="map")).response
        assert isinstance(response, dict)
        assert "summary" in response
        assert "confidence" in response

    def test_map_with_schema_conforms(self):
        schema = _schema(("title", "string"), ("confidence", "number"))
        response = MockBackend(
            42
        ).respond(**_kw(yields_type="map", schema=schema)).response
        assert isinstance(response["title"], str)
        assert isinstance(response["confidence"], float)
        assert "note" in response  # extra field: journaled by the runtime

    def test_schema_field_types(self):
        schema = _schema(
            ("flag", "bool"), ("items", "list"), ("nested", "map")
        )
        response = MockBackend(
            42
        ).respond(**_kw(yields_type="map", schema=schema)).response
        assert isinstance(response["flag"], bool)
        assert isinstance(response["items"], list)
        assert isinstance(response["nested"], dict)


class TestUsage:
    def test_usage_fields_sane(self):
        usage = MockBackend(42).respond(**_kw()).usage
        assert usage.prompt_tokens >= 1
        assert usage.response_tokens >= 1
        assert usage.usd > 0
        assert 0.05 <= usage.seconds <= 0.5

    def test_for_unit_tokens(self):
        usage = Usage(prompt_tokens=3, response_tokens=4, usd=0.01, seconds=0.1)
        assert usage.for_unit("tokens") == 7.0
        assert usage.for_unit("usd") == 0.01
        assert usage.for_unit("seconds") == 0.1


class TestToolProposals:
    def test_prompt_trigger_proposes_granted_tool(self):
        turn = MockBackend(42).respond(**_kw())
        assert len(turn.tool_calls) == 1
        call = turn.tool_calls[0]
        assert call.tool == "web.search"
        assert call.args["query"] == "Find sources on quantum computing"

    def test_no_grants_no_calls(self):
        turn = MockBackend(42).respond(**_kw(granted=()))
        assert turn.tool_calls == ()

    def test_no_trigger_no_calls(self):
        turn = MockBackend(42).respond(**_kw(prompt="Just think quietly"))
        assert turn.tool_calls == ()

    def test_only_granted_tools_proposed(self):
        turn = MockBackend(42).respond(
            **_kw(prompt="Write and save the report", granted=(("web.search", "read"),))
        )
        assert turn.tool_calls == ()  # fs.write not granted: never proposed

    def test_fs_list_proposed_on_list_prompt(self):
        turn = MockBackend(42).respond(
            **_kw(prompt="list the files", granted=(("fs.list", "read"),))
        )
        assert len(turn.tool_calls) == 1
        call = turn.tool_calls[0]
        assert call.tool == "fs.list"
        assert call.args == {"path": "."}

    def test_web_download_proposed_with_url_and_path(self):
        turn = MockBackend(42).respond(
            **_kw(
                prompt="download the page",
                granted=(("web.download", "mutate"),),
            )
        )
        assert len(turn.tool_calls) == 1
        call = turn.tool_calls[0]
        assert call.tool == "web.download"
        assert call.args["path"] == "page.html"
        assert call.args["url"].startswith("https://example.com/")

    def test_http_get_proposed_on_retrieve_prompt(self):
        turn = MockBackend(42).respond(
            **_kw(
                prompt="retrieve the data",
                granted=(("http.get", "read"),),
            )
        )
        assert len(turn.tool_calls) == 1
        call = turn.tool_calls[0]
        assert call.tool == "http.get"
        assert call.args["url"].startswith("https://example.com/")
