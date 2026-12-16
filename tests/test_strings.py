"""Tests for interpolation scanning (future.strings)."""

from __future__ import annotations

from future.strings import scan_interpolations


class TestScanInterpolations:
    def test_no_braces(self):
        assert scan_interpolations("plain prompt") == ([], [])

    def test_single_reference(self):
        assert scan_interpolations("Find {query} now") == (["query"], [])

    def test_multipart_references(self):
        refs, bad = scan_interpolations("Use {query} and {find.sources}")
        assert refs == ["query", "find.sources"]
        assert bad == []

    def test_adjacent_references(self):
        refs, bad = scan_interpolations("{a}{b}")
        assert refs == ["a", "b"]
        assert bad == []

    def test_repeated_reference(self):
        refs, bad = scan_interpolations("{a} then {a}")
        assert refs == ["a", "a"]
        assert bad == []

    def test_empty_braces_malformed(self):
        refs, bad = scan_interpolations("hello {} world")
        assert refs == []
        assert bad == [""]

    def test_space_in_braces_malformed(self):
        refs, bad = scan_interpolations("hello {a b} world")
        assert refs == []
        assert bad == ["a b"]

    def test_unterminated_brace(self):
        refs, bad = scan_interpolations("hello {query")
        assert refs == []
        assert bad == ["query"]

    def test_mixed_valid_and_malformed(self):
        refs, bad = scan_interpolations("{ok} and {bad ref}")
        assert refs == ["ok"]
        assert bad == ["bad ref"]
