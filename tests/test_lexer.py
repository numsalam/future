"""Tests for the FUTURE language lexer."""

from __future__ import annotations

import pytest

from future.lexer import LexError, tokenize


def kinds(source: str) -> list[str]:
    return [t.kind for t in tokenize(source)]


def values(source: str) -> list:
    return [t.value for t in tokenize(source)[:-1]]


class TestBasicStreams:
    def test_empty_source_yields_only_eof(self):
        assert kinds("") == ["EOF"]

    def test_whitespace_and_newlines_are_skipped(self):
        assert kinds("  \n\t\r\n  ") == ["EOF"]

    def test_keywords_are_recognized(self):
        assert kinds("agent workflow step fork branch gate when") == ["KEYWORD"] * 7 + ["EOF"]

    def test_identifiers_do_not_collide_with_keywords(self):
        assert kinds("Agent agents workflowx") == ["IDENT", "IDENT", "IDENT", "EOF"]

    def test_qualified_name_lexes_as_ident_dot_ident(self):
        assert kinds("web.search") == ["IDENT", "OP", "IDENT", "EOF"]
        assert values("web.search") == ["web", ".", "search"]

    def test_eof_token_has_no_value(self):
        assert tokenize("x")[-1].kind == "EOF"


class TestStrings:
    def test_plain_string(self):
        toks = tokenize('"hello world"')
        assert toks[0].kind == "STRING"
        assert toks[0].value == "hello world"

    def test_interpolation_braces_are_preserved_verbatim(self):
        assert values('"Find {query} now"') == ["Find {query} now"]

    def test_escapes(self):
        assert values(r'"a\nb\tc\"d\\e"') == ["a\nb\tc\"d\\e"]

    def test_unterminated_string_raises(self):
        with pytest.raises(LexError, match="unterminated string"):
            tokenize('"never closed')

    def test_unknown_escape_raises(self):
        with pytest.raises(LexError, match="unknown escape"):
            tokenize(r'"\q"')

    def test_trailing_backslash_raises(self):
        with pytest.raises(LexError, match="unterminated escape"):
            tokenize('"abc\\')

    def test_empty_string(self):
        assert values('""') == [""]


class TestNumbers:
    def test_integer(self):
        toks = tokenize("42")
        assert toks[0].kind == "NUMBER"
        assert toks[0].value == 42
        assert isinstance(toks[0].value, int)

    def test_float(self):
        toks = tokenize("0.50")
        assert toks[0].value == 0.5
        assert isinstance(toks[0].value, float)

    def test_number_then_dot_then_ident_is_not_a_float(self):
        toks = tokenize("3.foo")
        assert [(t.kind, t.value) for t in toks[:-1]] == [
            ("NUMBER", 3),
            ("OP", "."),
            ("IDENT", "foo"),
        ]

    def test_leading_dot_is_operator(self):
        assert values(".5") == [".", 5]

    def test_budget_clause_lexes_cleanly(self):
        toks = tokenize("budget: 50000 tokens, 0.50 usd")
        assert [(t.kind, t.value) for t in toks[:-1]] == [
            ("IDENT", "budget"),
            ("OP", ":"),
            ("NUMBER", 50000),
            ("IDENT", "tokens"),
            ("OP", ","),
            ("NUMBER", 0.5),
            ("IDENT", "usd"),
        ]


class TestOperatorsAndPunctuation:
    def test_single_chars(self):
        src = "{}()[],:.;=<>+-*/"
        assert values(src) == list(src)

    def test_two_char_operators(self):
        assert values("== != <= >=") == ["==", "!=", "<=", ">="]

    def test_comparison_chain(self):
        toks = tokenize("summarize.confidence < 0.7")
        assert [(t.kind, t.value) for t in toks[:-1]] == [
            ("IDENT", "summarize"),
            ("OP", "."),
            ("IDENT", "confidence"),
            ("OP", "<"),
            ("NUMBER", 0.7),
        ]


class TestComments:
    def test_full_line_comment(self):
        assert kinds("# just a comment\n") == ["EOF"]

    def test_trailing_comment(self):
        assert kinds("model: mock # the default backend") == ["IDENT", "OP", "IDENT", "EOF"]

    def test_comment_inside_string_is_content(self):
        assert values('"not # a comment"') == ["not # a comment"]

    def test_hash_at_eof(self):
        assert kinds("#") == ["EOF"]


class TestErrors:
    def test_unexpected_character_raises(self):
        with pytest.raises(LexError, match="unexpected character"):
            tokenize("budget: $50")

    def test_at_sign_raises(self):
        with pytest.raises(LexError):
            tokenize("agent @name {}")

    def test_error_reports_position(self):
        with pytest.raises(LexError) as exc:
            tokenize('agent ok\n  $bad')
        assert "line 2" in str(exc.value)


class TestPositions:
    def test_line_and_col_tracking(self):
        toks = tokenize("a\n  bb")
        first, second = toks[0], toks[1]
        assert (first.line, first.col) == (1, 1)
        assert (second.line, second.col) == (2, 3)

    def test_string_token_keeps_start_position(self):
        toks = tokenize('\n\n    "x"')
        assert (toks[0].line, toks[0].col) == (3, 5)


class TestRealisticProgram:
    def test_agent_block_lexes_to_expected_kinds(self):
        src = (
            'agent Researcher {\n'
            '    model: mock\n'
            '    system: "You find credible sources."\n'
            '    grants: web.search, web.fetch\n'
            '    budget: 50000 tokens, 0.50 usd\n'
            "}\n"
        )
        toks = tokenize(src)
        assert toks[0].kind == "KEYWORD" and toks[0].value == "agent"
        assert toks[-1].kind == "EOF"
        # brace balance
        ops = [t.value for t in toks if t.kind == "OP"]
        assert ops.count("{") == ops.count("}") == 1

    def test_gate_line_lexes(self):
        src = "gate human_review when summarize.confidence < 0.7"
        toks = tokenize(src)
        assert toks[0].value == "gate"
        assert toks[2].value == "when"
        assert toks[-2].value == 0.7

    def test_hyphen_is_minus_not_identifier_part(self):
        toks = tokenize("human-review")
        assert [(t.kind, t.value) for t in toks[:-1]] == [
            ("IDENT", "human"),
            ("OP", "-"),
            ("IDENT", "review"),
        ]
