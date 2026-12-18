"""Tests for the editor grammar and the VS Code extension manifest."""

from __future__ import annotations

import json
import re
from pathlib import Path

from future.lexer import KEYWORDS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VSCODE = PROJECT_ROOT / "editors" / "vscode"
GRAMMAR = VSCODE / "syntaxes" / "future.tmLanguage.json"
MANIFEST = VSCODE / "package.json"
LANGCONF = VSCODE / "language-configuration.json"

CONTEXTUAL = ("mock", "openai", "read", "mutate", "linear", "exponential")
TYPES = ("string", "number", "list", "map", "bool")
UNITS = ("tokens", "usd", "seconds")
OPERATORS = ("==", "!=", "<=", ">=", "<", ">")


def grammar() -> dict:
    return json.loads(GRAMMAR.read_text(encoding="utf-8"))


def match_patterns(doc: dict) -> list[str]:
    """Collect every `match` regex in the grammar, recursively."""
    out: list[str] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            if "match" in node:
                out.append(node["match"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(doc)
    return out


class TestGrammarFile:
    def test_file_exists_and_parses(self):
        assert GRAMMAR.is_file()
        assert isinstance(grammar(), dict)

    def test_name_and_scope(self):
        doc = grammar()
        assert doc["name"] == "FUTURE"
        assert doc["scopeName"] == "source.future"

    def test_patterns_reference_defined_rules(self):
        repo = grammar()["repository"]
        for include in grammar()["patterns"]:
            assert include["include"].startswith("#")
            assert include["include"][1:] in repo

    def test_all_regexes_compile(self):
        # TextMate uses Oniguruma; the grammar deliberately stays inside
        # the syntax Python's `re` also accepts, so this is a real check.
        def walk(node) -> None:
            if isinstance(node, dict):
                for key in ("match", "begin", "end"):
                    if key in node:
                        re.compile(node[key])
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for item in node:
                    walk(item)

        walk(grammar())

    def test_strings_scope_before_properties(self):
        # Colons inside string literals must never be styled as field
        # names, so the string rule has to win over the property rule.
        includes = [p["include"] for p in grammar()["patterns"]]
        assert includes.index("#string") < includes.index("#property")


class TestCoverage:
    def test_reserved_keywords_highlighted(self):
        patterns = match_patterns(grammar())
        for word in KEYWORDS:
            assert any(re.search(p, word) for p in patterns), word

    def test_contextual_constants_highlighted(self):
        patterns = match_patterns(grammar())
        for word in CONTEXTUAL:
            assert any(re.search(p, word) for p in patterns), word

    def test_types_highlighted(self):
        patterns = match_patterns(grammar())
        for word in TYPES:
            assert any(re.search(p, word) for p in patterns), word

    def test_units_highlighted(self):
        patterns = match_patterns(grammar())
        for word in UNITS:
            assert any(re.search(p, word) for p in patterns), word

    def test_operators_highlighted(self):
        patterns = match_patterns(grammar())
        for op in OPERATORS:
            assert any(re.search(p, op) for p in patterns), op

    def test_comment_lines_highlighted(self):
        patterns = match_patterns(grammar())
        assert any(re.search(p, "# deny-by-default: only these") for p in patterns)

    def test_numbers_highlighted(self):
        patterns = match_patterns(grammar())
        for literal in ("50000", "0.7", "10"):
            assert any(re.search(p, literal) for p in patterns), literal

    def test_string_interpolation_highlighted(self):
        patterns = match_patterns(grammar())
        for ref in ("{query}", "{find.sources}"):
            assert any(re.search(p, ref) for p in patterns), ref


class TestDeclaration:
    def test_declaration_captures_the_name(self):
        rule = grammar()["repository"]["declaration"]
        m = re.search(rule["match"], "workflow Research {")
        assert m is not None
        assert m.group(1) == "workflow"
        assert m.group(2) == "Research"
        assert rule["captures"]["1"]["name"] == "storage.type.declaration.future"
        assert rule["captures"]["2"]["name"] == "entity.name.type.future"


class TestVscodeExtension:
    def test_manifest_parses(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        language = manifest["contributes"]["languages"][0]
        assert language["id"] == "future"
        assert ".future" in language["extensions"]

    def test_grammar_path_resolves_and_scopes_match(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        entry = manifest["contributes"]["grammars"][0]
        assert (VSCODE / entry["path"]).is_file()
        assert entry["scopeName"] == grammar()["scopeName"]

    def test_language_configuration(self):
        conf = json.loads(LANGCONF.read_text(encoding="utf-8"))
        assert conf["comments"]["lineComment"] == "#"
        flat = [bracket for pair in conf["brackets"] for bracket in pair]
        for expected in ("{", "}", "(", ")"):
            assert expected in flat

    def test_license_matches_repo(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        assert manifest["license"] == "MIT"
        assert (PROJECT_ROOT / "LICENSE").is_file()

    def test_examples_use_registered_extension(self):
        for example in sorted((PROJECT_ROOT / "examples").glob("*")):
            assert example.suffix == ".future"
