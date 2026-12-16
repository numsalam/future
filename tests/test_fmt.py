"""Formatter tests: canonical rendering, round-trip identity, CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from future import cli as cli_module
from future import fmt, nodes, parser
from test_cli import cli

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((PROJECT_ROOT / "examples").glob("*.future"))

MESSY = (
    'agent   Greeter{model:mock  system: "You say hi."'
    " grants: web.search,fs.read    budget:1000 tokens,0.50 usd}\n"
    "workflow  Hello{input: topic (string) step greet{agent:Greeter\n"
    'prompt: "Say hello to {topic}." yields: greeting (string)}'
    " output: greet.greeting}"
)

CANONICAL = """agent Greeter {
    model: mock
    system: "You say hi."
    grants: web.search, fs.read
    budget: 1000 tokens, 0.5 usd
}

workflow Hello {
    input: topic (string)

    step greet {
        agent: Greeter
        prompt: "Say hello to {topic}."
        yields: greeting (string)
    }

    output: greet.greeting
}
"""

COMMENTED = (
    "# header block\n"
    "# second line\n"
    "agent A {\n"
    "    model: mock # trailing model\n"
    "    # own line inside body\n"
    "    budget: 10 tokens\n"
    "} # done with A\n"
    "# tail note\n"
)


class TestRoundTrip:
    def test_examples_round_trip_and_are_idempotent(self):
        for ex in EXAMPLES:
            src = ex.read_text(encoding="utf-8")
            out = fmt.format_source(src)
            assert fmt.ast_key(parser.parse(src)) == fmt.ast_key(
                parser.parse(out)
            )
            assert fmt.render(out) == out, ex.name

    def test_messy_source_preserves_ast(self):
        out = fmt.format_source(MESSY)
        assert fmt.ast_key(parser.parse(MESSY)) == fmt.ast_key(
            parser.parse(out)
        )

    def test_field_order_is_preserved_not_canonicalized(self):
        src = (
            "workflow W {\n"
            "    step s {\n"
            "        validate: S\n"
            "        prompt: \"p\"\n"
            "        agent: A\n"
            "    }\n"
            "}\n"
            "agent A { model: mock }\n"
            "schema S { x: string }\n"
        )
        out = fmt.format_source(src)
        assert out.index("validate:") < out.index("prompt:")
        assert out.index("prompt:") < out.index("agent:")

    def test_string_with_newline_stays_escaped(self):
        src = 'agent A { model: mock system: "a\nb" }'
        out = fmt.format_source(src)
        assert '"a\\nb"' in out
        assert fmt.ast_key(parser.parse(src)) == fmt.ast_key(
            parser.parse(out)
        )


class TestCanonicalStyle:
    def test_messy_source_renders_canonical(self):
        assert fmt.format_source(MESSY) == CANONICAL

    def test_number_normalization_is_idempotent(self):
        out = fmt.format_source(MESSY)
        assert "0.5 usd" in out
        assert "0.50" not in out

    def test_trailing_comment_gets_single_space(self):
        src = "agent A { model: mock      # hi\n}"
        out = fmt.format_source(src)
        assert "model: mock # hi" in out

    def test_comment_run_binds_to_following_declaration(self):
        src = "agent A { model: mock }\n# about B\nagent B { model: mock }\n"
        out = fmt.format_source(src)
        lines = out.splitlines()
        i = lines.index("# about B")
        assert lines[i - 1] == ""
        assert lines[i + 1] == "agent B {"

    def test_input_list_stays_on_one_line(self):
        src = "workflow W { input: a (string), b (number) }"
        out = fmt.format_source(src)
        assert "    input: a (string), b (number)" in out


class TestComments:
    def test_every_comment_kind_survives(self):
        out = fmt.format_source(COMMENTED)
        for text in (
            "# header block",
            "# second line",
            "# trailing model",
            "# own line inside body",
            "# done with A",
            "# tail note",
        ):
            assert text in out

    def test_comment_only_file(self):
        assert fmt.format_source("# just a note\n") == "# just a note\n"

    def test_empty_source(self):
        assert fmt.format_source("") == ""


class TestAstKey:
    def test_positions_are_ignored(self):
        a = parser.parse("agent A { model: mock }")
        b = parser.parse("agent A {\n\n    model:   mock\n}\n")
        assert fmt.ast_key(a) == fmt.ast_key(b)

    def test_bool_and_int_literals_differ(self):
        assert fmt.ast_key(nodes.Literal(value=True)) != fmt.ast_key(
            nodes.Literal(value=1)
        )

    def test_different_programs_differ(self):
        a = parser.parse("agent A { model: mock }")
        b = parser.parse("agent B { model: mock }")
        assert fmt.ast_key(a) != fmt.ast_key(b)


class TestCli:
    def test_fmt_in_place_is_idempotent(self, tmp_path):
        f = tmp_path / "a.future"
        f.write_text(MESSY, encoding="utf-8")
        proc = cli("fmt", str(f))
        assert proc.returncode == 0, proc.stderr
        assert f.read_text(encoding="utf-8") == CANONICAL
        proc = cli("fmt", str(f))
        assert proc.returncode == 0, proc.stderr
        assert f.read_text(encoding="utf-8") == CANONICAL

    def test_check_reports_unformatted_without_writing(self, tmp_path):
        f = tmp_path / "a.future"
        f.write_text(MESSY, encoding="utf-8")
        proc = cli("fmt", "--check", str(f))
        assert proc.returncode == 1
        assert "not formatted" in proc.stderr
        assert f.read_text(encoding="utf-8") == MESSY

    def test_check_passes_on_formatted_file(self, tmp_path):
        f = tmp_path / "a.future"
        f.write_text(CANONICAL, encoding="utf-8")
        proc = cli("fmt", "--check", str(f))
        assert proc.returncode == 0, proc.stderr

    def test_syntax_error_exits_2_without_writing(self, tmp_path):
        f = tmp_path / "bad.future"
        f.write_text("agent {", encoding="utf-8")
        proc = cli("fmt", str(f))
        assert proc.returncode == 2
        assert "syntax error" in proc.stderr
        assert f.read_text(encoding="utf-8") == "agent {"

    def test_multiple_files(self, tmp_path):
        a = tmp_path / "a.future"
        b = tmp_path / "b.future"
        a.write_text(MESSY, encoding="utf-8")
        b.write_text(CANONICAL, encoding="utf-8")
        proc = cli("fmt", "--check", str(a), str(b))
        assert proc.returncode == 1
        proc = cli("fmt", str(a), str(b))
        assert proc.returncode == 0, proc.stderr
        assert a.read_text(encoding="utf-8") == CANONICAL

    def test_syntax_error_beats_unformatted_exit_code(self, tmp_path):
        a = tmp_path / "a.future"
        b = tmp_path / "bad.future"
        a.write_text(MESSY, encoding="utf-8")
        b.write_text("agent {", encoding="utf-8")
        proc = cli("fmt", "--check", str(a), str(b))
        assert proc.returncode == 2

    def test_round_trip_refusal_leaves_file_unchanged(
        self, tmp_path, monkeypatch, capsys
    ):
        f = tmp_path / "a.future"
        f.write_text("agent A { model: mock }", encoding="utf-8")
        monkeypatch.setattr(
            fmt, "render", lambda src: "agent B { model: mock }\n"
        )
        args = argparse.Namespace(files=[str(f)], check=False)
        code = cli_module._fmt(args)
        assert code == 2
        assert f.read_text(encoding="utf-8") == "agent A { model: mock }"
        assert "round-trip" in capsys.readouterr().err


class TestAcceptance:
    def test_formatted_examples_still_check(self, tmp_path):
        for ex in EXAMPLES:
            f = tmp_path / ex.name
            f.write_text(
                fmt.format_source(ex.read_text(encoding="utf-8")),
                encoding="utf-8",
            )
            proc = cli("check", str(f))
            assert proc.returncode == 0, f"{ex.name}: {proc.stderr}"

    def test_run_is_identical_after_formatting(self, tmp_path):
        src = (PROJECT_ROOT / "examples" / "research.future").read_text(
            encoding="utf-8"
        )
        messy = src.replace("    ", "  ").replace("\n\n", "\n")
        original = tmp_path / "original.future"
        formatted = tmp_path / "formatted.future"
        original.write_text(messy, encoding="utf-8")
        formatted.write_text(fmt.format_source(messy), encoding="utf-8")
        before = tmp_path / "before.jsonl"
        after = tmp_path / "after.jsonl"
        args = (
            "run", "--seed", "42",
            "--input", "query=quantum computing", "--yes",
        )
        p1 = cli(*args, str(original), "--journal", str(before))
        p2 = cli(*args, str(formatted), "--journal", str(after))
        assert p1.returncode == 0, p1.stderr
        assert p2.returncode == 0, p2.stderr
        assert p1.stdout == p2.stdout

        def records(path):
            return [
                {k: v for k, v in json.loads(line).items() if k != "ts"}
                for line in path.read_text(encoding="utf-8").strip().splitlines()
            ]

        assert records(before) == records(after)
