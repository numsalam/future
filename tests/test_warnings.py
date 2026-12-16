"""Tests for the checker's warnings tier (future.checker, SPEC.md §9)."""

from __future__ import annotations

import pytest

from future.checker import CheckError, Diagnostic, check_program, require_clean
from future.parser import parse
from test_cli import PROJECT_ROOT, cli
from test_checker import AGENT

EXAMPLES = PROJECT_ROOT / "examples"


def warnings_of(source: str) -> list[str]:
    return [
        d.message
        for d in check_program(parse(source))
        if d.severity == "warning"
    ]


class TestSeverity:
    def test_diagnostic_defaults_to_error(self):
        assert Diagnostic("m", 1, 2).severity == "error"

    def test_warnings_carry_their_severity(self):
        found = check_program(parse(AGENT + " workflow W { input: q (string) }"))
        assert found
        assert all(d.severity == "warning" for d in found)

    def test_errors_come_before_warnings(self):
        source = (
            AGENT
            + " workflow W {"
            + " input: q (string)"
            + ' step s { agent: Ghost, prompt: "p", yields: x (string) } }'
        )
        severities = [d.severity for d in check_program(parse(source))]
        assert severities == sorted(severities, key=lambda sev: sev != "error")


class TestUnusedYield:
    def test_step_yield_never_referenced_warns(self):
        source = AGENT + ' workflow W { step s { agent: A, prompt: "p", yields: x (string) } }'
        assert warnings_of(source) == [
            "unused yield 'x' of step 's' "
            "(nothing references it in a prompt, gate, or output)"
        ]

    def test_yield_referenced_in_prompt_is_clean(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step a { agent: A, prompt: "p", yields: x (string) }'
            + ' step b { agent: A, prompt: "Use {a.x}" } }'
        )
        assert warnings_of(source) == []

    def test_yield_referenced_in_gate_is_clean(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step a { agent: A, prompt: "p", yields: x (number) }'
            + " gate g when a.x < 1 }"
        )
        assert warnings_of(source) == []

    def test_yield_referenced_in_output_is_clean(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step a { agent: A, prompt: "p", yields: x (string) }'
            + " output: a.x }"
        )
        assert warnings_of(source) == []

    def test_requires_alone_does_not_count_as_a_use(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step a { agent: A, prompt: "p", yields: x (string) }'
            + ' step b { agent: A, requires: a, prompt: "go", yields: y (string) }'
            + " output: b.y }"
        )
        assert warnings_of(source) == [
            "unused yield 'x' of step 'a' "
            "(nothing references it in a prompt, gate, or output)"
        ]

    def test_step_without_yields_never_warns(self):
        source = AGENT + ' workflow W { step s { agent: A, prompt: "p" } }'
        assert warnings_of(source) == []

    def test_map_yield_any_field_reference_counts(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step a { agent: A, prompt: "p", yields: m (map) }'
            + ' step b { agent: A, prompt: "{a.anything}" } }'
        )
        assert warnings_of(source) == []


class TestUnusedInput:
    def test_unreferenced_input_warns(self):
        source = AGENT + " workflow W { input: q (string) }"
        assert warnings_of(source) == [
            "unused input 'q' of workflow 'W' "
            "(nothing references it in a prompt, gate, or output)"
        ]

    def test_input_used_in_prompt_is_clean(self):
        source = (
            AGENT
            + " workflow W { input: q (string)"
            + ' step s { agent: A, prompt: "{q}", yields: x (string) }'
            + " output: s.x }"
        )
        assert warnings_of(source) == []

    def test_input_used_in_gate_is_clean(self):
        source = (
            AGENT
            + " workflow W { input: q (string)"
            + ' gate g when q == "urgent" }'
        )
        assert warnings_of(source) == []

    def test_input_used_in_output_is_clean(self):
        source = AGENT + " workflow W { input: q (string) output: q }"
        assert warnings_of(source) == []

    def test_map_input_field_access_counts(self):
        source = (
            AGENT
            + " workflow W { input: q (map)"
            + ' step s { agent: A, prompt: "{q.deep}", yields: x (string) }'
            + " output: s.x }"
        )
        assert warnings_of(source) == []


class TestDeadBranch:
    def test_isolated_branch_with_yield_is_dead(self):
        source = (
            AGENT
            + " workflow W {"
            + ' fork { branch b { agent: A, prompt: "p", yields: x (string) } } }'
        )
        assert warnings_of(source) == [
            "dead branch 'b' (nothing requires or references its yield 'x')"
        ]

    def test_required_branch_reports_unused_yield_not_dead(self):
        source = (
            AGENT
            + " workflow W {"
            + ' fork { branch b { agent: A, prompt: "p", yields: x (string) } }'
            + ' step s { agent: A, requires: b, prompt: "go", yields: y (string) }'
            + " output: s.y }"
        )
        assert warnings_of(source) == [
            "unused yield 'x' of branch 'b' "
            "(nothing references it in a prompt, gate, or output)"
        ]

    def test_referenced_branch_is_clean(self):
        source = (
            AGENT
            + " workflow W {"
            + ' fork { branch b { agent: A, prompt: "p", yields: x (string) } }'
            + " output: b.x }"
        )
        assert warnings_of(source) == []

    def test_branch_without_yields_is_never_dead(self):
        source = (
            AGENT
            + " workflow W {"
            + ' fork { branch b { agent: A, prompt: "p" } } }'
        )
        assert warnings_of(source) == []

    def test_dead_branch_position_points_at_the_branch(self):
        source = (
            AGENT
            + " workflow W {"
            + ' fork { branch b { agent: A, prompt: "p", yields: x (string) } } }'
        )
        program = parse(source)
        branch = program.declarations[1].items[0].branches[0]
        found = [d for d in check_program(program) if d.severity == "warning"]
        assert len(found) == 1
        assert (found[0].line, found[0].col) == (branch.line, branch.col)


class TestRequireClean:
    def test_warnings_do_not_raise(self):
        require_clean(parse(AGENT + " workflow W { input: q (string) }"))

    def test_errors_still_raise(self):
        with pytest.raises(CheckError) as caught:
            require_clean(parse("workflow W { step s { agent: Ghost } }"))
        assert all(d.severity == "error" for d in caught.value.diagnostics)

    def test_mixed_program_raises_with_errors_only(self):
        source = (
            AGENT
            + " workflow W {"
            + " input: q (string)"
            + ' step s { agent: Ghost, prompt: "p" } }'
        )
        with pytest.raises(CheckError) as caught:
            require_clean(parse(source))
        assert len(caught.value.diagnostics) == 1
        assert "unknown agent" in str(caught.value)


class TestCli:
    def test_check_prints_warnings_and_exits_0(self, tmp_path):
        program = tmp_path / "w.future"
        program.write_text(
            AGENT + " workflow W { input: q (string) }", encoding="utf-8"
        )
        proc = cli("check", str(program))
        assert proc.returncode == 0
        assert proc.stdout.startswith("OK:")
        assert "future: warning:" in proc.stderr
        assert "unused input 'q'" in proc.stderr

    def test_check_strict_promotes_warnings_to_errors(self, tmp_path):
        program = tmp_path / "w.future"
        program.write_text(
            AGENT + " workflow W { input: q (string) }", encoding="utf-8"
        )
        proc = cli("check", str(program), "--strict")
        assert proc.returncode == 2
        assert "future: error: line" in proc.stderr
        assert "unused input 'q'" in proc.stderr
        assert "future: warning:" not in proc.stderr

    def test_run_with_warnings_still_runs(self, tmp_path):
        program = tmp_path / "w.future"
        program.write_text(
            AGENT
            + " workflow W {"
            + ' step s { agent: A, prompt: "hi", yields: x (string) }'
            + ' step t { agent: A, prompt: "extra", yields: y (string) }'
            + " output: s.x }",
            encoding="utf-8",
        )
        journal = tmp_path / "j.jsonl"
        proc = cli("run", str(program), "--journal", str(journal))
        assert proc.returncode == 0, proc.stderr
        assert "future: warning:" in proc.stderr
        assert "unused yield 'y'" in proc.stderr
        assert journal.exists()

    def test_run_strict_refuses_to_start(self, tmp_path):
        program = tmp_path / "w.future"
        program.write_text(
            AGENT + " workflow W {"
            ' step s { agent: A, prompt: "hi", yields: x (string) } }',
            encoding="utf-8",
        )
        journal = tmp_path / "j.jsonl"
        proc = cli("run", str(program), "--strict", "--journal", str(journal))
        assert proc.returncode == 2
        assert "future: error: line" in proc.stderr
        assert "unused yield 'x'" in proc.stderr
        assert "future: warning:" not in proc.stderr
        assert not journal.exists()

    def test_run_strict_on_a_clean_program_runs(self, tmp_path):
        program = tmp_path / "w.future"
        program.write_text(
            AGENT
            + " workflow W {"
            + ' step s { agent: A, prompt: "hi", yields: x (string) }'
            + " output: s.x }",
            encoding="utf-8",
        )
        journal = tmp_path / "j.jsonl"
        proc = cli("run", str(program), "--strict", "--journal", str(journal))
        assert proc.returncode == 0, proc.stderr
        assert journal.exists()

    def test_errors_and_warnings_print_both_and_exit_2(self, tmp_path):
        program = tmp_path / "w.future"
        program.write_text(
            AGENT
            + " workflow W {"
            + " input: q (string)"
            + ' step s { agent: Ghost, prompt: "p" } }',
            encoding="utf-8",
        )
        proc = cli("check", str(program))
        assert proc.returncode == 2
        assert "future: error:" in proc.stderr
        assert "future: warning:" in proc.stderr

    def test_research_example_check_warns_on_factcheck(self):
        proc = cli("check", str(EXAMPLES / "research.future"))
        assert proc.returncode == 0
        assert proc.stdout.startswith("OK:")
        assert "future: warning:" in proc.stderr
        assert "dead branch 'factcheck'" in proc.stderr

    def test_clean_examples_check_without_warnings(self):
        for name in (
            "minimal.future",
            "code-review.future",
            "data-pipeline.future",
        ):
            proc = cli("check", str(EXAMPLES / name))
            assert proc.returncode == 0, (name, proc.stderr)
            assert "warning" not in proc.stderr, (name, proc.stderr)
            assert proc.stdout.startswith("OK:")


class TestExamples:
    def test_clean_examples_have_no_diagnostics(self):
        for name in (
            "minimal.future",
            "code-review.future",
            "data-pipeline.future",
        ):
            source = (EXAMPLES / name).read_text(encoding="utf-8")
            assert check_program(parse(source)) == [], name

    def test_research_has_exactly_one_warning(self):
        source = (EXAMPLES / "research.future").read_text(encoding="utf-8")
        found = check_program(parse(source))
        assert [d for d in found if d.severity == "error"] == []
        warnings = [d for d in found if d.severity == "warning"]
        assert len(warnings) == 1
        assert warnings[0].message == (
            "dead branch 'factcheck' (nothing requires or references "
            "its yield 'verdict')"
        )


class TestDeterminism:
    def test_warnings_are_deterministic(self):
        source = (
            AGENT
            + " workflow W { input: a (string)"
            + ' step s { agent: A, prompt: "p", yields: x (string) } }'
        )
        first = [
            d.message for d in check_program(parse(source))
            if d.severity == "warning"
        ]
        second = [
            d.message for d in check_program(parse(source))
            if d.severity == "warning"
        ]
        assert first == second
        assert len(first) == 2

    def test_multiple_warnings_follow_declaration_order(self):
        source = (
            AGENT
            + " workflow W { input: b (string), a (string)"
            + ' step s { agent: A, prompt: "p", yields: x (string) } }'
        )
        assert warnings_of(source) == [
            "unused input 'b' of workflow 'W' "
            "(nothing references it in a prompt, gate, or output)",
            "unused input 'a' of workflow 'W' "
            "(nothing references it in a prompt, gate, or output)",
            "unused yield 'x' of step 's' "
            "(nothing references it in a prompt, gate, or output)",
        ]
