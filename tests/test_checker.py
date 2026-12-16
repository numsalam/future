"""Tests for the static checker (future.checker, SPEC.md §9)."""

from __future__ import annotations

from pathlib import Path

import pytest

from future import nodes
from future.checker import CheckError, check_program, require_clean
from future.parser import parse

AGENT = "agent A { model: mock }"


def diags(source: str) -> list[str]:
    return [d.message for d in check_program(parse(source))]


def messages(source: str) -> list[str]:
    return diags(source)


class TestCleanPrograms:
    def test_example_files_have_no_errors(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        for name in (
            "minimal.future",
            "research.future",
            "code-review.future",
            "data-pipeline.future",
        ):
            source = (examples / name).read_text(encoding="utf-8")
            errors = [
                d for d in check_program(parse(source))
                if d.severity == "error"
            ]
            assert errors == []

    def test_minimal_workflow_clean(self):
        source = AGENT + ' workflow W { input: q (string) step s { agent: A, prompt: "Hi {q}", yields: x (string) } output: s.x }'
        assert diags(source) == []

    def test_forward_requires_clean(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step a { agent: A, requires: z, prompt: "Use {z.val}", yields: val (string) }'
            + ' step z { agent: A, prompt: "zzz", yields: val (string) }'
            + " output: a.val }"
        )
        assert diags(source) == []

    def test_output_forward_reference_clean(self):
        source = (
            AGENT
            + " workflow W {"
            + ' output: later.x'
            + ' step later { agent: A, prompt: "p", yields: x (string) } }'
        )
        assert diags(source) == []

    def test_map_input_field_access_clean(self):
        source = (
            AGENT
            + " workflow W {"
            + " input: q (map)"
            + ' step s { agent: A, prompt: "{q.deep}", yields: x (string) }'
            + " output: s.x }"
        )
        assert diags(source) == []

    def test_gate_reference_to_input_clean(self):
        source = (
            AGENT
            + " workflow W {"
            + ' input: q (string)'
            + ' gate g when q == "urgent" }'
        )
        assert diags(source) == []


class TestAgentChecks:
    def test_unknown_tool_in_grants(self):
        assert "unknown tool 'web.delete' in grants of agent 'A'" in messages(
            "agent A { model: mock grants: web.delete }"
        )

    def test_unknown_model(self):
        found = messages('agent A { model: "gpt-4o" }')
        assert any("unknown model 'gpt-4o'" in m for m in found)
        assert any("known models: mock, openai" in m for m in found)

    def test_openai_model_is_accepted(self):
        assert diags("agent A { model: openai }") == []

    def test_mutate_grant_on_read_tool(self):
        found = messages("agent A { model: mock grants: web.search mutate }")
        assert any("grants 'mutate' on 'web.search', a read-class tool" in m for m in found)

    def test_new_tools_are_grantable(self):
        assert diags(
            "agent A { model: mock grants: fs.list, web.download mutate, http.get }"
        ) == []

    def test_mutate_grant_on_fs_list_rejected(self):
        found = messages("agent A { model: mock grants: fs.list mutate }")
        assert any(
            "grants 'mutate' on 'fs.list', a read-class tool" in m for m in found
        )

    def test_mutate_grant_on_http_get_rejected(self):
        found = messages("agent A { model: mock grants: http.get mutate }")
        assert any(
            "grants 'mutate' on 'http.get', a read-class tool" in m for m in found
        )

    def test_negative_retries_via_ast(self):
        agent = nodes.AgentDecl(
            name="A",
            model=nodes.ModelRef(name="mock", literal_string=False),
            system=None,
            grants=(),
            budgets=(),
            retries=-1,
            line=1,
            col=1,
        )
        program = nodes.Program(declarations=(agent,))
        found = [d.message for d in check_program(program)]
        assert any("negative retries" in m for m in found)


class TestStepChecks:
    def test_unknown_agent_reference(self):
        assert "step 's' references unknown agent 'Ghost'" in messages(
            "workflow W { step s { agent: Ghost } }"
        )

    def test_step_without_agent(self):
        assert "step 's' has no agent" in messages(
            'workflow W { step s { prompt: "p" } }'
        )

    def test_unknown_schema_reference(self):
        source = AGENT + " workflow W { step s { agent: A, validate: Nope } }"
        assert "step 's' references unknown schema 'Nope'" in messages(source)

    def test_validate_requires_map_yield(self):
        source = (
            AGENT
            + " schema S { a: string }"
            + " workflow W { step s { agent: A, validate: S, yields: x (string) } }"
        )
        assert any("does not yields (map)" in m for m in messages(source))

    def test_unknown_requires_reference(self):
        source = AGENT + " workflow W { step s { agent: A, requires: ghost } }"
        assert "step 's' requires unknown step or branch 'ghost'" in messages(source)

    def test_dependency_cycle(self):
        source = (
            AGENT
            + " workflow W {"
            + " step a { agent: A, requires: b }"
            + " step b { agent: A, requires: a } }"
        )
        assert any("dependency cycle" in m for m in messages(source))

    def test_self_requirement_is_a_cycle(self):
        source = AGENT + " workflow W { step s { agent: A, requires: s } }"
        assert any("dependency cycle" in m for m in messages(source))

    def test_negative_retry_count_via_ast(self):
        step = nodes.StepDecl(
            name="s",
            agent="A",
            prompt=None,
            yields=None,
            requires=(),
            retry=nodes.RetrySpec(count=-1, backoff=None),
            timeout=None,
            validate=None,
            line=1,
            col=1,
        )
        wf = nodes.WorkflowDecl(
            name="W", inputs=(), items=(step,), line=1, col=1
        )
        agent = nodes.AgentDecl(
            name="A",
            model=nodes.ModelRef(name="mock", literal_string=False),
            system=None,
            grants=(),
            budgets=(),
            retries=None,
            line=1,
            col=1,
        )
        program = nodes.Program(declarations=(agent, wf))
        found = [d.message for d in check_program(program)]
        assert any("negative retry count" in m for m in found)

    def test_non_positive_timeout_via_ast(self):
        step = nodes.StepDecl(
            name="s",
            agent="A",
            prompt=None,
            yields=None,
            requires=(),
            retry=None,
            timeout=nodes.TimeoutSpec(seconds=0),
            validate=None,
            line=1,
            col=1,
        )
        wf = nodes.WorkflowDecl(
            name="W", inputs=(), items=(step,), line=1, col=1
        )
        agent = nodes.AgentDecl(
            name="A",
            model=nodes.ModelRef(name="mock", literal_string=False),
            system=None,
            grants=(),
            budgets=(),
            retries=None,
            line=1,
            col=1,
        )
        program = nodes.Program(declarations=(agent, wf))
        found = [d.message for d in check_program(program)]
        assert any("non-positive timeout" in m for m in found)


class TestDuplicateNames:
    def test_duplicate_top_level(self):
        assert "duplicate declaration 'A'" in messages(
            "agent A { model: mock } agent A { model: mock }"
        )

    def test_duplicate_step_names(self):
        source = AGENT + " workflow W { step s { agent: A } step s { agent: A } }"
        assert "duplicate name 's'" in messages(source)

    def test_input_and_step_collision(self):
        source = (
            AGENT
            + " workflow W { input: q (string) step q { agent: A } }"
        )
        assert "duplicate name 'q'" in messages(source)

    def test_duplicate_inputs(self):
        source = AGENT + " workflow W { input: q (string), q (number) }"
        assert "duplicate name 'q'" in messages(source)


class TestReferenceChecks:
    def test_unknown_prompt_reference(self):
        source = AGENT + ' workflow W { step s { agent: A, prompt: "{ghost}" } }'
        assert "unknown reference 'ghost' in prompt of step 's'" in messages(source)

    def test_prompt_forward_reference_without_requires(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step a { agent: A, prompt: "Use {z.val}", yields: val (string) }'
            + ' step z { agent: A, prompt: "zzz", yields: val (string) } }'
        )
        found = messages(source)
        assert any(
            "references 'z' which is not available at that point" in m
            and "requires" in m
            for m in found
        )

    def test_wrong_yield_name(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step f { agent: A, prompt: "p", yields: sources (list) }'
            + ' step s { agent: A, prompt: "{f.wrong}" } }'
        )
        found = messages(source)
        assert any("yields 'sources' (list), not 'wrong'" in m for m in found)

    def test_field_access_on_list_yield(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step f { agent: A, prompt: "p", yields: sources (list) }'
            + ' step s { agent: A, prompt: "{f.sources.deep}" } }'
        )
        found = messages(source)
        assert any("yields 'sources' (list), not 'sources.deep'" in m for m in found)

    def test_reference_to_step_without_yields(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step a { agent: A, prompt: "p" }'
            + ' step s { agent: A, prompt: "{a.x}" } }'
        )
        assert any("step 'a' yields nothing" in m for m in messages(source))

    def test_string_input_field_access_rejected(self):
        source = (
            AGENT
            + " workflow W {"
            + " input: q (string)"
            + ' step s { agent: A, prompt: "{q.deep}" } }'
        )
        assert any("field access is invalid" in m for m in messages(source))

    def test_gate_forward_reference_rejected(self):
        source = (
            AGENT
            + " workflow W {"
            + " gate g when later.x == 1"
            + ' step later { agent: A, prompt: "p", yields: x (number) } }'
        )
        found = messages(source)
        assert any("not available at that point" in m for m in found)

    def test_branch_requires_post_fork_step_rejected(self):
        source = (
            AGENT
            + " workflow W {"
            + " fork { branch b { agent: A, requires: post } }"
            + ' step post { agent: A, prompt: "p", yields: x (string) } }'
        )
        found = messages(source)
        assert any("not declared before the fork" in m for m in found)

    def test_branch_prompt_pre_fork_reference_clean(self):
        source = (
            AGENT
            + " workflow W {"
            + ' step pre { agent: A, prompt: "p", yields: x (string) }'
            + ' fork { branch b { agent: A, prompt: "Use {pre.x}" } } }'
        )
        assert diags(source) == []


class TestInterpolationChecks:
    def test_malformed_interpolation(self):
        source = AGENT + ' workflow W { step s { agent: A, prompt: "{a b}" } }'
        assert any("malformed interpolation" in m for m in messages(source))

    def test_unterminated_interpolation(self):
        source = AGENT + ' workflow W { step s { agent: A, prompt: "hello {q" } }'
        assert any("malformed interpolation" in m for m in messages(source))


class TestRequireClean:
    def test_raises_with_all_diagnostics(self):
        with pytest.raises(CheckError) as caught:
            require_clean(
                parse(
                    "agent A { model: mock grants: web.delete } "
                    "agent A { model: mock }"
                )
            )
        assert len(caught.value.diagnostics) == 2

    def test_passes_silently_on_clean_program(self):
        require_clean(parse(AGENT + " workflow W { }"))
