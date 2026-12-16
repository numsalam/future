"""Tests for the FUTURE language parser."""

from __future__ import annotations

from pathlib import Path

import pytest

from future import nodes
from future.parser import ParseError, parse


def first(source: str) -> nodes.Declaration:
    prog = parse(source)
    assert len(prog.declarations) == 1
    return prog.declarations[0]


class TestProgram:
    def test_empty_source_is_empty_program(self):
        prog = parse("")
        assert prog.declarations == ()

    def test_comments_only_is_empty_program(self):
        prog = parse("# nothing here\n")
        assert prog.declarations == ()

    def test_top_level_unexpected_token_rejected(self):
        with pytest.raises(ParseError, match="expected 'agent', 'workflow', or 'schema'"):
            parse("just_a_name")

    def test_multiple_declarations(self):
        prog = parse("agent A { model: mock } workflow W { } schema S { a: string }")
        assert len(prog.declarations) == 3
        assert isinstance(prog.declarations[0], nodes.AgentDecl)
        assert isinstance(prog.declarations[1], nodes.WorkflowDecl)
        assert isinstance(prog.declarations[2], nodes.SchemaDecl)


class TestAgentDecl:
    def test_full_agent(self):
        agent = first(
            "agent Researcher {\n"
            "    model: mock\n"
            '    system: "You find credible sources."\n'
            "    grants: web.search, web.fetch mutate\n"
            "    budget: 50000 tokens, 0.50 usd\n"
            "    retries: 2\n"
            "}"
        )
        assert isinstance(agent, nodes.AgentDecl)
        assert agent.name == "Researcher"
        assert agent.model == nodes.ModelRef(name="mock", literal_string=False)
        assert agent.system == "You find credible sources."
        assert [g.tool for g in agent.grants] == ["web.search", "web.fetch"]
        assert [g.scope for g in agent.grants] == ["read", "mutate"]
        assert [(b.amount, b.unit) for b in agent.budgets] == [
            (50000, "tokens"),
            (0.5, "usd"),
        ]
        assert agent.retries == 2

    def test_model_as_string_literal(self):
        agent = first('agent A { model: "gpt-4o" }')
        assert isinstance(agent, nodes.AgentDecl)
        assert agent.model == nodes.ModelRef(name="gpt-4o", literal_string=True)

    def test_agent_without_grants_is_allowed(self):
        agent = first("agent A { model: mock }")
        assert isinstance(agent, nodes.AgentDecl)
        assert agent.grants == ()
        assert agent.budgets == ()

    def test_grants_list_terminated_by_next_field(self):
        agent = first("agent A { model: mock grants: web.search, budget: 5 tokens }")
        assert isinstance(agent, nodes.AgentDecl)
        assert [g.tool for g in agent.grants] == ["web.search"]
        assert [(b.amount, b.unit) for b in agent.budgets] == [(5, "tokens")]

    def test_missing_model_rejected(self):
        with pytest.raises(ParseError, match="missing required field 'model'"):
            parse("agent A { system: \"no model\" }")

    def test_unknown_agent_field_rejected(self):
        with pytest.raises(ParseError, match="unknown agent field 'tools'"):
            parse("agent A { model: mock tools: web.search }")

    def test_duplicate_agent_field_rejected(self):
        with pytest.raises(ParseError, match="duplicate agent field 'model'"):
            parse("agent A { model: mock model: mock }")

    def test_bad_budget_unit_rejected(self):
        with pytest.raises(ParseError, match="budget unit"):
            parse("agent A { model: mock budget: 5 dollars }")

    def test_budget_missing_amount_rejected(self):
        with pytest.raises(ParseError, match="expected budget amount"):
            parse("agent A { model: mock budget: tokens }")

    def test_negative_budget_rejected(self):
        with pytest.raises(ParseError, match="expected budget amount"):
            parse("agent A { model: mock budget: -5 tokens }")

    def test_non_integer_retries_rejected(self):
        with pytest.raises(ParseError, match="expected retries as an integer"):
            parse("agent A { model: mock retries: 2.5 }")

    def test_unclosed_agent_brace_rejected(self):
        with pytest.raises(ParseError):
            parse("agent A { model: mock")


class TestWorkflowDecl:
    def test_empty_workflow_allowed(self):
        wf = first("workflow W { }")
        assert isinstance(wf, nodes.WorkflowDecl)
        assert wf.inputs == ()
        assert wf.items == ()

    def test_inputs(self):
        wf = first("workflow W { input: query (string), limit (number) }")
        assert isinstance(wf, nodes.WorkflowDecl)
        assert [(i.name, i.type_name) for i in wf.inputs] == [
            ("query", "string"),
            ("limit", "number"),
        ]

    def test_unknown_input_type_rejected(self):
        with pytest.raises(ParseError, match="unknown type 'text'"):
            parse("workflow W { input: q (text) }")

    def test_unknown_workflow_item_rejected(self):
        with pytest.raises(ParseError, match="expected workflow item"):
            parse("workflow W { model: mock }")

    def test_output_reference(self):
        wf = first("workflow W { output: find.sources }")
        assert isinstance(wf, nodes.WorkflowDecl)
        out = wf.items[0]
        assert isinstance(out, nodes.OutputDecl)
        assert out.expr == nodes.Reference(parts=("find", "sources"))


class TestStepDecl:
    def test_full_step(self):
        wf = first(
            "workflow W {\n"
            "    step find {\n"
            "        agent: Researcher\n"
            '        prompt: "Find sources on {query}"\n'
            "        yields: sources (list)\n"
            "        requires: setup, prep\n"
            "        retry: 3 backoff exponential\n"
            "        timeout: 30 seconds\n"
            "        validate: SourceSchema\n"
            "    }\n"
            "}"
        )
        assert isinstance(wf, nodes.WorkflowDecl)
        step = wf.items[0]
        assert isinstance(step, nodes.StepDecl)
        assert step.name == "find"
        assert step.agent == "Researcher"
        assert step.prompt == "Find sources on {query}"
        assert step.yields == nodes.YieldSpec(name="sources", type_name="list")
        assert step.requires == ("setup", "prep")
        assert step.retry == nodes.RetrySpec(count=3, backoff="exponential")
        assert step.timeout == nodes.TimeoutSpec(seconds=30)
        assert step.validate == "SourceSchema"

    def test_retry_without_backoff(self):
        wf = first("workflow W { step s { agent: A retry: 2 } }")
        assert isinstance(wf, nodes.WorkflowDecl)
        step = wf.items[0]
        assert isinstance(step, nodes.StepDecl)
        assert step.retry == nodes.RetrySpec(count=2, backoff=None)

    def test_unknown_step_field_rejected(self):
        with pytest.raises(ParseError, match="unknown step field 'model'"):
            parse("workflow W { step s { model: mock } }")

    def test_duplicate_step_field_rejected(self):
        with pytest.raises(ParseError, match="duplicate step field 'agent'"):
            parse("workflow W { step s { agent: A agent: B } }")

    def test_bad_backoff_mode_rejected(self):
        with pytest.raises(ParseError, match="backoff mode"):
            parse("workflow W { step s { retry: 2 backoff fast } }")

    def test_timeout_missing_seconds_rejected(self):
        with pytest.raises(ParseError, match="expected 'seconds' after timeout"):
            parse("workflow W { step s { timeout: 30 minutes } }")

    def test_yields_missing_parens_rejected(self):
        with pytest.raises(ParseError, match="expected '\\('"):
            parse("workflow W { step s { yields: sources list } }")


class TestForkDecl:
    def test_fork_with_inline_comma_fields(self):
        wf = first(
            "workflow W {\n"
            "    fork {\n"
            '        branch summarize { agent: Summarizer, prompt: "Summarize" }\n'
            "    }\n"
            "}"
        )
        assert isinstance(wf, nodes.WorkflowDecl)
        fork = wf.items[0]
        assert isinstance(fork, nodes.ForkDecl)
        assert len(fork.branches) == 1
        branch = fork.branches[0]
        assert branch.name == "summarize"
        assert branch.step.agent == "Summarizer"
        assert branch.step.prompt == "Summarize"

    def test_empty_fork_rejected(self):
        with pytest.raises(ParseError, match="at least one branch"):
            parse("workflow W { fork { } }")

    def test_gate_inside_fork_rejected(self):
        with pytest.raises(ParseError, match="at least one branch"):
            parse("workflow W { fork { gate g } }")


class TestGateDecl:
    def test_unconditional_gate(self):
        wf = first("workflow W { gate final_approval }")
        assert isinstance(wf, nodes.WorkflowDecl)
        gate = wf.items[0]
        assert isinstance(gate, nodes.GateDecl)
        assert gate.name == "final_approval"
        assert gate.condition is None

    def test_conditional_gate(self):
        wf = first("workflow W { gate human_review when summarize.confidence < 0.7 }")
        assert isinstance(wf, nodes.WorkflowDecl)
        gate = wf.items[0]
        assert isinstance(gate, nodes.GateDecl)
        cond = gate.condition
        assert cond == nodes.Comparison(
            left=nodes.Reference(parts=("summarize", "confidence")),
            op="<",
            right=nodes.Literal(value=0.7),
        )


class TestSchemaDecl:
    def test_schema_fields(self):
        schema = first("schema Summary { title: string, confidence: number }")
        assert isinstance(schema, nodes.SchemaDecl)
        assert [(f.name, f.type_name) for f in schema.fields] == [
            ("title", "string"),
            ("confidence", "number"),
        ]

    def test_empty_schema_rejected(self):
        with pytest.raises(ParseError, match="at least one field"):
            parse("schema S { }")

    def test_duplicate_schema_field_rejected(self):
        with pytest.raises(ParseError, match="duplicate schema field 'title'"):
            parse("schema S { title: string, title: number }")

    def test_unknown_schema_type_rejected(self):
        with pytest.raises(ParseError, match="unknown type 'text'"):
            parse("schema S { title: text }")


class TestExpressions:
    def test_all_comparison_operators(self):
        for op in ("==", "!=", "<", ">", "<=", ">="):
            wf = first(f"workflow W {{ output: a.value {op} 1 }}")
            assert isinstance(wf, nodes.WorkflowDecl)
            out = wf.items[0]
            assert isinstance(out, nodes.OutputDecl)
            assert isinstance(out.expr, nodes.Comparison)
            assert out.expr.op == op

    def test_boolean_literals(self):
        wf = first("workflow W { output: true }")
        assert isinstance(wf, nodes.WorkflowDecl)
        out = wf.items[0]
        assert isinstance(out, nodes.OutputDecl)
        assert out.expr == nodes.Literal(value=True)

    def test_string_literal_expression(self):
        wf = first('workflow W { output: "done" }')
        assert isinstance(wf, nodes.WorkflowDecl)
        out = wf.items[0]
        assert isinstance(out, nodes.OutputDecl)
        assert out.expr == nodes.Literal(value="done")

    def test_multipart_reference(self):
        wf = first("workflow W { output: a.b.c }")
        assert isinstance(wf, nodes.WorkflowDecl)
        out = wf.items[0]
        assert isinstance(out, nodes.OutputDecl)
        assert out.expr == nodes.Reference(parts=("a", "b", "c"))

    def test_dangling_comparison_rejected(self):
        with pytest.raises(ParseError, match="expected expression"):
            parse("workflow W { output: a.value < }")

    def test_operator_start_rejected(self):
        with pytest.raises(ParseError, match="expected expression"):
            parse("workflow W { output: == 1 }")


class TestErrorReporting:
    def test_error_includes_line_and_col(self):
        with pytest.raises(ParseError) as exc:
            parse("agent A {\n    model: mock\n    oops\n}")
        assert "line 3" in str(exc.value)

    def test_parse_error_exposes_line_col_attributes(self):
        with pytest.raises(ParseError) as exc:
            parse("agent A { model 5 }")
        assert exc.value.line == 1


class TestFullProgram:
    def test_readme_sample_program_parses(self):
        example = (
            Path(__file__).resolve().parents[1] / "examples" / "research.future"
        )
        prog = parse(example.read_text(encoding="utf-8"))
        assert len(prog.declarations) == 5
        agents = [d for d in prog.declarations if isinstance(d, nodes.AgentDecl)]
        schemas = [d for d in prog.declarations if isinstance(d, nodes.SchemaDecl)]
        workflows = [
            d for d in prog.declarations if isinstance(d, nodes.WorkflowDecl)
        ]
        assert [a.name for a in agents] == ["Researcher", "Summarizer", "Auditor"]
        assert [s.name for s in schemas] == ["Summary"]
        wf = workflows[0]
        assert wf.name == "Research"
        assert [type(i).__name__ for i in wf.items] == [
            "StepDecl",
            "ForkDecl",
            "GateDecl",
            "OutputDecl",
        ]
        fork = wf.items[1]
        assert isinstance(fork, nodes.ForkDecl)
        assert [b.name for b in fork.branches] == ["summarize", "factcheck"]
        gate = wf.items[2]
        assert isinstance(gate, nodes.GateDecl)
        assert gate.name == "human_review"
