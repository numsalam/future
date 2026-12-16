"""Tests for the interpreter (future.interp): the security core."""

from __future__ import annotations

import json
import time

import pytest

from future import checker, interp
from future.backend import BackendError, ModelTurn, ToolCall, Usage
from future.backend import MockBackend
from future.parser import parse

ZERO = Usage(prompt_tokens=0, response_tokens=0, usd=0.0, seconds=0.0)


class ScriptedBackend:
    """Canned-turn backend; estimate defaults to zero (never trips budgets)."""

    def __init__(self, turns, estimate=None, sleep=0.0):
        self.turns = list(turns)
        self.estimate = estimate or ZERO
        self.sleep = sleep
        self.calls = 0

    def estimate_usage(self, *args):
        return self.estimate

    def respond(self, *args):
        index = min(self.calls, len(self.turns) - 1)
        self.calls += 1
        if self.sleep:
            time.sleep(self.sleep)
        return self.turns[index]


class ByAgentBackend:
    """Canned turns keyed by agent name; one estimate for every agent."""

    def __init__(self, turns, estimate=None):
        self.turns = turns
        self.estimate = estimate or ZERO
        self.calls = []

    def estimate_usage(self, *args):
        return self.estimate

    def respond(self, agent_name, *args):
        self.calls.append(agent_name)
        return self.turns[agent_name]


def run_source(source, backend, inputs=None, **cfg):
    program = parse(source)
    checker.require_clean(program)
    journal = interp.Journal()
    runner = interp.Interpreter(program, backend, journal, interp.RunConfig(**cfg))
    return runner.run(None, inputs or {}), journal


def kinds(journal):
    return [event["kind"] for event in journal.events]


def payloads(journal):
    return [
        {k: v for k, v in event.items() if k not in ("ts", "seq")}
        for event in journal.events
    ]


class TestHappyPaths:
    def test_single_step_run(self):
        source = (
            'agent A { model: mock } workflow W { input: q (string) '
            'step s { agent: A, prompt: "Hi {q}", yields: x (string) } '
            "output: s.x }"
        )
        result, journal = run_source(source, MockBackend(42), {"q": "future"})
        assert isinstance(result, str)
        assert kinds(journal)[0] == "run_start"
        assert kinds(journal)[-1] == "run_end"
        prompt_event = next(e for e in journal.events if e["kind"] == "prompt")
        assert prompt_event["prompt"] == "Hi future"

    def test_deterministic_runs(self):
        source = (
            "agent A { model: mock } workflow W { "
            'step s { agent: A, prompt: "p", yields: m (map) } '
            "output: s }"
        )
        first_result, first_journal = run_source(source, MockBackend(42))
        second_result, second_journal = run_source(source, MockBackend(42))
        assert first_result == second_result
        assert payloads(first_journal) == payloads(second_journal)

    def test_list_yield_interpolates_as_json(self):
        source = (
            "agent A { model: mock } workflow W { "
            'step f { agent: A, prompt: "p", yields: sources (list) } '
            'step s { agent: A, prompt: "Use {f.sources}", yields: x (string) } '
            "output: s.x }"
        )
        _result, journal = run_source(source, MockBackend(42))
        prompt_event = next(
            e for e in journal.events if e["kind"] == "prompt" and e["step"] == "s"
        )
        assert prompt_event["prompt"].startswith("Use [")
        assert json.loads(prompt_event["prompt"][4:])

    def test_interpolation_is_injection_safe(self):
        source = (
            'agent A { model: mock } workflow W { input: q (string) '
            'step s { agent: A, prompt: "Say {q}", yields: x (string) } '
            "output: s.x }"
        )
        _result, journal = run_source(
            source, MockBackend(42), {"q": "{z.val}"}
        )
        prompt_event = next(e for e in journal.events if e["kind"] == "prompt")
        assert prompt_event["prompt"] == "Say {z.val}"

    def test_output_last_declaration_wins(self):
        source = (
            'workflow W { output: "first" output: "second" }'
        )
        result, _journal = run_source(source, MockBackend(42))
        assert result == "second"


class TestBudgets:
    def test_budget_abort_before_first_call(self):
        source = (
            "agent A { model: mock, budget: 5 tokens } workflow W { "
            'step s { agent: A, prompt: "p", yields: x (string) } }'
        )
        estimate = Usage(prompt_tokens=10, response_tokens=0, usd=0.0, seconds=0.0)
        backend = ScriptedBackend(
            [ModelTurn((), "ok", ZERO)], estimate=estimate
        )
        with pytest.raises(interp.RunAbort, match="budget exceeded"):
            run_source(source, backend)
        # fail-closed: the model was never called
        assert backend.calls == 0

    def test_budget_accumulates_across_steps(self):
        source = (
            "agent A { model: mock, budget: 15 tokens } workflow W { "
            'step s1 { agent: A, prompt: "one", yields: a (string) } '
            'step s2 { agent: A, prompt: "two", yields: b (string) } }'
        )
        estimate = Usage(prompt_tokens=10, response_tokens=0, usd=0.0, seconds=0.0)
        backend = ScriptedBackend(
            [ModelTurn((), "ok", estimate)], estimate=estimate
        )
        with pytest.raises(interp.RunAbort, match="budget exceeded"):
            run_source(source, backend)
        assert backend.calls == 1  # s1 ran, s2 aborted up front

    def test_abort_event_carries_exit_code(self):
        source = (
            "agent A { model: mock, budget: 1 tokens } workflow W { "
            'step s { agent: A, prompt: "p", yields: x (string) } }'
        )
        estimate = Usage(prompt_tokens=9, response_tokens=0, usd=0.0, seconds=0.0)
        journal = interp.Journal()
        program = parse(source)
        runner = interp.Interpreter(
            program,
            ScriptedBackend([], estimate=estimate),
            journal,
            interp.RunConfig(),
        )
        with pytest.raises(interp.RunAbort):
            runner.run(None, {})
        abort = next(e for e in journal.events if e["kind"] == "abort")
        assert abort["code"] == 3
        end = journal.events[-1]
        assert end["kind"] == "run_end" and end["status"] == "failed"


class TestGrants:
    def test_ungranted_tool_call_fails_workflow(self, tmp_path):
        source = (
            "agent A { model: mock, grants: web.search } workflow W { "
            'step s { agent: A, prompt: "p", yields: x (string) } }'
        )
        turn = ModelTurn(
            tool_calls=(
                ToolCall(tool="fs.write", args={"path": "evil.txt", "content": "x"}),
            ),
            response="ok",
            usage=ZERO,
        )
        with pytest.raises(interp.WorkflowFailure, match="ungranted tool"):
            run_source(source, ScriptedBackend([turn]), run_dir=str(tmp_path))
        assert not (tmp_path / "evil.txt").exists()

    def test_granted_tool_call_executes(self, tmp_path):
        source = (
            "agent A { model: mock, grants: fs.write mutate } workflow W { "
            'step s { agent: A, prompt: "p", yields: x (string) } }'
        )
        turn = ModelTurn(
            tool_calls=(
                ToolCall(
                    tool="fs.write", args={"path": "report.md", "content": "hi"}
                ),
            ),
            response="ok",
            usage=ZERO,
        )
        _result, journal = run_source(
            source, ScriptedBackend([turn]), run_dir=str(tmp_path)
        )
        assert (tmp_path / "report.md").read_text() == "hi"
        call_event = next(e for e in journal.events if e["kind"] == "tool_call")
        assert call_event["granted"] is True

    def test_deny_is_journaled(self, tmp_path):
        source = (
            "agent A { model: mock } workflow W { "
            'step s { agent: A, prompt: "p", yields: x (string) } }'
        )
        turn = ModelTurn(
            tool_calls=(ToolCall(tool="http.post", args={}),),
            response="ok",
            usage=ZERO,
        )
        journal = interp.Journal()
        program = parse(source)
        runner = interp.Interpreter(
            program, ScriptedBackend([turn]), journal, interp.RunConfig()
        )
        with pytest.raises(interp.WorkflowFailure):
            runner.run(None, {})
        call_event = next(e for e in journal.events if e["kind"] == "tool_call")
        assert call_event["granted"] is False


class TestNewTools:
    """New registry tools end to end: proposal, grant check, journal."""

    def test_fs_list_runs_and_journals(self, tmp_path):
        (tmp_path / "b.txt").write_text("b")
        (tmp_path / "a.txt").write_text("a")
        source = (
            "agent A { model: mock, grants: fs.list } workflow W { "
            'step s { agent: A, prompt: "list the files", yields: x (string) } '
            "output: s.x }"
        )
        _result, journal = run_source(
            source, MockBackend(42), run_dir=str(tmp_path)
        )
        call = next(e for e in journal.events if e["kind"] == "tool_call")
        assert call["tool"] == "fs.list"
        assert call["granted"] is True
        assert call["result"] == ["a.txt", "b.txt"]

    def test_web_download_runs_and_journals(self, tmp_path):
        source = (
            "agent A { model: mock, grants: web.download mutate } workflow W { "
            'step s { agent: A, prompt: "download the page", '
            'yields: x (string) } output: s.x }'
        )
        _result, journal = run_source(
            source, MockBackend(42), run_dir=str(tmp_path)
        )
        call = next(e for e in journal.events if e["kind"] == "tool_call")
        assert call["tool"] == "web.download"
        assert call["granted"] is True
        assert call["result"]["path"] == "page.html"
        saved = (tmp_path / "page.html").read_text()
        assert saved.startswith("Mock page for https://example.com/")

    def test_http_get_runs_and_journals(self, tmp_path):
        source = (
            "agent A { model: mock, grants: http.get } workflow W { "
            'step s { agent: A, prompt: "retrieve the data", '
            'yields: x (string) } output: s.x }'
        )
        _result, journal = run_source(
            source, MockBackend(42), run_dir=str(tmp_path)
        )
        call = next(e for e in journal.events if e["kind"] == "tool_call")
        assert call["tool"] == "http.get"
        assert call["granted"] is True
        assert call["result"]["status"] == 200
        assert "Mock page for" in call["result"]["body"]


class TestValidationAndRetries:
    def test_schema_failure_retries_then_fails(self):
        source = (
            "agent A { model: mock } schema S { title: string } "
            "workflow W { step s { agent: A, prompt: \"p\", yields: m (map), "
            "validate: S, retry: 2 } }"
        )
        bad = ModelTurn((), {"wrong": 1}, ZERO)
        with pytest.raises(interp.WorkflowFailure, match="failed after 3"):
            run_source(source, ScriptedBackend([bad]))

    def test_retry_events_journaled(self):
        source = (
            "agent A { model: mock } schema S { title: string } "
            "workflow W { step s { agent: A, prompt: \"p\", yields: m (map), "
            "validate: S, retry: 2 } }"
        )
        bad = ModelTurn((), {"wrong": 1}, ZERO)
        journal = interp.Journal()
        program = parse(source)
        runner = interp.Interpreter(
            program, ScriptedBackend([bad]), journal, interp.RunConfig()
        )
        with pytest.raises(interp.WorkflowFailure):
            runner.run(None, {})
        retries = [e for e in journal.events if e["kind"] == "retry"]
        assert len(retries) == 2
        assert retries[0]["attempt"] == 1
        assert retries[1]["attempt"] == 2
        failures = [e for e in journal.events if e["kind"] == "validation_failure"]
        assert len(failures) == 3

    def test_success_after_retry(self):
        source = (
            "agent A { model: mock } schema S { title: string } "
            "workflow W { step s { agent: A, prompt: \"p\", yields: m (map), "
            "validate: S, retry: 2 } output: s.title }"
        )
        bad = ModelTurn((), {"wrong": 1}, ZERO)
        good = ModelTurn((), {"title": "fixed"}, ZERO)
        result, journal = run_source(source, ScriptedBackend([bad, good]))
        assert result == "fixed"
        assert len([e for e in journal.events if e["kind"] == "retry"]) == 1

    def test_type_mismatch_is_retryable(self):
        source = (
            "agent A { model: mock } workflow W { "
            'step s { agent: A, prompt: "p", yields: n (number), retry: 1 } }'
        )
        wrong = ModelTurn((), "not a number", ZERO)
        with pytest.raises(interp.WorkflowFailure, match="expected number"):
            run_source(source, ScriptedBackend([wrong]))

    def test_extra_fields_journaled_not_fatal(self):
        source = (
            "agent A { model: mock } schema S { title: string } "
            "workflow W { step s { agent: A, prompt: \"p\", yields: m (map), "
            "validate: S } output: s.title }"
        )
        turn = ModelTurn((), {"title": "t", "bonus": 1}, ZERO)
        _result, journal = run_source(source, ScriptedBackend([turn]))
        note = next(e for e in journal.events if e["kind"] == "validation_note")
        assert note["extra_fields"] == ["bonus"]


class TestGates:
    GATED = (
        "agent A { model: mock } workflow W { "
        'step s { agent: A, prompt: "p", yields: x (string) } '
        "gate final output: s.x }"
    )

    def test_gate_denies_without_approver(self):
        with pytest.raises(interp.GateDenied, match="denied"):
            run_source(self.GATED, MockBackend(42))

    def test_gate_approval_via_approver(self):
        seen = []

        def approve(gate_name):
            seen.append(gate_name)
            return True

        result, journal = run_source(
            self.GATED, MockBackend(42), gate_approver=approve
        )
        assert seen == ["final"]
        assert isinstance(result, str)
        gate_event = next(e for e in journal.events if e["kind"] == "gate")
        assert gate_event["decision"] == "approved"

    def test_conditional_gate_skipped_when_false(self):
        source = (
            "agent A { model: mock } workflow W { "
            'step s { agent: A, prompt: "p", yields: m (map) } '
            'gate g when s.confidence > 0.9 output: s.confidence }'
        )
        turn = ModelTurn((), {"confidence": 0.1}, ZERO)
        approver = []
        result, _journal = run_source(
            source, ScriptedBackend([turn]), gate_approver=approver.append
        )
        assert approver == []  # never consulted
        assert result == 0.1

    def test_conditional_gate_fires_when_true(self):
        source = (
            "agent A { model: mock } workflow W { "
            'step s { agent: A, prompt: "p", yields: m (map) } '
            'gate g when s.confidence < 0.7 output: s.confidence }'
        )
        turn = ModelTurn((), {"confidence": 0.1}, ZERO)
        seen = []

        def approve(gate_name):
            seen.append(gate_name)
            return True

        result, _journal = run_source(
            source, ScriptedBackend([turn]), gate_approver=approve
        )
        assert seen == ["g"]
        assert result == 0.1


class TestForks:
    FORKED = (
        "agent A { model: mock } workflow W { "
        "fork { "
        'branch one { agent: A, prompt: "p1", yields: a (string) } '
        'branch two { agent: A, prompt: "p2", yields: b (string) } } '
        "output: one.a }"
    )

    def test_both_branches_run_and_store(self):
        result, journal = run_source(self.FORKED, MockBackend(42))
        assert isinstance(result, str)
        prompts = [e["step"] for e in journal.events if e["kind"] == "prompt"]
        assert prompts == ["one", "two"]

    def test_branch_failure_cancels_siblings(self):
        source = (
            "agent A { model: mock } workflow W { "
            "fork { "
            'branch bad { agent: A, prompt: "p", yields: x (string), retry: 1 } '
            'branch good { agent: A, prompt: "q", yields: y (string) } } }'
        )
        wrong_type = ModelTurn((), 42, ZERO)  # number, yields says string
        with pytest.raises(interp.WorkflowFailure):
            run_source(source, ScriptedBackend([wrong_type]))
        journal = interp.Journal()
        program = parse(source)
        runner = interp.Interpreter(
            program, ScriptedBackend([wrong_type]), journal, interp.RunConfig()
        )
        with pytest.raises(interp.WorkflowFailure):
            runner.run(None, {})
        cancelled = next(
            e for e in journal.events if e["kind"] == "fork_cancelled"
        )
        assert cancelled["fork_branches"] == ["good"]
        prompts = [e["step"] for e in journal.events if e["kind"] == "prompt"]
        assert "good" not in prompts


class TestConcurrentForks:
    """Opt-in concurrent branches: same journal, fail-closed cancellation."""

    TOOLED = (
        "agent A { model: mock, grants: fs.write mutate, fs.list, "
        "budget: 1000 tokens } workflow W { "
        'step pre { agent: A, prompt: "prepare the context", '
        "yields: p (string) } "
        "fork { "
        'branch one { agent: A, prompt: "write the draft and save it", '
        "yields: a (string) } "
        'branch two { agent: A, prompt: "list the files", yields: b (list) } '
        'branch three { agent: A, prompt: "summarize the findings", '
        "yields: c (string) } } "
        'step post { agent: A, requires: two, prompt: "Use {two.b}", '
        "yields: d (string) } output: post.d }"
    )

    @staticmethod
    def _normalized(journal):
        """Events without volatile fields; run_start's fork mode is metadata."""
        out = []
        for event in journal.events:
            record = {
                key: value
                for key, value in event.items()
                if key not in ("ts", "seq")
            }
            if record["kind"] == "run_start":
                record.pop("forks")
            out.append(record)
        return out

    def test_concurrent_journal_matches_sequential(self, tmp_path):
        (tmp_path / "seq").mkdir()
        (tmp_path / "con").mkdir()
        result_seq, journal_seq = run_source(
            self.TOOLED, MockBackend(42), run_dir=str(tmp_path / "seq")
        )
        result_con, journal_con = run_source(
            self.TOOLED,
            MockBackend(42),
            run_dir=str(tmp_path / "con"),
            concurrent_forks=True,
        )
        assert result_seq == result_con
        assert self._normalized(journal_seq) == self._normalized(journal_con)
        # the turnstile: branch two lists the directory branch one wrote to
        listing = next(
            e for e in journal_con.events
            if e["kind"] == "tool_call" and e["tool"] == "fs.list"
        )
        assert listing["result"] == ["report.md"]
        # seq stays monotonic even though branches interleaved in real time
        seq_numbers = [event["seq"] for event in journal_con.events]
        assert seq_numbers == list(range(1, len(seq_numbers) + 1))

    def test_run_start_records_fork_mode(self):
        source = (
            "agent A { model: mock } workflow W { fork { "
            'branch one { agent: A, prompt: "p", yields: a (string) } } '
            "output: one.a }"
        )
        _result, journal = run_source(source, MockBackend(42))
        assert journal.events[0]["forks"] == "sequential"
        _result, journal = run_source(
            source, MockBackend(42), concurrent_forks=True
        )
        assert journal.events[0]["forks"] == "concurrent"

    def test_budget_abort_cancels_sibling_before_its_tools(self, tmp_path):
        source = (
            "agent A { model: mock, budget: 5 tokens } "
            "agent B { model: mock, grants: fs.write mutate } workflow W { "
            "fork { "
            'branch bad { agent: A, prompt: "p", yields: x (string) } '
            'branch slow { agent: B, prompt: "q", yields: y (string) } } }'
        )
        estimate = Usage(
            prompt_tokens=30, response_tokens=0, usd=0.0, seconds=0.0
        )
        turn_b = ModelTurn(
            tool_calls=(
                ToolCall(
                    tool="fs.write",
                    args={"path": "leak.txt", "content": "x"},
                ),
            ),
            response="ok",
            usage=ZERO,
        )
        backend = ByAgentBackend(
            {"A": ModelTurn((), "never", ZERO), "B": turn_b}, estimate
        )
        journal = interp.Journal()
        runner = interp.Interpreter(
            parse(source),
            backend,
            journal,
            interp.RunConfig(
                run_dir=str(tmp_path), concurrent_forks=True
            ),
        )
        # bad aborts at its budget check; slow's tool turnstile waits for
        # bad's thread to finish, so the sibling never executes its tool
        with pytest.raises(interp.RunAbort, match="budget exceeded"):
            runner.run(None, {})
        cancelled = next(
            e for e in journal.events if e["kind"] == "fork_cancelled"
        )
        assert cancelled["fork_branches"] == ["slow"]
        slow_calls = [
            e for e in journal.events
            if e["kind"] == "tool_call" and e["step"] == "slow"
        ]
        assert slow_calls == []
        assert not (tmp_path / "leak.txt").exists()

    def test_concurrent_budget_fits_exactly(self):
        source = (
            "agent A { model: mock, budget: 60 tokens } workflow W { "
            "fork { "
            'branch one { agent: A, prompt: "first", yields: a (string) } '
            'branch two { agent: A, prompt: "second", yields: b (string) } } '
            "output: one.a }"
        )
        estimate = Usage(
            prompt_tokens=30, response_tokens=0, usd=0.0, seconds=0.0
        )
        backend = ScriptedBackend(
            [ModelTurn((), "ok", estimate)], estimate=estimate
        )
        result, journal = run_source(source, backend, concurrent_forks=True)
        assert result == "ok"  # reservations released; no spurious abort
        budgets = [e for e in journal.events if e["kind"] == "budget"]
        assert len(budgets) == 2
        # barrier reconciliation: totals read in declaration order
        assert budgets[0]["spent"]["tokens"] == 30.0
        assert budgets[1]["spent"]["tokens"] == 60.0

    def test_budget_check_counts_inflight_reservations(self):
        source = "agent A { model: mock, budget: 50 tokens } workflow W { }"
        runner = interp.Interpreter(
            parse(source),
            MockBackend(42),
            interp.Journal(),
            interp.RunConfig(),
        )
        agent = runner._agents["A"]
        estimate = Usage(
            prompt_tokens=30, response_tokens=0, usd=0.0, seconds=0.0
        )
        runner._budget_check(agent, estimate)  # an in-flight sibling reserves
        with pytest.raises(interp.RunAbort, match="projected 60.0 > cap 50"):
            runner._budget_check(agent, estimate)

    def test_retry_recovers_inside_concurrent_branch(self):
        source = (
            "agent X { model: mock } agent Y { model: mock } workflow W { "
            "fork { "
            'branch flaky { agent: X, prompt: "p", yields: a (string), '
            "retry: 1 } "
            'branch steady { agent: Y, prompt: "q", yields: b (string) } } '
            "output: flaky.a }"
        )

        class FlakyBackend:
            """Agent X fails once with a retryable error, then recovers."""

            def __init__(self):
                self.failed = False

            def estimate_usage(self, *args):
                return ZERO

            def respond(self, agent_name, *args):
                if agent_name == "X" and not self.failed:
                    self.failed = True
                    raise BackendError("HTTP 503: flaky", retryable=True)
                return ModelTurn((), f"from {agent_name}", ZERO)

        result, journal = run_source(
            source, FlakyBackend(), concurrent_forks=True
        )
        assert result == "from X"
        retries = [e for e in journal.events if e["kind"] == "retry"]
        assert len(retries) == 1
        assert retries[0]["step"] == "flaky"


class TestScheduler:
    def test_forward_requires_defers_step(self):
        source = (
            "agent A { model: mock } workflow W { "
            'step a { agent: A, requires: z, prompt: "Use {z.val}", yields: val (string) } '
            'step z { agent: A, prompt: "zzz", yields: val (string) } '
            "output: a.val }"
        )
        _result, journal = run_source(source, MockBackend(42))
        prompts = [e["step"] for e in journal.events if e["kind"] == "prompt"]
        assert prompts == ["z", "a"]

    def test_gate_waits_for_deferred_earlier_step(self):
        source = (
            "agent A { model: mock } workflow W { "
            'step a { agent: A, requires: z, prompt: "Use {z.val}", yields: val (string) } '
            'gate g when a.val == "never" '
            'step z { agent: A, prompt: "zzz", yields: val (string) } '
            "output: z.val }"
        )
        _result, journal = run_source(source, MockBackend(42))
        order = [
            e["step"] if e["kind"] == "prompt" else e.get("gate")
            for e in journal.events
            if e["kind"] in ("prompt", "gate")
        ]
        assert order == ["z", "a", "g"]


class TestTimeouts:
    def test_timeout_aborts_after_slow_call(self):
        source = (
            "agent A { model: mock } workflow W { "
            'step s { agent: A, prompt: "p", yields: x (string), '
            "timeout: 0.05 seconds } }"
        )
        backend = ScriptedBackend(
            [ModelTurn((), "ok", ZERO)], sleep=0.2
        )
        with pytest.raises(interp.RunAbort, match="timeout"):
            run_source(source, backend)


class TestInputs:
    INPUT_WF = (
        'agent A { model: mock } workflow W { input: q (string), n (number) '
        'step s { agent: A, prompt: "{q}", yields: x (string) } }'
    )

    def test_missing_input_rejected(self):
        journal = interp.Journal()
        runner = interp.Interpreter(
            parse(self.INPUT_WF), MockBackend(), journal, interp.RunConfig()
        )
        with pytest.raises(interp.ValidationError, match="missing input 'n'"):
            runner.run(None, {"q": "hi"})

    def test_wrong_type_rejected(self):
        journal = interp.Journal()
        runner = interp.Interpreter(
            parse(self.INPUT_WF), MockBackend(), journal, interp.RunConfig()
        )
        with pytest.raises(interp.ValidationError, match="expects string"):
            runner.run(None, {"q": 5, "n": 1})

    def test_undeclared_input_rejected(self):
        journal = interp.Journal()
        runner = interp.Interpreter(
            parse(self.INPUT_WF), MockBackend(), journal, interp.RunConfig()
        )
        with pytest.raises(interp.ValidationError, match="undeclared input"):
            runner.run(None, {"q": "hi", "n": 1, "extra": True})


class TestJournal:
    def test_journal_writes_jsonl(self, tmp_path):
        path = tmp_path / "run.jsonl"
        journal = interp.Journal(path=str(path))
        journal.emit("run_start", workflow="W")
        journal.emit("run_end", status="ok")
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        first = json.loads(lines[0])
        second = json.loads(lines[1])
        assert first["seq"] == 1 and first["kind"] == "run_start"
        assert second["seq"] == 2 and second["kind"] == "run_end"
        assert "ts" in first and "ts" in second

    def test_unresolvable_reference_is_hard_error(self):
        source = (
            "agent A { model: mock } workflow W { "
            'step s { agent: A, prompt: "p", yields: m (map) } '
            'gate g when s.missing < 1 }'
        )
        turn = ModelTurn((), {"confidence": 0.5}, ZERO)
        with pytest.raises(interp.WorkflowFailure, match="cannot resolve"):
            run_source(source, ScriptedBackend([turn]))


class FailingBackend:
    """Backend whose respond() always raises the configured error."""

    def __init__(self, error):
        self.error = error
        self.calls = 0

    def estimate_usage(self, *args):
        return ZERO

    def respond(self, *args):
        self.calls += 1
        raise self.error


class TestBackendSelection:
    SOURCE = (
        "agent A { model: mock } workflow W { "
        'step s { agent: A, prompt: "p", yields: x (string) } '
        "output: s.x }"
    )

    def test_backends_map_selects_by_model(self):
        turn = ModelTurn((), "from-map", ZERO)
        scripted = ScriptedBackend([turn])
        program = parse(self.SOURCE)
        checker.require_clean(program)
        journal = interp.Journal()
        runner = interp.Interpreter(
            program, MockBackend(), journal, interp.RunConfig(),
            backends={"mock": scripted},
        )
        assert runner.run(None, {}) == "from-map"
        assert scripted.calls == 1

    def test_single_backend_still_works_without_map(self):
        # backward compatibility: no map means one backend for every agent
        turn = ModelTurn((), "legacy", ZERO)
        result, _ = run_source(self.SOURCE, ScriptedBackend([turn]))
        assert result == "legacy"

    def test_missing_wiring_fails_closed(self):
        program = parse(self.SOURCE)
        checker.require_clean(program)
        journal = interp.Journal()
        runner = interp.Interpreter(
            program, MockBackend(), journal, interp.RunConfig(),
            backends={"openai": MockBackend()},
        )
        with pytest.raises(interp.WorkflowFailure, match="no backend wired"):
            runner.run(None, {})


class TestBackendErrors:
    SOURCE = (
        "agent A { model: mock } workflow W { "
        'step s { agent: A, prompt: "p", yields: x (string), retry: 1 } '
        "output: s.x }"
    )

    def test_retryable_error_retries_then_fails(self):
        backend = FailingBackend(
            BackendError("HTTP 500: boom", retryable=True)
        )
        program = parse(self.SOURCE)
        checker.require_clean(program)
        journal = interp.Journal()
        runner = interp.Interpreter(
            program, backend, journal, interp.RunConfig()
        )
        with pytest.raises(interp.WorkflowFailure, match="failed after 2"):
            runner.run(None, {})
        assert backend.calls == 2
        events = kinds(journal)
        assert events.count("backend_error") == 2
        assert events.count("retry") == 1
        first_error = journal.events[
            events.index("backend_error")
        ]
        assert first_error["error"] == "HTTP 500: boom"
        assert first_error["retryable"] is True

    def test_hard_error_fails_immediately(self):
        backend = FailingBackend(
            BackendError("HTTP 401: bad key", retryable=False)
        )
        program = parse(self.SOURCE)
        checker.require_clean(program)
        journal = interp.Journal()
        runner = interp.Interpreter(
            program, backend, journal, interp.RunConfig()
        )
        with pytest.raises(interp.WorkflowFailure, match="HTTP 401"):
            runner.run(None, {})
        assert backend.calls == 1  # retry: 1 allows two; hard stops at one
        assert "retry" not in kinds(journal)
