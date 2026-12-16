"""Tests for the journal viewer: parsing, rendering, filters, CLI."""

from __future__ import annotations

import json

import pytest

from future import journal as journal_module
from test_cli import PROJECT_ROOT, cli

EXAMPLES = PROJECT_ROOT / "examples"


def _record(seq, kind, **fields):
    record = {"seq": seq, "ts": "2026-12-16T00:00:00Z", "kind": kind}
    record.update(fields)
    return record


def _write(tmp_path, records):
    path = tmp_path / "journal.jsonl"
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return str(path)


FULL_RUN = [
    _record(1, "run_start", workflow="W", seed=7, inputs={"q": "x"},
            gate_mode="auto", forks="sequential"),
    _record(2, "prompt", step="s", agent="a", prompt="do the thing"),
    _record(3, "model_response", step="s", response="ok",
            usage={"prompt_tokens": 4, "response_tokens": 2,
                   "usd": 0.0001, "seconds": 0.25}),
    _record(4, "tool_call", step="s", tool="web.search", args={"q": "x"},
            granted=True, result=["r"]),
    _record(5, "budget", step="s", agent="a",
            usage={"prompt_tokens": 4, "response_tokens": 2,
                   "usd": 0.0001, "seconds": 0.25},
            spent={"tokens": 6.0, "usd": 0.0001, "seconds": 0.25},
            caps={"tokens": 1000, "usd": 0.5, "seconds": 60}),
    _record(6, "validation_failure", step="s", errors=["bad type"]),
    _record(7, "validation_note", step="s", schema="S", extra_fields=["n"]),
    _record(8, "retry", step="s", attempt=1, delay_seconds=0.1),
    _record(9, "backend_error", step="s", attempt=1, retryable=True,
            error="boom"),
    _record(10, "gate", gate="g", conditional=True, decision="approved",
            mode="auto"),
    _record(11, "fork_cancelled", fork_branches=["b2"],
            reason="sibling branch failed"),
    _record(12, "abort", cause="budget exceeded", code=3),
    _record(13, "run_end", status="failed", error="budget exceeded",
            code=3),
]

OK_RUN = [
    _record(1, "run_start", workflow="W", seed=7, inputs={"q": "x"},
            gate_mode="auto", forks="sequential"),
    _record(2, "prompt", step="s", agent="a", prompt="p"),
    _record(3, "model_response", step="s", response="ok",
            usage={"prompt_tokens": 1, "response_tokens": 1,
                   "usd": 0.0, "seconds": 0.0}),
    _record(4, "budget", step="s", agent="a",
            usage={"prompt_tokens": 1, "response_tokens": 1,
                   "usd": 0.0, "seconds": 0.0},
            spent={"tokens": 2.0, "usd": 0.0, "seconds": 0.0},
            caps={"tokens": 100, "usd": 0.5, "seconds": 60}),
    _record(5, "gate", gate="g", conditional=False, decision="approved",
            mode="auto"),
    _record(6, "run_end", status="ok", output="done"),
]


class TestLoadEvents:
    def test_loads_every_record(self, tmp_path):
        events = journal_module.load_events(_write(tmp_path, FULL_RUN))
        assert len(events) == 13
        assert events[0]["kind"] == "run_start"
        assert events[-1]["kind"] == "run_end"

    def test_empty_file_loads_zero_events(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        assert journal_module.load_events(str(path)) == []

    def test_blank_line_fails_closed_with_line_number(self, tmp_path):
        path = tmp_path / "blank.jsonl"
        path.write_text(
            json.dumps(FULL_RUN[0]) + "\n\n" + json.dumps(FULL_RUN[1]) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(journal_module.JournalError, match="line 2"):
            journal_module.load_events(str(path))

    def test_invalid_json_reports_line_number(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text(
            json.dumps(_record(1, "run_start", workflow="W")) + "\nnot json\n",
            encoding="utf-8",
        )
        with pytest.raises(journal_module.JournalError, match="line 2"):
            journal_module.load_events(str(path))

    def test_non_object_line_fails(self, tmp_path):
        path = tmp_path / "array.jsonl"
        path.write_text("[1, 2]\n", encoding="utf-8")
        with pytest.raises(
            journal_module.JournalError, match="not a JSON object"
        ):
            journal_module.load_events(str(path))

    def test_missing_envelope_field_fails(self, tmp_path):
        for field in ("seq", "ts", "kind"):
            record = dict(FULL_RUN[0])
            del record[field]
            path = tmp_path / f"missing-{field}.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            with pytest.raises(
                journal_module.JournalError, match=f"invalid {field!r}"
            ):
                journal_module.load_events(str(path))

    def test_bool_seq_fails(self, tmp_path):
        record = dict(FULL_RUN[0])
        record["seq"] = True
        path = tmp_path / "bool.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        with pytest.raises(
            journal_module.JournalError, match="invalid 'seq'"
        ):
            journal_module.load_events(str(path))

    def test_non_string_ts_fails(self, tmp_path):
        record = dict(FULL_RUN[0])
        record["ts"] = 123
        path = tmp_path / "ts.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        with pytest.raises(
            journal_module.JournalError, match="invalid 'ts'"
        ):
            journal_module.load_events(str(path))

    def test_missing_file_raises_oserror(self, tmp_path):
        with pytest.raises(OSError):
            journal_module.load_events(str(tmp_path / "nope.jsonl"))


class TestTimeline:
    def test_every_known_kind_renders_its_salient_fields(self, tmp_path):
        events = journal_module.load_events(_write(tmp_path, FULL_RUN))
        lines = journal_module.render_timeline(events)
        assert len(lines) == 13
        assert "workflow=W seed=7 gate_mode=auto forks=sequential" in lines[0]
        assert 'step=s agent=a "do the thing"' in lines[1]
        assert "tokens=4+2" in lines[2]
        assert "tool=web.search granted=true" in lines[3]
        assert "spent tokens=6/1000 usd=0.0001/0.5 seconds=0.25/60" in lines[4]
        assert "errors=[bad type]" in lines[5]
        assert "schema=S extra_fields=[n]" in lines[6]
        assert "attempt=1 delay_seconds=0.1" in lines[7]
        assert "retryable=true error=boom" in lines[8]
        assert "gate=g decision=approved mode=auto conditional=true" in lines[9]
        assert "branches=[b2]" in lines[10]
        assert "cause=budget exceeded code=3" in lines[11]
        assert "status=failed code=3" in lines[12]

    def test_unknown_kind_renders_generically(self):
        event = {"seq": 1, "ts": "t", "kind": "brand_new", "x": 1}
        line = journal_module.render_timeline([event])[0]
        assert "brand_new" in line
        assert '"x": 1' in line  # remaining fields shown, never hidden

    def test_long_prompt_is_truncated_to_one_line(self):
        event = _record(1, "prompt", step="s", agent="a", prompt="word " * 40)
        lines = journal_module.render_timeline([event])
        assert len(lines) == 1
        assert "…" in lines[0]

    def test_multiline_prompt_is_flattened(self):
        event = _record(
            1, "prompt", step="s", agent="a", prompt="line one\nline two"
        )
        lines = journal_module.render_timeline([event])
        assert len(lines) == 1
        assert "line one line two" in lines[0]

    def test_seq_column_is_aligned(self):
        events = [
            {"seq": 1, "ts": "t", "kind": "run_start"},
            {"seq": 10, "ts": "t", "kind": "run_end", "status": "ok"},
        ]
        lines = journal_module.render_timeline(events)
        assert lines[0].startswith(" 1  ")
        assert lines[1].startswith("10  ")

    def test_empty_timeline(self):
        assert journal_module.render_timeline([]) == []


class TestFilterEvents:
    def test_no_filters_returns_everything(self):
        kept = journal_module.filter_events(FULL_RUN, [], [])
        assert kept == FULL_RUN
        assert kept is not FULL_RUN

    def test_kind_filter(self):
        kept = journal_module.filter_events(FULL_RUN, ["tool_call", "gate"], [])
        assert [e["kind"] for e in kept] == ["tool_call", "gate"]

    def test_step_filter(self):
        kept = journal_module.filter_events(FULL_RUN, [], ["s"])
        assert len(kept) == 8
        assert all(e.get("step") == "s" for e in kept)

    def test_kind_and_step_combine_as_and(self):
        kept = journal_module.filter_events(FULL_RUN, ["budget"], ["other"])
        assert kept == []

    def test_filter_matching_nothing(self):
        assert journal_module.filter_events(FULL_RUN, ["nope"], []) == []


class TestSummary:
    def test_ok_run_summary(self, tmp_path):
        events = journal_module.load_events(_write(tmp_path, OK_RUN))
        lines = journal_module.render_summary(events)
        assert "workflow: W (seed 7, gate_mode auto, forks sequential)" in lines
        assert 'inputs: {"q": "x"}' in lines
        assert "status: ok" in lines
        assert "usage: a tokens=2/100, usd=0/0.5, seconds=0/60" in lines
        assert "gate: g approved (mode auto)" in lines

    def test_failed_run_summary(self, tmp_path):
        events = [
            _record(1, "run_start", workflow="W", seed=7, inputs={},
                    gate_mode="deny", forks="sequential"),
            _record(2, "abort", cause="boom", code=1),
            _record(3, "run_end", status="failed", error="boom", code=1),
        ]
        lines = journal_module.render_summary(events)
        assert "status: failed (code 1: boom)" in lines

    def test_truncated_journal_is_incomplete(self):
        lines = journal_module.render_summary([FULL_RUN[0]])
        assert "status: incomplete (no run_end record)" in lines

    def test_empty_journal_reports_honestly(self):
        lines = journal_module.render_summary([])
        assert "workflow: (no run_start record)" in lines
        assert "usage: (no budget records)" in lines
        assert "gates: (none)" in lines

    def test_usage_uses_last_budget_per_agent(self):
        events = [
            _record(1, "run_start", workflow="W", seed=1, inputs={},
                    gate_mode="auto", forks="sequential"),
            _record(2, "budget", step="s", agent="a",
                    spent={"tokens": 5.0}, caps={"tokens": 100}),
            _record(3, "budget", step="t", agent="a",
                    spent={"tokens": 12.0}, caps={"tokens": 100}),
            _record(4, "budget", step="u", agent="b",
                    spent={"usd": 0.1}, caps={"usd": 1.0}),
            _record(5, "run_end", status="ok", output="x"),
        ]
        usage = [l for l in journal_module.render_summary(events)
                 if l.startswith("usage: ")]
        assert "usage: a tokens=12/100" in usage
        assert "usage: b usd=0.1/1" in usage

    def test_spent_without_cap_renders_bare(self):
        events = [
            _record(1, "budget", step="s", agent="a",
                    spent={"tokens": 5.0}, caps={}),
        ]
        assert "usage: a tokens=5" in journal_module.render_summary(events)

    def test_non_monotonic_seq_warns(self):
        events = [
            _record(1, "run_start", workflow="W", seed=1, inputs={},
                    gate_mode="auto", forks="sequential"),
            _record(2, "run_end", status="ok", output="x"),
            _record(2, "run_end", status="ok", output="x"),
        ]
        lines = journal_module.render_summary(events)
        assert any("not monotonic" in line for line in lines)

    def test_monotonic_seq_gives_no_warning(self, tmp_path):
        events = journal_module.load_events(_write(tmp_path, OK_RUN))
        lines = journal_module.render_summary(events)
        assert not any("monotonic" in line for line in lines)


class TestCliJournal:
    def _run_research(self, tmp_path):
        journal_path = tmp_path / "run.jsonl"
        run = cli(
            "run", str(EXAMPLES / "research.future"),
            "--input", "query=quantum computing", "--yes",
            "--journal", str(journal_path),
        )
        assert run.returncode == 0, run.stderr
        return journal_path

    def test_viewer_on_real_run_journal(self, tmp_path):
        journal_path = self._run_research(tmp_path)
        proc = cli("journal", str(journal_path))
        assert proc.returncode == 0, proc.stderr
        assert "workflow: Research" in proc.stdout
        assert "status: ok" in proc.stdout
        assert "usage: " in proc.stdout
        assert "gate: " in proc.stdout

    def test_kind_filter_leaves_summary_whole(self, tmp_path):
        journal_path = self._run_research(tmp_path)
        proc = cli("journal", str(journal_path), "--kind", "tool_call")
        assert proc.returncode == 0, proc.stderr
        assert "tool_call" in proc.stdout
        assert "agent=" not in proc.stdout  # prompt/budget lines filtered out
        assert "status: ok" in proc.stdout  # summary describes the whole run

    def test_step_filter(self, tmp_path):
        journal_path = self._run_research(tmp_path)
        proc = cli("journal", str(journal_path), "--step", "find")
        assert proc.returncode == 0, proc.stderr
        assert "step=find" in proc.stdout
        assert "step=summarize" not in proc.stdout

    def test_json_output_is_jsonl(self, tmp_path):
        journal_path = self._run_research(tmp_path)
        proc = cli("journal", str(journal_path), "--json", "--kind", "gate")
        assert proc.returncode == 0, proc.stderr
        records = [json.loads(line) for line in proc.stdout.splitlines()]
        assert records
        assert all(r["kind"] == "gate" for r in records)
        assert "summary" not in proc.stdout

    def test_json_passthrough_preserves_records(self, tmp_path):
        line = (
            '{"seq": 1, "ts": "t", "kind": "gate", '
            '"gate": "g", "decision": "approved"}'
        )
        path = tmp_path / "one.jsonl"
        path.write_text(line + "\n", encoding="utf-8")
        proc = cli("journal", str(path), "--json")
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout == line + "\n"

    def test_malformed_journal_exits_2_with_line_number(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text(
            '{"seq": 1, "ts": "t", "kind": "run_start"}\noops\n',
            encoding="utf-8",
        )
        proc = cli("journal", str(path))
        assert proc.returncode == 2
        assert "line 2" in proc.stderr

    def test_missing_file_exits_2(self, tmp_path):
        proc = cli("journal", str(tmp_path / "nope.jsonl"))
        assert proc.returncode == 2
        assert "cannot read" in proc.stderr

    def test_empty_journal_exits_0_and_reports_incomplete(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        proc = cli("journal", str(path))
        assert proc.returncode == 0, proc.stderr
        assert "status: incomplete" in proc.stdout

    def test_unknown_kind_renders_and_exits_0(self, tmp_path):
        path = tmp_path / "future.jsonl"
        path.write_text(
            '{"seq": 1, "ts": "t", "kind": "brand_new", "x": 1}\n',
            encoding="utf-8",
        )
        proc = cli("journal", str(path))
        assert proc.returncode == 0, proc.stderr
        assert "brand_new" in proc.stdout


class TestAcceptance:
    EXAMPLE_RUNS = [
        ("minimal.future", "topic=moon bases"),
        ("research.future", "query=quantum computing"),
        ("code-review.future", "patch=fix null-pointer deref in parser"),
        ("data-pipeline.future", "dataset=q3 sales"),
    ]

    def test_viewer_reads_every_example_journal(self, tmp_path):
        for name, given in self.EXAMPLE_RUNS:
            journal_path = tmp_path / f"{name}.journal.jsonl"
            run = cli(
                "run", str(EXAMPLES / name), "--input", given, "--yes",
                "--journal", str(journal_path),
            )
            assert run.returncode == 0, (name, run.stderr)
            proc = cli("journal", str(journal_path))
            assert proc.returncode == 0, (name, proc.stderr)
            assert "status: ok" in proc.stdout, (name, proc.stdout)
            assert "usage: " in proc.stdout, (name, proc.stdout)
