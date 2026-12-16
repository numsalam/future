"""End-to-end CLI tests: `python -m future check|run` via subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from future import cli as cli_module
from future.backend import MockBackend
from future.openai_backend import OpenAIBackend
from future.parser import parse
from test_openai_backend import FakeProvider, completion

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = PROJECT_ROOT / "examples" / "research.future"


def cli(*argv, cwd=PROJECT_ROOT, env_extra=None):
    """Run the CLI as a real subprocess; stdin is never a tty."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "future", *argv],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=60,
        stdin=subprocess.DEVNULL,
        env=env,
    )


class TestCheck:
    def test_example_checks_clean(self):
        proc = cli("check", str(EXAMPLE))
        assert proc.returncode == 0
        assert proc.stdout.startswith("OK:")
        assert "3 agents" in proc.stdout

    def test_syntax_error_exits_2(self, tmp_path):
        bad = tmp_path / "bad.future"
        bad.write_text("agent {", encoding="utf-8")
        proc = cli("check", str(bad))
        assert proc.returncode == 2
        assert "syntax error" in proc.stderr

    def test_static_error_exits_2(self, tmp_path):
        bad = tmp_path / "bad.future"
        bad.write_text(
            "workflow W { step s { agent: Ghost } }", encoding="utf-8"
        )
        proc = cli("check", str(bad))
        assert proc.returncode == 2
        assert "unknown agent 'Ghost'" in proc.stderr


class TestRun:
    def test_example_runs_with_yes(self, tmp_path):
        journal = tmp_path / "run.jsonl"
        proc = cli(
            "run", str(EXAMPLE),
            "--seed", "42",
            "--input", "query=quantum computing",
            "--yes",
            "--journal", str(journal),
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout)  # output is valid JSON
        lines = journal.read_text(encoding="utf-8").strip().splitlines()
        records = [json.loads(line) for line in lines]
        assert records[0]["kind"] == "run_start"
        assert records[0]["gate_mode"] == "auto"
        assert records[-1]["kind"] == "run_end"
        assert records[-1]["status"] == "ok"
        kinds = {r["kind"] for r in records}
        assert {"prompt", "model_response", "tool_call", "budget", "gate"} <= kinds

    def test_missing_input_exits_2(self, tmp_path):
        proc = cli("run", str(EXAMPLE), "--yes")
        assert proc.returncode == 2
        assert "missing input 'query'" in proc.stderr

    def test_undeclared_input_exits_2(self, tmp_path):
        proc = cli(
            "run", str(EXAMPLE), "--input", "query=x", "--input", "extra=1"
        )
        assert proc.returncode == 2
        assert "undeclared input" in proc.stderr

    def test_gate_denied_without_yes_exits_4(self, tmp_path):
        gated = tmp_path / "gated.future"
        gated.write_text(
            'agent A { model: mock } workflow W { '
            'step s { agent: A, prompt: "p", yields: x (string) } '
            "gate final output: s.x }",
            encoding="utf-8",
        )
        proc = cli(
            "run", str(gated), "--journal", str(tmp_path / "j.jsonl")
        )
        assert proc.returncode == 4
        assert "denied" in proc.stderr

    def test_gate_approved_with_yes_exits_0(self, tmp_path):
        gated = tmp_path / "gated.future"
        gated.write_text(
            'agent A { model: mock } workflow W { '
            'step s { agent: A, prompt: "p", yields: x (string) } '
            "gate final output: s.x }",
            encoding="utf-8",
        )
        proc = cli(
            "run", str(gated), "--yes", "--journal", str(tmp_path / "j.jsonl")
        )
        assert proc.returncode == 0, proc.stderr

    def test_budget_abort_exits_3(self, tmp_path):
        tight = tmp_path / "tight.future"
        tight.write_text(
            'agent A { model: mock, budget: 1 tokens } workflow W { '
            'step s { agent: A, prompt: "hello there friend", '
            'yields: x (string) } }',
            encoding="utf-8",
        )
        proc = cli("run", str(tight), "--journal", str(tmp_path / "j.jsonl"))
        assert proc.returncode == 3
        assert "budget exceeded" in proc.stderr

    def test_multiple_workflows_require_selection(self, tmp_path):
        multi = tmp_path / "multi.future"
        multi.write_text(
            'agent A { model: mock } '
            'workflow W1 { step s { agent: A, prompt: "p", yields: x (string) } output: s.x } '
            'workflow W2 { step t { agent: A, prompt: "q", yields: y (string) } output: t.y }',
            encoding="utf-8",
        )
        proc = cli("run", str(multi))
        assert proc.returncode == 2
        assert "multiple workflows" in proc.stderr
        proc = cli("run", str(multi), "--workflow", "W2", "--yes")
        assert proc.returncode == 0, proc.stderr

    def test_default_journal_created(self, tmp_path):
        simple = tmp_path / "simple.future"
        simple.write_text(
            'agent A { model: mock } workflow W { '
            'step s { agent: A, prompt: "p", yields: x (string) } }',
            encoding="utf-8",
        )
        proc = cli("run", str(simple), "--yes", cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        assert "journal:" in proc.stderr
        journal_dir = tmp_path / "journal"
        assert journal_dir.is_dir()
        assert list(journal_dir.glob("W-42-*.jsonl"))

    def test_concurrent_forks_flag(self, tmp_path):
        forked = tmp_path / "forked.future"
        forked.write_text(
            'agent A { model: mock } workflow W { '
            "fork { "
            'branch one { agent: A, prompt: "p1", yields: a (string) } '
            'branch two { agent: A, prompt: "p2", yields: b (string) } } '
            "output: one.a }",
            encoding="utf-8",
        )
        journal = tmp_path / "j.jsonl"
        proc = cli(
            "run", str(forked), "--concurrent-forks", "--journal", str(journal)
        )
        assert proc.returncode == 0, proc.stderr
        records = [
            json.loads(line)
            for line in journal.read_text(encoding="utf-8").strip().splitlines()
        ]
        assert records[0]["kind"] == "run_start"
        assert records[0]["forks"] == "concurrent"
        assert records[-1]["kind"] == "run_end"
        assert records[-1]["status"] == "ok"
        prompts = [r["step"] for r in records if r["kind"] == "prompt"]
        assert prompts == ["one", "two"]  # declaration order in the journal
        seqs = [r["seq"] for r in records]
        assert seqs == list(range(1, len(seqs) + 1))


class TestBuildBackends:
    def test_mock_only_program_wires_mock(self):
        backends = cli_module._build_backends(
            parse("agent A { model: mock }"), 42
        )
        assert set(backends) == {"mock"}
        assert isinstance(backends["mock"], MockBackend)

    def test_openai_agent_wires_from_env(self, monkeypatch):
        monkeypatch.setenv("FUTURE_API_KEY", "k")
        program = parse("agent A { model: mock } agent B { model: openai }")
        backends = cli_module._build_backends(program, 1)
        assert set(backends) == {"mock", "openai"}
        assert isinstance(backends["openai"], OpenAIBackend)


class TestRealBackendOptIn:
    def test_openai_without_key_exits_2(self, tmp_path):
        program = tmp_path / "real.future"
        program.write_text(
            'agent A { model: openai } workflow W { '
            'step s { agent: A, prompt: "p", yields: x (string) } '
            "output: s.x }",
            encoding="utf-8",
        )
        proc = cli("run", str(program), env_extra={"FUTURE_API_KEY": ""})
        assert proc.returncode == 2
        assert "FUTURE_API_KEY" in proc.stderr

    def test_mock_program_never_touches_env(self, tmp_path):
        # a mock-only run works with no key configured at all
        program = tmp_path / "mock.future"
        program.write_text(
            'agent A { model: mock } workflow W { '
            'step s { agent: A, prompt: "p", yields: x (string) } '
            "output: s.x }",
            encoding="utf-8",
        )
        proc = cli(
            "run", str(program), "--yes", env_extra={"FUTURE_API_KEY": ""}
        )
        assert proc.returncode == 0, proc.stderr

    def test_openai_end_to_end_against_fake_provider(self, tmp_path):
        provider = FakeProvider()
        try:
            provider.queue(200, completion(content="hello from the wire"))
            program = tmp_path / "real.future"
            program.write_text(
                'agent A { model: openai } workflow W { '
                'step s { agent: A, prompt: "p", yields: x (string) } '
                "output: s.x }",
                encoding="utf-8",
            )
            proc = cli(
                "run",
                str(program),
                "--journal",
                str(tmp_path / "j.jsonl"),
                env_extra={
                    "FUTURE_API_KEY": "test-key",
                    "FUTURE_BASE_URL": provider.url,
                    "FUTURE_MODEL": "test-model",
                },
            )
            assert proc.returncode == 0, proc.stderr
            assert json.loads(proc.stdout) == "hello from the wire"
            assert provider.requests[0]["model"] == "test-model"
            assert provider.auth_headers == ["Bearer test-key"]
        finally:
            provider.close()

    def test_mixed_models_select_backends_per_agent(self, tmp_path):
        provider = FakeProvider()
        try:
            provider.queue(200, completion(content="wire answer"))
            program = tmp_path / "mixed.future"
            program.write_text(
                "agent M { model: mock } agent O { model: openai } "
                "workflow W { "
                'step a { agent: M, prompt: "p", yields: x (string) } '
                'step b { agent: O, requires: a, prompt: "Use {a.x}", '
                'yields: y (string) } '
                "output: b.y }",
                encoding="utf-8",
            )
            proc = cli(
                "run",
                str(program),
                "--seed",
                "7",
                "--journal",
                str(tmp_path / "j.jsonl"),
                env_extra={
                    "FUTURE_API_KEY": "test-key",
                    "FUTURE_BASE_URL": provider.url,
                },
            )
            assert proc.returncode == 0, proc.stderr
            assert json.loads(proc.stdout) == "wire answer"
            assert len(provider.requests) == 1  # only agent O hit the wire
            user_message = provider.requests[0]["messages"][-1]["content"]
            assert user_message.startswith("Use Mock analysis of")
        finally:
            provider.close()
