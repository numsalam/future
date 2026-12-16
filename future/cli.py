"""Command-line interface: `python -m future check|run|fmt|journal FILE` (README).

Exit codes per SPEC.md §6: 0 success, 1 workflow failure (or, for
`fmt --check`, an unformatted file), 2 static, validation, or backend
configuration error, 3 budget/timeout abort, 4 gate denial. Gates
default to DENY in non-interactive runs — approval must be explicit
(--yes). The `journal` viewer exits 2 on a malformed journal file and
0 otherwise; the run's own status lives in the records, not the exit.
Static warnings (SPEC.md §9) print with a warning prefix and never
change exit codes; --strict promotes them to errors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from future import checker, fmt, interp, journal, lexer, nodes, parser
from future.backend import (
    KNOWN_MODELS,
    Backend,
    BackendConfigError,
    MockBackend,
)
from future.openai_backend import OpenAIBackend


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = _build_arg_parser().parse_args(argv)
    if args.command == "fmt":
        return _fmt(args)
    if args.command == "journal":
        return _journal(args)
    try:
        with open(args.file, "r", encoding="utf-8") as handle:
            source = handle.read()
    except OSError as exc:
        print(f"future: cannot read {args.file}: {exc}", file=sys.stderr)
        return 2
    try:
        program = parser.parse(source)
    except (lexer.LexError, parser.ParseError) as exc:
        print(f"future: syntax error: {exc}", file=sys.stderr)
        return 2
    diagnostics = checker.check_program(program)
    has_errors = any(d.severity == "error" for d in diagnostics)
    for diag in diagnostics:
        label = "error" if diag.severity == "error" or args.strict else "warning"
        print(f"future: {label}: {diag}", file=sys.stderr)
    if has_errors or (args.strict and diagnostics):
        return 2
    if args.command == "check":
        return _report_check_ok(program)
    return _run(args, program)


def _fmt(args: argparse.Namespace) -> int:
    """Format files in place, or report unformatted files with --check."""
    exit_code = 0
    for path in args.files:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                source = handle.read()
        except OSError as exc:
            print(f"future: cannot read {path}: {exc}", file=sys.stderr)
            return 2
        try:
            formatted = fmt.format_source(source)
        except (lexer.LexError, parser.ParseError) as exc:
            print(f"future: syntax error in {path}: {exc}", file=sys.stderr)
            exit_code = 2
            continue
        except fmt.RoundTripError as exc:
            print(f"future: {path}: {exc}; file left unchanged", file=sys.stderr)
            exit_code = 2
            continue
        if formatted == source:
            continue
        if args.check:
            print(f"future: {path} is not formatted", file=sys.stderr)
            exit_code = max(exit_code, 1)
            continue
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(formatted)
        except OSError as exc:
            print(f"future: cannot write {path}: {exc}", file=sys.stderr)
            exit_code = 2
    return exit_code


def _journal(args: argparse.Namespace) -> int:
    """Render a run journal as a timeline plus a closing summary."""
    try:
        events = journal.load_events(args.file)
    except OSError as exc:
        print(f"future: cannot read {args.file}: {exc}", file=sys.stderr)
        return 2
    except journal.JournalError as exc:
        print(f"future: {exc}", file=sys.stderr)
        return 2
    shown = journal.filter_events(events, args.kind, args.step)
    if args.json:
        for event in shown:
            print(json.dumps(event, default=str))
        return 0
    lines = journal.render_timeline(shown)
    for line in lines:
        print(line)
    if lines:
        print()
    for line in journal.render_summary(events):
        print(line)
    return 0


def _report_check_ok(program: nodes.Program) -> int:
    counts: dict[str, int] = {}
    for decl in program.declarations:
        key = type(decl).__name__.removesuffix("Decl").lower()
        counts[key] = counts.get(key, 0) + 1
    summary = ", ".join(f"{n} {k}s" for k, n in sorted(counts.items()))
    print(f"OK: {summary or 'empty program'}")
    return 0


def _build_backends(program: nodes.Program, seed: int) -> dict[str, Backend]:
    """Wire one backend per model name the program's agents declare."""
    models = sorted(
        {
            decl.model.name
            for decl in program.declarations
            if isinstance(decl, nodes.AgentDecl)
        }
    )
    backends: dict[str, Backend] = {}
    for name in models:
        if name == "mock":
            backends[name] = MockBackend(seed=seed)
        elif name == "openai":
            backends[name] = OpenAIBackend.from_env()
        else:
            raise BackendConfigError(
                f"no backend for model {name!r} "
                f"(known models: {', '.join(KNOWN_MODELS)})"
            )
    return backends


def _run(args: argparse.Namespace, program: nodes.Program) -> int:
    workflows = [
        d for d in program.declarations if isinstance(d, nodes.WorkflowDecl)
    ]
    if args.workflow is not None:
        wf = next((w for w in workflows if w.name == args.workflow), None)
        if wf is None:
            print(
                f"future: no workflow named {args.workflow!r}", file=sys.stderr
            )
            return 2
    elif len(workflows) == 1:
        wf = workflows[0]
    else:
        print("future: multiple workflows; use --workflow NAME", file=sys.stderr)
        return 2
    try:
        backends = _build_backends(program, args.seed)
    except BackendConfigError as exc:
        print(f"future: {exc}", file=sys.stderr)
        return 2
    try:
        inputs = _collect_inputs(wf, args.input)
    except interp.ValidationError as exc:
        print(f"future: {exc}", file=sys.stderr)
        return 2
    journal_path = args.journal or os.path.join(
        "journal",
        f"{wf.name}-{args.seed}-"
        f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.jsonl",
    )
    _ensure_parent(journal_path)
    journal = interp.Journal(path=journal_path)
    if args.yes:
        gate_mode, approver = "auto", (lambda gate_name: True)
    elif sys.stdin.isatty():
        gate_mode, approver = "interactive", _interactive_approver
    else:
        gate_mode, approver = "deny", None
    config = interp.RunConfig(
        seed=args.seed,
        run_dir=args.run_dir,
        gate_approver=approver,
        gate_mode=gate_mode,
        concurrent_forks=args.concurrent_forks,
    )
    runner = interp.Interpreter(
        program,
        backends.get("mock", MockBackend(seed=args.seed)),
        journal,
        config,
        backends=backends,
    )
    try:
        result = runner.run(wf.name, inputs)
    except interp.ValidationError as exc:
        print(f"future: {exc}", file=sys.stderr)
        return 2
    except interp.WorkflowFailure as exc:
        print(f"future: workflow failed: {exc}", file=sys.stderr)
        return 1
    except interp.RunAbort as exc:
        print(f"future: aborted: {exc}", file=sys.stderr)
        return 3
    except interp.GateDenied as exc:
        print(f"future: {exc}", file=sys.stderr)
        return 4
    print(json.dumps(result, indent=2, default=str))
    print(f"journal: {journal_path}", file=sys.stderr)
    return 0


def _collect_inputs(wf: nodes.WorkflowDecl, raw: list[str]) -> dict:
    """Convert NAME=VALUE strings against the declared inputs."""
    given: dict[str, str] = {}
    for item in raw:
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise interp.ValidationError(
                f"--input expects NAME=VALUE, got {item!r}"
            )
        given[name] = value
    converted: dict[str, object] = {}
    for inp in wf.inputs:
        if inp.name not in given:
            raise interp.ValidationError(
                f"missing input {inp.name!r} ({inp.type_name})"
            )
        converted[inp.name] = _convert_input(
            inp.name, given[inp.name], inp.type_name
        )
    extra = sorted(set(given) - {inp.name for inp in wf.inputs})
    if extra:
        raise interp.ValidationError(
            f"undeclared input(s): {', '.join(extra)}"
        )
    return converted


def _convert_input(name: str, value: str, type_name: str) -> object:
    if type_name == "string":
        return value
    if type_name == "bool":
        if value in ("true", "false"):
            return value == "true"
        raise interp.ValidationError(
            f"input {name!r}: expected true/false, got {value!r}"
        )
    if type_name == "number":
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError as exc:
                raise interp.ValidationError(
                    f"input {name!r}: expected a number, got {value!r}"
                ) from exc
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise interp.ValidationError(
            f"input {name!r}: expected {type_name} JSON, got {value!r}"
        ) from exc
    if not interp.type_ok(parsed, type_name):
        raise interp.ValidationError(
            f"input {name!r}: expected {type_name} JSON, got {value!r}"
        )
    return parsed


def _interactive_approver(gate_name: str) -> bool:
    try:
        answer = input(f"gate {gate_name!r}: approve? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="future",
        description="FUTURE agent language toolchain (mock backend by default)",
    )
    sub = ap.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser(
        "check", help="parse and statically check a .future file"
    )
    p_check.add_argument("file", help="path to a .future source file")
    p_check.add_argument(
        "--strict",
        action="store_true",
        help="promote warnings to errors (exit 2)",
    )
    p_fmt = sub.add_parser(
        "fmt", help="format .future files in place (canonical style)"
    )
    p_fmt.add_argument(
        "files", nargs="+", metavar="FILE", help=".future source file(s)"
    )
    p_fmt.add_argument(
        "--check",
        action="store_true",
        help="report unformatted files and exit 1; write nothing",
    )
    p_journal = sub.add_parser(
        "journal",
        help="render a run journal (.jsonl) as a readable timeline",
    )
    p_journal.add_argument("file", help="path to a run journal (.jsonl)")
    p_journal.add_argument(
        "--kind",
        action="append",
        default=[],
        metavar="KIND",
        help="show only these event kinds (repeatable)",
    )
    p_journal.add_argument(
        "--step",
        action="append",
        default=[],
        metavar="STEP",
        help="show only these steps (repeatable; AND with --kind)",
    )
    p_journal.add_argument(
        "--json",
        action="store_true",
        help="print the filtered records as JSONL (no timeline or summary)",
    )
    p_run = sub.add_parser(
        "run",
        help="execute a workflow (mock backend; agents may opt into a "
        "real one via model: openai)",
    )
    p_run.add_argument("file", help="path to a .future source file")
    p_run.add_argument(
        "--workflow", help="workflow to run (default: the only one)"
    )
    p_run.add_argument(
        "--seed", type=int, default=42, help="mock backend seed (default: 42)"
    )
    p_run.add_argument(
        "--journal",
        help="journal path (default: journal/<wf>-<seed>-<ts>.jsonl)",
    )
    p_run.add_argument(
        "--run-dir", default=".", help="sandbox directory for fs tools"
    )
    p_run.add_argument(
        "--yes",
        action="store_true",
        help="auto-approve gates (recorded in the journal)",
    )
    p_run.add_argument(
        "--concurrent-forks",
        action="store_true",
        help="run fork branches concurrently (recorded in the journal; "
        "the journal itself stays in declaration order)",
    )
    p_run.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="workflow input (repeatable)",
    )
    p_run.add_argument(
        "--strict",
        action="store_true",
        help="promote warnings to errors: refuse to start the run",
    )
    return ap
