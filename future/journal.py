"""Journal viewer: render a JSONL audit journal as a readable timeline.

`future journal FILE.jsonl` prints one line per event — seq, kind, and
the salient fields for that kind — followed by a closing summary:
workflow, status, total usage vs. budget caps, and gate decisions.
`--kind`/`--step` filter the timeline; `--json` passes the filtered
records through as JSONL for scripting. Parsing is fail-closed: the
first malformed line aborts the render with its line number, and
nothing is silently skipped.
"""

from __future__ import annotations

import json

_KIND_WIDTH = 18  # widest known kind: validation_failure
_PREVIEW_LIMIT = 48


class JournalError(Exception):
    """A malformed journal line; the message carries path and line number."""


def load_events(path: str) -> list[dict]:
    """Parse a JSONL journal; the first malformed line raises."""
    events: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                raise JournalError(f"{path}: line {number}: empty line")
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise JournalError(
                    f"{path}: line {number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise JournalError(
                    f"{path}: line {number}: not a JSON object"
                )
            for name, expected in (("seq", int), ("ts", str), ("kind", str)):
                value = record.get(name)
                if isinstance(value, bool) or not isinstance(value, expected):
                    raise JournalError(
                        f"{path}: line {number}: missing or invalid "
                        f"{name!r} (expected {expected.__name__})"
                    )
            events.append(record)
    return events


def filter_events(
    events: list[dict], kinds: list[str], steps: list[str]
) -> list[dict]:
    """Keep the events matching every given filter (kinds AND steps)."""
    kind_set = set(kinds)
    step_set = set(steps)
    if not kind_set and not step_set:
        return list(events)
    kept: list[dict] = []
    for event in events:
        if kind_set and event.get("kind") not in kind_set:
            continue
        if step_set and event.get("step") not in step_set:
            continue
        kept.append(event)
    return kept


def render_timeline(events: list[dict]) -> list[str]:
    """One line per event: seq, kind, and the salient fields."""
    if not events:
        return []
    width = max(len(str(event["seq"])) for event in events)
    return [_event_line(event, width) for event in events]


def render_summary(events: list[dict]) -> list[str]:
    """Closing summary: workflow, status, usage vs caps, gate decisions."""
    lines: list[str] = []
    start = next((e for e in events if e.get("kind") == "run_start"), None)
    if start is None:
        lines.append("workflow: (no run_start record)")
    else:
        lines.append(
            f"workflow: {start.get('workflow', '?')} "
            f"(seed {start.get('seed', '?')}, "
            f"gate_mode {start.get('gate_mode', '?')}, "
            f"forks {start.get('forks', '?')})"
        )
        if "inputs" in start:
            lines.append(
                "inputs: "
                + _short(json.dumps(start["inputs"], default=str), limit=100)
            )
    ends = [e for e in events if e.get("kind") == "run_end"]
    if not ends:
        lines.append("status: incomplete (no run_end record)")
    elif ends[-1].get("status") == "ok":
        lines.append("status: ok")
    else:
        end = ends[-1]
        lines.append(
            f"status: {end.get('status', '?')} "
            f"(code {end.get('code', '?')}: {_short(end.get('error', '?'))})"
        )
    lines.extend(_usage_lines(events))
    lines.extend(_gate_lines(events))
    if not _seq_monotonic(events):
        lines.append(
            "warning: seq is not monotonic — the journal may be spliced"
        )
    return lines


# ----------------------------------------------------------------------
# timeline rendering

def _event_line(event: dict, width: int) -> str:
    seq = str(event["seq"])
    kind = str(event["kind"])
    return f"{seq:>{width}}  {kind:<{_KIND_WIDTH}}  {_salient(event)}"


def _salient(event: dict) -> str:
    handler = _SALIENT.get(event["kind"], _salient_fields)
    return handler(event)


def _salient_run_start(event: dict) -> str:
    return (
        f"workflow={event.get('workflow', '?')} "
        f"seed={event.get('seed', '?')} "
        f"gate_mode={event.get('gate_mode', '?')} "
        f"forks={event.get('forks', '?')}"
    )


def _salient_prompt(event: dict) -> str:
    return (
        f"step={event.get('step', '?')} agent={event.get('agent', '?')} "
        f"\"{_short(event.get('prompt', ''))}\""
    )


def _salient_model_response(event: dict) -> str:
    usage = event.get("usage") or {}
    tokens = (
        f"{usage.get('prompt_tokens', '?')}"
        f"+{usage.get('response_tokens', '?')}"
    )
    return (
        f"step={event.get('step', '?')} tokens={tokens} "
        f"usd={_num(usage.get('usd', '?'))} "
        f"seconds={_num(usage.get('seconds', '?'))}"
    )


def _salient_tool_call(event: dict) -> str:
    granted = "true" if event.get("granted") else "false"
    line = (
        f"step={event.get('step', '?')} tool={event.get('tool', '?')} "
        f"granted={granted}"
    )
    if "error" in event:
        line += f" error={_short(event['error'])}"
    return line


def _salient_budget(event: dict) -> str:
    parts = _spent_parts(event.get("spent") or {}, event.get("caps") or {})
    return (
        f"step={event.get('step', '?')} agent={event.get('agent', '?')} "
        f"spent {' '.join(parts) if parts else '(no usage recorded)'}"
    )


def _salient_validation_failure(event: dict) -> str:
    line = f"step={event.get('step', '?')}"
    if "schema" in event:
        line += f" schema={event['schema']}"
    errors = "; ".join(str(e) for e in event.get("errors") or [])
    return f"{line} errors=[{_short(errors)}]"


def _salient_validation_note(event: dict) -> str:
    extras = ", ".join(str(f) for f in event.get("extra_fields") or [])
    return (
        f"step={event.get('step', '?')} schema={event.get('schema', '?')} "
        f"extra_fields=[{extras}]"
    )


def _salient_retry(event: dict) -> str:
    return (
        f"step={event.get('step', '?')} attempt={event.get('attempt', '?')} "
        f"delay_seconds={event.get('delay_seconds', '?')}"
    )


def _salient_backend_error(event: dict) -> str:
    retryable = "true" if event.get("retryable") else "false"
    return (
        f"step={event.get('step', '?')} attempt={event.get('attempt', '?')} "
        f"retryable={retryable} error={_short(event.get('error', '?'))}"
    )


def _salient_gate(event: dict) -> str:
    line = f"gate={event.get('gate', '?')} decision={event.get('decision', '?')}"
    if "mode" in event:
        line += f" mode={event['mode']}"
    if "conditional" in event:
        state = "true" if event["conditional"] else "false"
        line += f" conditional={state}"
    return line


def _salient_fork_cancelled(event: dict) -> str:
    branches = ", ".join(str(b) for b in event.get("fork_branches") or [])
    return f"branches=[{branches}] reason={event.get('reason', '?')}"


def _salient_abort(event: dict) -> str:
    return (
        f"cause={_short(event.get('cause', '?'))} "
        f"code={event.get('code', '?')}"
    )


def _salient_run_end(event: dict) -> str:
    status = event.get("status", "?")
    if "error" in event:
        return (
            f"status={status} code={event.get('code', '?')} "
            f"error={_short(event['error'])}"
        )
    return f"status={status}"


def _salient_fields(event: dict) -> str:
    """Generic rendering for kinds the viewer does not know."""
    rest = {
        key: value
        for key, value in event.items()
        if key not in ("seq", "ts", "kind")
    }
    return _short(json.dumps(rest, default=str), limit=80)


_SALIENT = {
    "run_start": _salient_run_start,
    "prompt": _salient_prompt,
    "model_response": _salient_model_response,
    "tool_call": _salient_tool_call,
    "budget": _salient_budget,
    "validation_failure": _salient_validation_failure,
    "validation_note": _salient_validation_note,
    "retry": _salient_retry,
    "backend_error": _salient_backend_error,
    "gate": _salient_gate,
    "fork_cancelled": _salient_fork_cancelled,
    "abort": _salient_abort,
    "run_end": _salient_run_end,
}


# ----------------------------------------------------------------------
# summary helpers

def _spent_parts(spent: dict, caps: dict) -> list[str]:
    """Render spent/cap pairs per budget unit, in canonical unit order."""
    parts: list[str] = []
    for unit in ("tokens", "usd", "seconds"):
        if unit not in spent and unit not in caps:
            continue
        amount = spent.get(unit, 0)
        cap = caps.get(unit)
        if cap is None:
            parts.append(f"{unit}={_num(amount)}")
        else:
            parts.append(f"{unit}={_num(amount)}/{_num(cap)}")
    return parts


def _usage_lines(events: list[dict]) -> list[str]:
    """Total usage vs caps per agent, from the last budget event."""
    latest: dict[str, dict] = {}
    for event in events:
        if event.get("kind") == "budget":
            latest[str(event.get("agent", "?"))] = event
    if not latest:
        return ["usage: (no budget records)"]
    lines: list[str] = []
    for agent in sorted(latest):
        event = latest[agent]
        parts = _spent_parts(event.get("spent") or {}, event.get("caps") or {})
        detail = ", ".join(parts) if parts else "(no usage recorded)"
        lines.append(f"usage: {agent} {detail}")
    return lines


def _gate_lines(events: list[dict]) -> list[str]:
    """Every gate decision, in journal order."""
    gates = [e for e in events if e.get("kind") == "gate"]
    if not gates:
        return ["gates: (none)"]
    lines: list[str] = []
    for event in gates:
        line = f"gate: {event.get('gate', '?')} {event.get('decision', '?')}"
        if "mode" in event:
            line += f" (mode {event['mode']})"
        lines.append(line)
    return lines


def _seq_monotonic(events: list[dict]) -> bool:
    last: int | None = None
    for event in events:
        seq = event["seq"]
        if last is not None and seq <= last:
            return False
        last = seq
    return True


def _num(value: object) -> str:
    """Render a number compactly: floats lose trailing zeros."""
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def _short(value: object, limit: int = _PREVIEW_LIMIT) -> str:
    """Flatten and truncate any value for one-line display."""
    if not isinstance(value, str):
        value = json.dumps(value, default=str)
    text = " ".join(str(value).split())
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text
