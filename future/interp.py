"""Tree-walking interpreter for FUTURE workflows (SPEC.md §6).

Fail-closed by construction: budgets are checked before every model call
(estimate high, abort early), grants are re-verified before every tool
call, unresolvable references are hard errors, and every event lands in
the journal. Exit-code mapping lives with the caller (cli.py).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable

from future import nodes
from future import tools as toolreg
from future.backend import Backend, BackendError, Usage
from future.strings import scan_interpolations


class WorkflowFailure(Exception):
    """A step failed after retries, or a hard runtime error — exit 1."""


class RunAbort(Exception):
    """Fail-closed abort: budget exceeded or timeout — exit 3."""

    def __init__(self, cause: str) -> None:
        super().__init__(cause)
        self.cause = cause


class GateDenied(Exception):
    """A human gate denied the run — exit 4."""


class ValidationError(Exception):
    """Invalid run inputs (missing/undeclared/type mismatch) — exit 2."""


class _Retryable(Exception):
    """An attempt failure that retry policy may recover from."""


class _ForkCancelled(Exception):
    """A concurrent fork branch stopped because a sibling failed."""


_RETRY_BASE_SECONDS = 0.05
_RETRY_CAP_SECONDS = 2.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def type_ok(value: object, type_name: str) -> bool:
    """Runtime type predicate for the five FUTURE types (SPEC.md §3.2)."""
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "bool":
        return isinstance(value, bool)
    if type_name == "list":
        return isinstance(value, list)
    if type_name == "map":
        return isinstance(value, dict)
    return False


def _stringify(value: object) -> str:
    """Render an interpolated value: scalars plainly, containers as JSON."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return json.dumps(value)
    return json.dumps(value, default=str)


def _compare(left: object, op: str, right: object) -> bool:
    """Strict comparison: ordering only within numbers or strings."""
    if op == "==":
        return bool(left == right)
    if op == "!=":
        return bool(left != right)
    numeric = (
        isinstance(left, (int, float))
        and not isinstance(left, bool)
        and isinstance(right, (int, float))
        and not isinstance(right, bool)
    )
    textual = isinstance(left, str) and isinstance(right, str)
    if not (numeric or textual):
        raise WorkflowFailure(f"cannot compare {left!r} {op} {right!r}")
    if op == "<":
        return bool(left < right)
    if op == ">":
        return bool(left > right)
    if op == "<=":
        return bool(left <= right)
    return bool(left >= right)


@dataclass
class Journal:
    """Append-only JSONL audit journal (SPEC.md §6)."""

    path: str | None = None
    events: list[dict] = field(default_factory=list)
    _seq: int = field(default=0, init=False, repr=False)

    def emit(self, kind: str, **fields: object) -> None:
        """Record one event; seq and UTC timestamp are automatic."""
        self._seq += 1
        record = {"seq": self._seq, "ts": _utc_now(), "kind": kind}
        record.update(fields)
        self.events.append(record)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")

    def extend(self, records: list[dict]) -> None:
        """Replay buffered events (branch journals) in order.

        Seq numbers are reassigned on this journal so the audit trail stays
        monotonic; timestamps are the originals — they record when each
        event actually happened, which is the honest audit.
        """
        for record in records:
            self._seq += 1
            entry = dict(record)
            entry["seq"] = self._seq
            self.events.append(entry)
            if self.path is not None:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(entry, default=str) + "\n")


GateApprover = Callable[[str], bool]


@dataclass
class RunConfig:
    """Runtime knobs; every default is the safest possible choice."""

    seed: int = 42
    run_dir: str = "."
    gate_approver: GateApprover | None = None  # None = deny (fail-closed)
    gate_mode: str = "deny"  # "deny" | "interactive" | "auto"
    concurrent_forks: bool = False  # sequential is the deterministic default


class Interpreter:
    """Executes one workflow from a statically checked program."""

    def __init__(
        self,
        program: nodes.Program,
        backend: Backend,
        journal: Journal,
        config: RunConfig,
        backends: dict[str, Backend] | None = None,
    ) -> None:
        self._agents: dict[str, nodes.AgentDecl] = {}
        self._schemas: dict[str, nodes.SchemaDecl] = {}
        self._workflows: dict[str, nodes.WorkflowDecl] = {}
        for decl in program.declarations:
            if isinstance(decl, nodes.AgentDecl):
                self._agents[decl.name] = decl
            elif isinstance(decl, nodes.SchemaDecl):
                self._schemas[decl.name] = decl
            else:
                self._workflows[decl.name] = decl
        self._backend = backend
        self._backends: dict[str, Backend] = backends or {}
        self._journal = journal
        self._cfg = config
        self._tools = toolreg.MockTools(config.run_dir)
        self._context: dict[str, object] = {}
        self._spent: dict[str, dict[str, float]] = {}
        self._positions: dict[str, int] = {}
        # concurrency state (no-ops on the sequential default path)
        self._tls = threading.local()
        self._budget_lock = threading.Lock()
        self._reserved: dict[str, dict[str, float]] = {}

    def _active_journal(self) -> Journal:
        """The journal this thread's events belong to (branch buffer or main)."""
        local = getattr(self._tls, "journal", None)
        return local if local is not None else self._journal

    def _check_cancelled(self) -> None:
        """Stop this branch at the next seam if a sibling failed (v0.2)."""
        cancel = getattr(self._tls, "cancel", None)
        if cancel is not None and cancel.is_set():
            raise _ForkCancelled("fork cancelled: sibling branch failed")

    def _tool_gate(self) -> None:
        """Declaration-order turnstile for tool side effects (v0.2 forks).

        Branch i's tool calls wait for branch i-1's step to finish, so tool
        results match a sequential run exactly; the model-call seam — the
        slow part — still runs in parallel.
        """
        gate = getattr(self._tls, "tool_gate", None)
        if gate is not None:
            gate()

    def _backend_for(self, agent: nodes.AgentDecl) -> Backend:
        """Pick the backend wired for the agent's model (fail closed)."""
        if self._backends:
            backend = self._backends.get(agent.model.name)
            if backend is None:
                raise WorkflowFailure(
                    f"no backend wired for model {agent.model.name!r} "
                    f"(agent {agent.name!r})"
                )
            return backend
        return self._backend

    # ------------------------------------------------------------------
    # entry point

    def run(self, workflow_name: str | None, inputs: dict) -> object:
        """Run a workflow with the given inputs; returns the output value."""
        wf = self._resolve_workflow(workflow_name)
        self._validate_inputs(wf, inputs)
        self._context = dict(inputs)
        self._journal.emit(
            "run_start",
            workflow=wf.name,
            seed=self._cfg.seed,
            inputs=inputs,
            gate_mode=self._cfg.gate_mode,
            forks="concurrent" if self._cfg.concurrent_forks else "sequential",
        )
        try:
            self._run_items(wf)
            result = self._eval_outputs(wf)
        except WorkflowFailure as exc:
            self._fail(exc, 1)
            raise
        except RunAbort as exc:
            self._fail(exc, 3)
            raise
        except GateDenied as exc:
            self._fail(exc, 4)
            raise
        self._journal.emit("run_end", status="ok", output=result)
        return result

    def _fail(self, exc: Exception, code: int) -> None:
        self._journal.emit("abort", cause=str(exc), code=code)
        self._journal.emit(
            "run_end", status="failed", error=str(exc), code=code
        )

    def _resolve_workflow(self, name: str | None) -> nodes.WorkflowDecl:
        if name is not None:
            wf = self._workflows.get(name)
            if wf is None:
                raise ValidationError(f"no workflow named {name!r}")
            return wf
        if len(self._workflows) == 1:
            return next(iter(self._workflows.values()))
        if not self._workflows:
            raise ValidationError("program declares no workflow")
        known = ", ".join(sorted(self._workflows))
        raise ValidationError(f"multiple workflows; pick one of: {known}")

    def _validate_inputs(self, wf: nodes.WorkflowDecl, inputs: dict) -> None:
        for inp in wf.inputs:
            if inp.name not in inputs:
                raise ValidationError(
                    f"missing input {inp.name!r} ({inp.type_name})"
                )
            if not type_ok(inputs[inp.name], inp.type_name):
                raise ValidationError(
                    f"input {inp.name!r} expects {inp.type_name}, got "
                    f"{type(inputs[inp.name]).__name__}"
                )
        declared = {inp.name for inp in wf.inputs}
        for name in inputs:
            if name not in declared:
                raise ValidationError(
                    f"undeclared input {name!r} (deny-by-default)"
                )

    # ------------------------------------------------------------------
    # scheduler: declaration order, deferring steps until requires are done

    def _run_items(self, wf: nodes.WorkflowDecl) -> None:
        scheduled: list[tuple] = []
        outputs: list[nodes.OutputDecl] = []
        pos = 0
        for item in wf.items:
            if isinstance(item, nodes.OutputDecl):
                outputs.append(item)
            elif isinstance(item, nodes.StepDecl):
                scheduled.append(("step", item, pos, None))
                self._positions[item.name] = pos
                pos += 1
            elif isinstance(item, nodes.GateDecl):
                scheduled.append(("gate", item, pos, None))
                pos += 1
            else:  # ForkDecl
                fork_pos = pos
                for branch in item.branches:
                    self._positions[branch.name] = pos
                    pos += 1
                scheduled.append(("fork", item, fork_pos, None))
        remaining = list(scheduled)
        done: set[str] = set()
        while remaining:
            index = next(
                (i for i, entry in enumerate(remaining) if self._ready(entry, done)),
                None,
            )
            if index is None:
                raise WorkflowFailure(
                    "scheduler deadlock (static checks should prevent this)"
                )
            kind, item, entry_pos, _ = remaining.pop(index)
            if kind == "step":
                self._run_step(item)
                done.add(item.name)
            elif kind == "gate":
                self._run_gate(item)
            else:  # fork
                if self._cfg.concurrent_forks:
                    self._run_fork_concurrent(item)
                else:
                    self._run_fork(item)
                done.update(branch.name for branch in item.branches)

    def _ready(self, entry: tuple, done: set[str]) -> bool:
        kind, item, entry_pos, _ = entry
        if kind == "step":
            return all(req in done for req in item.requires)
        # gates and forks are barriers over the value-producing items before them
        return self._earlier_done(entry_pos, done)

    def _earlier_done(self, pos: int, done: set[str]) -> bool:
        for name, other in self._positions.items():
            if other < pos and name not in done:
                return False
        return True

    # ------------------------------------------------------------------
    # gates (SPEC.md §3.5)

    def _run_gate(self, gate: nodes.GateDecl) -> None:
        if gate.condition is not None:
            fire = bool(self._eval_expr(gate.condition))
        else:
            fire = True
        if not fire:
            self._journal.emit(
                "gate", gate=gate.name, conditional=True, decision="skipped"
            )
            return
        approver = self._cfg.gate_approver
        approved = bool(approver(gate.name)) if approver is not None else False
        decision = "approved" if approved else "denied"
        self._journal.emit(
            "gate",
            gate=gate.name,
            conditional=gate.condition is not None,
            decision=decision,
            mode=self._cfg.gate_mode,
        )
        if not approved:
            raise GateDenied(f"gate {gate.name!r} denied")

    # ------------------------------------------------------------------
    # forks (SPEC.md §3.4)

    def _run_fork(self, fork: nodes.ForkDecl) -> None:
        for index, branch in enumerate(fork.branches):
            try:
                self._run_step(branch.step)
            except (WorkflowFailure, RunAbort):
                cancelled = [b.name for b in fork.branches[index + 1 :]]
                if cancelled:
                    self._journal.emit(
                        "fork_cancelled",
                        fork_branches=cancelled,
                        reason="sibling branch failed",
                    )
                raise

    def _run_fork_concurrent(self, fork: nodes.ForkDecl) -> None:
        """Opt-in concurrent branches (v0.2); the journal stays sequential.

        Each branch runs on its own thread against a private buffered
        journal. At the barrier: budget totals are reconciled in
        declaration order, buffers flush into the main journal in
        declaration order, and the first failure (lowest branch index)
        cancels its siblings and fails the workflow.
        """
        cancel = threading.Event()
        tools_done = [threading.Event() for _ in fork.branches]
        results: list[tuple[str, Exception | None] | None] = [None] * len(
            fork.branches
        )
        buffers: list[Journal | None] = [None] * len(fork.branches)
        pre_fork = {agent: dict(units) for agent, units in self._spent.items()}

        def runner(index: int, branch: nodes.BranchDecl) -> None:
            buffer = Journal()
            buffers[index] = buffer
            self._tls.journal = buffer
            self._tls.cancel = cancel
            self._tls.tool_gate = self._make_tool_gate(index, tools_done, cancel)
            try:
                self._run_step(branch.step)
                results[index] = ("ok", None)
            except _ForkCancelled:
                results[index] = ("cancelled", None)
            except (WorkflowFailure, RunAbort, GateDenied) as exc:
                cancel.set()
                results[index] = ("failed", exc)
            except Exception as exc:  # fail closed: nothing is swallowed
                cancel.set()
                results[index] = (
                    "failed",
                    WorkflowFailure(f"branch {branch.name!r}: {exc}"),
                )
            finally:
                self._tls.journal = None
                self._tls.cancel = None
                self._tls.tool_gate = None
                tools_done[index].set()

        threads = [
            threading.Thread(target=runner, args=(i, b), name=f"fork-{b.name}")
            for i, b in enumerate(fork.branches)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        for index, result in enumerate(results):
            if result is None:  # a thread died without reporting — fail closed
                results[index] = (
                    "failed",
                    WorkflowFailure(
                        f"branch {fork.branches[index].name!r} reported no result"
                    ),
                )

        # deterministic budget totals: replay actual usage in declaration order
        running = {agent: dict(units) for agent, units in pre_fork.items()}
        for buffer in buffers:
            for event in buffer.events:
                if event["kind"] != "budget":
                    continue
                units = running.setdefault(event["agent"], {})
                usage = event["usage"]
                units["tokens"] = (
                    units.get("tokens", 0.0)
                    + usage["prompt_tokens"]
                    + usage["response_tokens"]
                )
                units["usd"] = units.get("usd", 0.0) + usage["usd"]
                units["seconds"] = units.get("seconds", 0.0) + usage["seconds"]
                event["spent"] = dict(units)
        self._spent = running

        for buffer in buffers:
            self._journal.extend(buffer.events)

        failed = [
            (index, result[1])
            for index, result in enumerate(results)
            if result is not None and result[0] == "failed"
        ]
        if failed:
            _index, exc = min(failed, key=lambda pair: pair[0])
            cancelled = [
                branch.name
                for index, branch in enumerate(fork.branches)
                if results[index] is not None and results[index][0] == "cancelled"
            ]
            if cancelled:
                self._journal.emit(
                    "fork_cancelled",
                    fork_branches=cancelled,
                    reason="sibling branch failed",
                )
            raise exc

    def _make_tool_gate(
        self,
        index: int,
        tools_done: list[threading.Event],
        cancel: threading.Event,
    ) -> Callable[[], None]:
        """Build branch i's turnstile: its tools wait for branch i-1's step."""
        state = {"entered": False}

        def gate() -> None:
            if state["entered"]:
                return
            state["entered"] = True
            if index > 0:
                previous = tools_done[index - 1]
                while not previous.wait(0.05):
                    if cancel.is_set():
                        raise _ForkCancelled("fork cancelled: sibling failed")
            self._check_cancelled()

        return gate

    # ------------------------------------------------------------------
    # steps (SPEC.md §3.3)

    def _run_step(self, step: nodes.StepDecl) -> None:
        agent = self._agents.get(step.agent or "")
        if agent is None:
            raise WorkflowFailure(f"step {step.name!r} has no agent")
        grants = {grant.tool: grant.scope for grant in agent.grants}
        granted = tuple(grants.items())
        schema = self._schemas.get(step.validate) if step.validate else None
        prompt = self._interpolate(step.prompt or "")
        self._active_journal().emit(
            "prompt", step=step.name, agent=agent.name, prompt=prompt
        )
        retry = self._effective_retry(step, agent)
        max_attempts = retry.count + 1
        timeout_seconds = step.timeout.seconds if step.timeout is not None else None
        deadline = (
            None if timeout_seconds is None else time.monotonic() + timeout_seconds
        )
        attempt = 0
        while True:
            self._check_cancelled()
            attempt += 1
            try:
                response = self._attempt(
                    step, agent, grants, granted, schema, prompt,
                    deadline, timeout_seconds,
                )
                break
            except _Retryable as exc:
                self._retry_or_fail(step, retry, attempt, max_attempts, exc)
            except BackendError as exc:
                self._journal.emit(
                    "backend_error",
                    step=step.name,
                    attempt=attempt,
                    error=str(exc),
                    retryable=exc.retryable,
                )
                if not exc.retryable:
                    raise WorkflowFailure(
                        f"step {step.name!r} failed: {exc}"
                    ) from exc
                self._retry_or_fail(step, retry, attempt, max_attempts, exc)
        if step.yields is not None:
            self._store_yield(step, response)

    def _retry_or_fail(
        self,
        step: nodes.StepDecl,
        retry: nodes.RetrySpec,
        attempt: int,
        max_attempts: int,
        exc: Exception,
    ) -> None:
        """Retry with backoff, or convert the failure into WorkflowFailure."""
        if attempt >= max_attempts:
            raise WorkflowFailure(
                f"step {step.name!r} failed after {attempt} "
                f"attempt(s): {exc}"
            ) from exc
        delay = self._backoff_delay(retry.backoff, attempt)
        self._check_cancelled()
        self._active_journal().emit(
            "retry", step=step.name, attempt=attempt, delay_seconds=delay
        )
        time.sleep(delay)

    def _attempt(
        self,
        step: nodes.StepDecl,
        agent: nodes.AgentDecl,
        grants: dict[str, str],
        granted: tuple[tuple[str, str], ...],
        schema: nodes.SchemaDecl | None,
        prompt: str,
        deadline: float | None,
        timeout_seconds: float | None,
    ) -> object:
        yields_type = step.yields.type_name if step.yields is not None else None
        backend = self._backend_for(agent)
        estimate = backend.estimate_usage(
            agent.name, agent.system, prompt, yields_type, schema, granted
        )
        self._budget_check(agent, estimate)
        reconciled = False
        try:
            turn = backend.respond(
                agent.name, agent.system, prompt, yields_type, schema, granted
            )
            self._active_journal().emit(
                "model_response",
                step=step.name,
                response=turn.response,
                usage=asdict(turn.usage),
            )
            self._check_cancelled()
            if deadline is not None and time.monotonic() > deadline:
                raise RunAbort(
                    f"timeout: step {step.name!r} exceeded {timeout_seconds} seconds"
                )
            for call in turn.tool_calls:
                self._run_tool_call(step, agent, grants, call)
            totals = self._budget_spend(agent, turn.usage, estimate)
            reconciled = True
            caps = {cap.unit: cap.amount for cap in agent.budgets}
            self._active_journal().emit(
                "budget",
                step=step.name,
                agent=agent.name,
                usage=asdict(turn.usage),
                spent=totals,
                caps=caps,
            )
            if step.yields is not None and not type_ok(turn.response, yields_type):
                self._active_journal().emit(
                    "validation_failure",
                    step=step.name,
                    errors=[
                        f"expected {yields_type}, got {type(turn.response).__name__}"
                    ],
                )
                raise _Retryable(
                    f"response is {type(turn.response).__name__}, "
                    f"expected {yields_type}"
                )
            if schema is not None:
                self._check_schema(step, schema, turn.response)
            return turn.response
        finally:
            if not reconciled:
                self._budget_release(agent, estimate)

    def _run_tool_call(
        self,
        step: nodes.StepDecl,
        agent: nodes.AgentDecl,
        grants: dict[str, str],
        call,
    ) -> None:
        spec = toolreg.spec_for(call.tool)
        granted = spec is not None and grants.get(call.tool) == spec.tool_class
        if not granted:
            self._active_journal().emit(
                "tool_call",
                step=step.name,
                tool=call.tool,
                args=call.args,
                granted=False,
                result=None,
            )
            raise WorkflowFailure(
                f"agent {agent.name!r} attempted ungranted tool "
                f"{call.tool!r} in step {step.name!r}"
            )
        self._tool_gate()
        try:
            result = self._tools.execute(call.tool, call.args)
        except toolreg.ToolError as exc:
            self._active_journal().emit(
                "tool_call",
                step=step.name,
                tool=call.tool,
                args=call.args,
                granted=True,
                error=str(exc),
            )
            raise _Retryable(f"tool {call.tool!r} failed: {exc}") from exc
        self._active_journal().emit(
            "tool_call",
            step=step.name,
            tool=call.tool,
            args=call.args,
            granted=True,
            result=result,
        )

    # -- budgets (SPEC.md §3.1, §6) -----------------------------------------

    def _budget_check(self, agent: nodes.AgentDecl, estimate: Usage) -> None:
        """Fail-closed pre-call check; the estimate is reserved until spent.

        Under concurrent forks the reservation is what keeps parallel
        branches sharing an agent from collectively overshooting a cap:
        every check counts the in-flight sibling estimates too.
        """
        with self._budget_lock:
            spent = self._spent.setdefault(agent.name, {})
            reserved = self._reserved.setdefault(agent.name, {})
            for cap in agent.budgets:
                projected = (
                    spent.get(cap.unit, 0.0)
                    + reserved.get(cap.unit, 0.0)
                    + estimate.for_unit(cap.unit)
                )
                if projected > cap.amount + 1e-9:
                    raise RunAbort(
                        f"budget exceeded: agent {agent.name!r} {cap.unit} "
                        f"projected {round(projected, 6)} > cap {cap.amount}"
                    )
            for unit in ("tokens", "usd", "seconds"):
                amount = estimate.for_unit(unit)
                if amount:
                    reserved[unit] = reserved.get(unit, 0.0) + amount

    def _budget_spend(
        self, agent: nodes.AgentDecl, usage: Usage, estimate: Usage
    ) -> dict[str, float]:
        """Record actual usage and release the reservation; returns totals."""
        with self._budget_lock:
            self._release_locked(agent, estimate)
            spent = self._spent.setdefault(agent.name, {})
            for unit in ("tokens", "usd", "seconds"):
                amount = usage.for_unit(unit)
                if amount:
                    spent[unit] = spent.get(unit, 0.0) + amount
            return dict(spent)

    def _budget_release(self, agent: nodes.AgentDecl, estimate: Usage) -> None:
        """Drop the reservation of an attempt that never spent (fail-closed)."""
        with self._budget_lock:
            self._release_locked(agent, estimate)

    def _release_locked(self, agent: nodes.AgentDecl, estimate: Usage) -> None:
        reserved = self._reserved.setdefault(agent.name, {})
        for unit in ("tokens", "usd", "seconds"):
            amount = estimate.for_unit(unit)
            if amount:
                reserved[unit] = reserved.get(unit, 0.0) - amount

    # -- validation (SPEC.md §3.6) --------------------------------------------

    def _check_schema(
        self, step: nodes.StepDecl, schema: nodes.SchemaDecl, response: object
    ) -> None:
        if not isinstance(response, dict):
            raise _Retryable(
                f"validate {schema.name!r} requires a map response"
            )
        errors: list[str] = []
        for spec in schema.fields:
            if spec.name not in response:
                errors.append(f"missing field {spec.name!r}")
            elif not type_ok(response[spec.name], spec.type_name):
                errors.append(
                    f"field {spec.name!r} expects {spec.type_name}, got "
                    f"{type(response[spec.name]).__name__}"
                )
        if errors:
            self._active_journal().emit(
                "validation_failure",
                step=step.name,
                schema=schema.name,
                errors=errors,
            )
            raise _Retryable(
                f"schema {schema.name!r} violation: {'; '.join(errors)}"
            )
        declared = {spec.name for spec in schema.fields}
        extras = sorted(set(response) - declared)
        if extras:
            self._active_journal().emit(
                "validation_note",
                step=step.name,
                schema=schema.name,
                extra_fields=extras,
            )

    # -- yields addressing (SPEC.md §3.3) ----------------------------------------

    def _store_yield(self, step: nodes.StepDecl, response: object) -> None:
        if step.yields is None:
            return
        if step.yields.type_name == "map":
            self._context[step.name] = response
        else:
            self._context[step.name] = {step.yields.name: response}

    # -- expressions and interpolation (SPEC.md §4, §5) ----------------------------

    def _interpolate(self, text: str) -> str:
        refs, bad = scan_interpolations(text)
        if bad:
            raise WorkflowFailure(
                f"malformed interpolation {bad[0]!r} (run the checker first)"
            )
        if not refs:
            return text
        pieces: list[str] = []
        pos = 0
        for ref in refs:  # single pass: values are never re-interpolated
            token = "{" + ref + "}"
            start = text.find(token, pos)
            pieces.append(text[pos:start])
            pieces.append(_stringify(self._resolve(ref.split("."))))
            pos = start + len(token)
        pieces.append(text[pos:])
        return "".join(pieces)

    def _resolve(self, parts: list[str]) -> object:
        head = parts[0]
        if head not in self._context:
            raise WorkflowFailure(f"unknown reference {head!r}")
        current = self._context[head]
        for part in parts[1:]:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                raise WorkflowFailure(
                    f"cannot resolve {'.'.join(parts)!r}: {part!r} not found"
                )
        return current

    def _eval_expr(self, expr: nodes.Expr) -> object:
        if isinstance(expr, nodes.Literal):
            return expr.value
        if isinstance(expr, nodes.Reference):
            return self._resolve(list(expr.parts))
        if isinstance(expr, nodes.Comparison):
            left = self._eval_expr(expr.left)
            right = self._eval_expr(expr.right)
            return _compare(left, expr.op, right)
        raise WorkflowFailure(f"unknown expression node {type(expr).__name__}")

    def _eval_outputs(self, wf: nodes.WorkflowDecl) -> object:
        result = None
        for item in wf.items:
            if isinstance(item, nodes.OutputDecl):
                result = self._eval_expr(item.expr)
        return result

    # -- retry policy (SPEC.md §3.3) -----------------------------------------------

    @staticmethod
    def _effective_retry(
        step: nodes.StepDecl, agent: nodes.AgentDecl
    ) -> nodes.RetrySpec:
        if step.retry is not None:
            return step.retry
        if agent.retries is not None:
            return nodes.RetrySpec(count=agent.retries, backoff=None)
        return nodes.RetrySpec(count=0, backoff=None)

    @staticmethod
    def _backoff_delay(mode: str | None, attempt: int) -> float:
        if mode == "exponential":
            delay = _RETRY_BASE_SECONDS * (2 ** (attempt - 1))
        else:
            delay = _RETRY_BASE_SECONDS * attempt
        return round(min(delay, _RETRY_CAP_SECONDS), 3)
