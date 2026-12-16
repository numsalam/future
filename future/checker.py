"""Static checker for FUTURE programs (SPEC.md §9).

Collects every diagnostic in one pass — a run surfaces all issues, not
just the first (audit-first philosophy). Diagnostics carry a severity:
errors block execution; warnings (unused yields, unused inputs, dead
branches) are advisory and never block by default. Programs are checked
against the built-in tool registry; the runtime re-checks grants before
every tool call as defense in depth.

Addressing rules (SPEC.md §3.3, §5): a step's response is addressable as
stepName.yieldName for scalar/list yields, and as stepName.field for map
yields (maps are stored directly; traversal continues through nested
maps, with unknown keys as hard runtime errors).
"""

from __future__ import annotations

from dataclasses import dataclass

from future import backend
from future import nodes
from future import tools as toolreg
from future.strings import scan_interpolations


@dataclass(frozen=True)
class Diagnostic:
    """One static-check finding: position, message, and severity."""

    message: str
    line: int
    col: int
    severity: str = "error"

    def __str__(self) -> str:
        return f"line {self.line}, col {self.col}: {self.message}"


class CheckError(Exception):
    """Raised by require_clean when a program has errors (warnings pass)."""

    def __init__(self, diagnostics: list[Diagnostic]) -> None:
        joined = "\n".join(str(d) for d in diagnostics)
        super().__init__(f"{len(diagnostics)} static error(s):\n{joined}")
        self.diagnostics = diagnostics


def check_program(program: nodes.Program) -> list[Diagnostic]:
    """Return all diagnostics — errors first, then warnings (empty = clean)."""
    checker = _Checker(program)
    checker.run()
    return checker.diagnostics


def require_clean(program: nodes.Program) -> None:
    """Raise CheckError listing every error; warnings pass silently."""
    diagnostics = check_program(program)
    errors = [d for d in diagnostics if d.severity == "error"]
    if errors:
        raise CheckError(errors)


@dataclass
class _WorkflowCtx:
    """Flat view of one workflow for positional reference checks."""

    inputs: dict[str, nodes.InputDecl]
    yields: dict[str, nodes.YieldSpec | None]  # step/branch → yields (None = none)
    position: dict[str, int]  # steps, branches, gates → flattened position


class _Checker:
    """Collects diagnostics; never raises for program errors."""

    def __init__(self, program: nodes.Program) -> None:
        self.diagnostics: list[Diagnostic] = []
        self._program = program
        self._agents: dict[str, nodes.AgentDecl] = {}
        self._schemas: dict[str, nodes.SchemaDecl] = {}
        self._workflows: list[nodes.WorkflowDecl] = []

    def _err(self, message: str, line: int, col: int) -> None:
        self.diagnostics.append(Diagnostic(message, line, col))

    def _warn(self, message: str, line: int, col: int) -> None:
        self.diagnostics.append(
            Diagnostic(message, line, col, severity="warning")
        )

    def run(self) -> None:
        self._collect_top_level()
        for agent in self._agents.values():
            self._check_agent(agent)
        for workflow in self._workflows:
            self._check_workflow(workflow)
        for workflow in self._workflows:
            self._check_warnings(workflow)

    # -- top level -----------------------------------------------------------

    def _collect_top_level(self) -> None:
        seen: dict[str, nodes.Declaration] = {}
        for decl in self._program.declarations:
            if decl.name in seen:
                self._err(
                    f"duplicate declaration {decl.name!r}", decl.line, decl.col
                )
                continue
            seen[decl.name] = decl
            if isinstance(decl, nodes.AgentDecl):
                self._agents[decl.name] = decl
            elif isinstance(decl, nodes.SchemaDecl):
                self._schemas[decl.name] = decl
            else:
                self._workflows.append(decl)

    # -- agents (SPEC §9 checks 2, 3, 8) --------------------------------------

    def _check_agent(self, agent: nodes.AgentDecl) -> None:
        if agent.model.name not in backend.KNOWN_MODELS:
            self._err(
                f"agent {agent.name!r} has unknown model {agent.model.name!r} "
                f"(known models: {', '.join(backend.KNOWN_MODELS)})",
                agent.line,
                agent.col,
            )
        for grant in agent.grants:
            spec = toolreg.spec_for(grant.tool)
            if spec is None:
                self._err(
                    f"unknown tool {grant.tool!r} in grants of agent "
                    f"{agent.name!r}",
                    grant.line,
                    grant.col,
                )
                continue
            if grant.scope != spec.tool_class:
                self._err(
                    f"agent {agent.name!r} grants {grant.scope!r} on "
                    f"{grant.tool!r}, a {spec.tool_class}-class tool",
                    grant.line,
                    grant.col,
                )
        for budget in agent.budgets:
            if budget.amount < 0:
                self._err(
                    f"negative budget in agent {agent.name!r}",
                    budget.line,
                    budget.col,
                )
        if agent.retries is not None and agent.retries < 0:
            self._err(
                f"negative retries in agent {agent.name!r}",
                agent.line,
                agent.col,
            )

    # -- workflows -------------------------------------------------------------

    def _check_workflow(self, wf: nodes.WorkflowDecl) -> None:
        ctx = self._flatten(wf)
        self._check_steps_and_branches(wf, ctx)
        self._check_gates_and_outputs(wf, ctx)
        self._check_cycles(wf, ctx)

    def _flatten(self, wf: nodes.WorkflowDecl) -> _WorkflowCtx:
        ctx = _WorkflowCtx(inputs={}, yields={}, position={})
        names: dict[str, int] = {}
        for inp in wf.inputs:
            if inp.name in names or inp.name in ctx.inputs:
                self._err(f"duplicate name {inp.name!r}", inp.line, inp.col)
                continue
            names[inp.name] = -1
            ctx.inputs[inp.name] = inp
        pos = 0
        for item in wf.items:
            if isinstance(item, nodes.StepDecl):
                self._register(names, ctx, item.name, item.yields, pos, item.line,
                               item.col)
                pos += 1
            elif isinstance(item, nodes.GateDecl):
                if item.name in names:
                    self._err(
                        f"duplicate name {item.name!r}", item.line, item.col
                    )
                else:
                    names[item.name] = pos
                    ctx.position[item.name] = pos
                pos += 1
            elif isinstance(item, nodes.ForkDecl):
                for branch in item.branches:
                    self._register(names, ctx, branch.name, branch.step.yields,
                                   pos, branch.line, branch.col)
                    pos += 1
        return ctx

    def _register(
        self,
        names: dict[str, int],
        ctx: _WorkflowCtx,
        name: str,
        yields: nodes.YieldSpec | None,
        pos: int,
        line: int,
        col: int,
    ) -> None:
        if name in names:
            self._err(f"duplicate name {name!r}", line, col)
            return
        names[name] = pos
        ctx.position[name] = pos
        ctx.yields[name] = yields

    # -- steps and branches (SPEC §9 checks 1, 4, 5, 8) ------------------------

    def _check_steps_and_branches(
        self, wf: nodes.WorkflowDecl, ctx: _WorkflowCtx
    ) -> None:
        for item in wf.items:
            if isinstance(item, nodes.StepDecl):
                self._check_step_like(item, ctx, fork_pos=None)
            elif isinstance(item, nodes.ForkDecl):
                fork_pos = ctx.position[item.branches[0].name]
                for branch in item.branches:
                    self._check_step_like(branch.step, ctx, fork_pos=fork_pos)

    def _check_step_like(
        self, step: nodes.StepDecl, ctx: _WorkflowCtx, fork_pos: int | None
    ) -> None:
        where = f"step {step.name!r}"
        if step.agent is None:
            self._err(f"{where} has no agent", step.line, step.col)
        elif step.agent not in self._agents:
            self._err(
                f"{where} references unknown agent {step.agent!r}",
                step.line,
                step.col,
            )
        if step.validate is not None:
            if step.validate not in self._schemas:
                self._err(
                    f"{where} references unknown schema {step.validate!r}",
                    step.line,
                    step.col,
                )
            elif step.yields is None or step.yields.type_name != "map":
                self._err(
                    f"{where} uses validate {step.validate!r} but does not "
                    "yields (map)",
                    step.line,
                    step.col,
                )
        if step.retry is not None and step.retry.count < 0:
            self._err(f"{where} has a negative retry count", step.line, step.col)
        if step.timeout is not None and step.timeout.seconds <= 0:
            self._err(f"{where} has a non-positive timeout", step.line, step.col)
        self._check_requires(step, ctx, fork_pos)
        self._check_prompt(step, ctx, fork_pos)

    def _check_requires(
        self, step: nodes.StepDecl, ctx: _WorkflowCtx, fork_pos: int | None
    ) -> None:
        for req in step.requires:
            if req not in ctx.yields:
                self._err(
                    f"step {step.name!r} requires unknown step or branch "
                    f"{req!r}",
                    step.line,
                    step.col,
                )
                continue
            if fork_pos is not None and ctx.position[req] >= fork_pos:
                self._err(
                    f"branch {step.name!r} requires {req!r} which is not "
                    "declared before the fork",
                    step.line,
                    step.col,
                )

    def _check_prompt(
        self, step: nodes.StepDecl, ctx: _WorkflowCtx, fork_pos: int | None
    ) -> None:
        if step.prompt is None:
            return
        refs, bad = scan_interpolations(step.prompt)
        for content in bad:
            self._err(
                f"malformed interpolation {content!r} in prompt of step "
                f"{step.name!r} (expected a reference like step.field)",
                step.line,
                step.col,
            )
        own_pos = ctx.position[step.name]
        for ref in refs:
            parts = ref.split(".")
            if fork_pos is None:
                allowed = (
                    lambda head, s=step, p=own_pos: _step_allowed(head, s, p, ctx)
                )
            else:
                allowed = (
                    lambda head, s=step, f=fork_pos: _branch_allowed(head, s, f, ctx)
                )
            self._check_reference(
                parts,
                ctx,
                f"prompt of step {step.name!r}",
                allowed,
                step.line,
                step.col,
            )

    # -- gates and outputs (SPEC §9 check 5) -------------------------------------

    def _check_gates_and_outputs(
        self, wf: nodes.WorkflowDecl, ctx: _WorkflowCtx
    ) -> None:
        for item in wf.items:
            if isinstance(item, nodes.GateDecl):
                if item.condition is None:
                    continue
                gate_pos = ctx.position[item.name]
                self._check_expr_refs(
                    item.condition,
                    ctx,
                    f"gate {item.name!r}",
                    lambda head: ctx.position.get(head, -1) < gate_pos,
                    item.line,
                    item.col,
                )
            elif isinstance(item, nodes.OutputDecl):
                self._check_expr_refs(
                    item.expr,
                    ctx,
                    "output",
                    lambda head: True,
                    item.line,
                    item.col,
                )

    def _check_expr_refs(
        self,
        expr: nodes.Expr,
        ctx: _WorkflowCtx,
        where: str,
        allowed,
        line: int,
        col: int,
    ) -> None:
        if isinstance(expr, nodes.Reference):
            self._check_reference(list(expr.parts), ctx, where, allowed, line, col)
        elif isinstance(expr, nodes.Comparison):
            self._check_expr_refs(expr.left, ctx, where, allowed, line, col)
            self._check_expr_refs(expr.right, ctx, where, allowed, line, col)

    # -- reference rules (SPEC §9 check 5) ----------------------------------------

    def _check_reference(
        self,
        parts: list[str],
        ctx: _WorkflowCtx,
        where: str,
        allowed,
        line: int,
        col: int,
    ) -> None:
        head = parts[0]
        if head in ctx.inputs:
            inp = ctx.inputs[head]
            if len(parts) == 1:
                return
            if inp.type_name == "map" and len(parts) == 2:
                return
            self._err(
                f"input {head!r} is {inp.type_name}; field access is invalid "
                f"in {where}",
                line,
                col,
            )
            return
        if head not in ctx.yields:
            self._err(f"unknown reference {head!r} in {where}", line, col)
            return
        if not allowed(head):
            hint = " (add it to requires)" if where.startswith("prompt") else ""
            self._err(
                f"{where} references {head!r} which is not available at that "
                f"point{hint}",
                line,
                col,
            )
            return
        spec = ctx.yields[head]
        if spec is None:
            self._err(
                f"step {head!r} yields nothing; it cannot be referenced in "
                f"{where}",
                line,
                col,
            )
            return
        if spec.type_name == "map":
            return  # field paths resolve at runtime
        if len(parts) == 2 and parts[1] == spec.name:
            return
        if len(parts) == 1:
            self._err(
                f"step {head!r} yields {spec.type_name}; reference it as "
                f"{head}.{spec.name} in {where}",
                line,
                col,
            )
            return
        self._err(
            f"step {head!r} yields {spec.name!r} ({spec.type_name}), not "
            f"{'.'.join(parts[1:])!r} in {where}",
            line,
            col,
        )

    # -- dependency cycles (SPEC §9 check 6) ---------------------------------------

    def _check_cycles(self, wf: nodes.WorkflowDecl, ctx: _WorkflowCtx) -> None:
        sources: dict[str, nodes.StepDecl] = {}
        for item in wf.items:
            if isinstance(item, nodes.StepDecl):
                sources[item.name] = item
            elif isinstance(item, nodes.ForkDecl):
                for branch in item.branches:
                    sources[branch.name] = branch.step
        edges: dict[str, list[tuple[str, int, int]]] = {
            name: [] for name in sources
        }
        for name, step in sources.items():
            for req in step.requires:
                if req in edges:
                    edges[name].append((req, step.line, step.col))
        state: dict[str, int] = {}  # 1 = on stack, 2 = done

        def visit(name: str, stack: list[str]) -> None:
            state[name] = 1
            for req, req_line, req_col in edges.get(name, ()):
                if state.get(req) == 1:
                    cycle = " -> ".join(stack + [req])
                    self._err(f"dependency cycle: {cycle}", req_line, req_col)
                elif state.get(req) is None:
                    visit(req, stack + [req])
            state[name] = 2

        for name in sources:
            if state.get(name) is None:
                visit(name, [name])

    # -- warnings (SPEC.md §9 advisory tier) -------------------------------------

    def _check_warnings(self, wf: nodes.WorkflowDecl) -> None:
        used = self._referenced_heads(wf)
        required = self._required_names(wf)
        for inp in wf.inputs:
            if inp.name not in used:
                self._warn(
                    f"unused input {inp.name!r} of workflow {wf.name!r} "
                    "(nothing references it in a prompt, gate, or output)",
                    inp.line,
                    inp.col,
                )
        for item in wf.items:
            if isinstance(item, nodes.StepDecl):
                self._warn_unused_yield(item, used, "step")
            elif isinstance(item, nodes.ForkDecl):
                for branch in item.branches:
                    self._warn_branch(branch, used, required)

    def _referenced_heads(self, wf: nodes.WorkflowDecl) -> set[str]:
        """Every name a prompt interpolation, gate, or output references."""
        heads: set[str] = set()
        for step in self._steps_of(wf):
            if step.prompt is None:
                continue
            refs, _bad = scan_interpolations(step.prompt)
            for ref in refs:
                heads.add(ref.split(".", 1)[0])
        for item in wf.items:
            if isinstance(item, nodes.GateDecl):
                if item.condition is not None:
                    self._collect_expr_heads(item.condition, heads)
            elif isinstance(item, nodes.OutputDecl):
                self._collect_expr_heads(item.expr, heads)
        return heads

    def _collect_expr_heads(self, expr: nodes.Expr, heads: set[str]) -> None:
        if isinstance(expr, nodes.Reference):
            heads.add(expr.parts[0])
        elif isinstance(expr, nodes.Comparison):
            self._collect_expr_heads(expr.left, heads)
            self._collect_expr_heads(expr.right, heads)

    def _steps_of(self, wf: nodes.WorkflowDecl):
        """Every step in the workflow, fork branches included."""
        for item in wf.items:
            if isinstance(item, nodes.StepDecl):
                yield item
            elif isinstance(item, nodes.ForkDecl):
                for branch in item.branches:
                    yield branch.step

    def _required_names(self, wf: nodes.WorkflowDecl) -> set[str]:
        """Every name that appears in some step's or branch's requires."""
        names: set[str] = set()
        for step in self._steps_of(wf):
            names.update(step.requires)
        return names

    def _warn_unused_yield(
        self, step: nodes.StepDecl, used: set[str], kind: str
    ) -> None:
        if step.yields is None or step.name in used:
            return
        self._warn(
            f"unused yield {step.yields.name!r} of {kind} {step.name!r} "
            "(nothing references it in a prompt, gate, or output)",
            step.line,
            step.col,
        )

    def _warn_branch(
        self, branch: nodes.BranchDecl, used: set[str], required: set[str]
    ) -> None:
        step = branch.step
        if step.yields is None or branch.name in used:
            return
        if branch.name in required:
            self._warn_unused_yield(step, used, "branch")
            return
        self._warn(
            f"dead branch {branch.name!r} (nothing requires or references "
            f"its yield {step.yields.name!r})",
            branch.line,
            branch.col,
        )


def _step_allowed(head: str, step: nodes.StepDecl, own_pos: int,
                  ctx: _WorkflowCtx) -> bool:
    """Prompt refs: earlier-declared steps, or names in requires."""
    return ctx.position.get(head, -1) < own_pos or head in step.requires


def _branch_allowed(head: str, step: nodes.StepDecl, fork_pos: int,
                    ctx: _WorkflowCtx) -> bool:
    """Branch prompt refs: steps/branches declared before the fork."""
    return ctx.position.get(head, -1) < fork_pos or head in step.requires
