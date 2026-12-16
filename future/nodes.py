"""AST node definitions for the FUTURE agent orchestration language.

Frozen dataclasses only — nodes carry source positions (line, col) so every
later stage (static checker, interpreter, journal) can point at exact source
locations. Per SPEC.md §9, semantic checks live in the static checker, not
here; these nodes represent pure syntax.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelRef:
    """A model reference: bare identifier (built-in) or quoted string (real backend)."""

    name: str
    literal_string: bool


@dataclass(frozen=True)
class Grant:
    """A tool grant with its scope; scope defaults to read (SPEC.md §3.1)."""

    tool: str
    scope: str
    line: int
    col: int


@dataclass(frozen=True)
class Budget:
    """A per-execution cap: amount paired with a unit (tokens/usd/seconds)."""

    amount: int | float
    unit: str
    line: int
    col: int


@dataclass(frozen=True)
class AgentDecl:
    name: str
    model: ModelRef
    system: str | None
    grants: tuple[Grant, ...]
    budgets: tuple[Budget, ...]
    retries: int | None
    line: int
    col: int


@dataclass(frozen=True)
class InputDecl:
    name: str
    type_name: str
    line: int
    col: int


@dataclass(frozen=True)
class YieldSpec:
    name: str
    type_name: str


@dataclass(frozen=True)
class RetrySpec:
    count: int
    backoff: str | None


@dataclass(frozen=True)
class TimeoutSpec:
    seconds: int | float


# --- expressions -----------------------------------------------------------


@dataclass(frozen=True)
class Literal:
    value: object


@dataclass(frozen=True)
class Reference:
    parts: tuple[str, ...]


@dataclass(frozen=True)
class Comparison:
    left: object
    op: str
    right: object


Expr = Literal | Reference | Comparison


# --- workflow items --------------------------------------------------------


@dataclass(frozen=True)
class StepDecl:
    name: str
    agent: str | None
    prompt: str | None
    yields: YieldSpec | None
    requires: tuple[str, ...]
    retry: RetrySpec | None
    timeout: TimeoutSpec | None
    validate: str | None
    line: int
    col: int


@dataclass(frozen=True)
class BranchDecl:
    name: str
    step: StepDecl
    line: int
    col: int


@dataclass(frozen=True)
class ForkDecl:
    branches: tuple[BranchDecl, ...]
    line: int
    col: int


@dataclass(frozen=True)
class GateDecl:
    name: str
    condition: Expr | None
    line: int
    col: int


@dataclass(frozen=True)
class OutputDecl:
    expr: Expr
    line: int
    col: int


WorkflowItem = StepDecl | ForkDecl | GateDecl | OutputDecl


@dataclass(frozen=True)
class WorkflowDecl:
    name: str
    inputs: tuple[InputDecl, ...]
    items: tuple[WorkflowItem, ...]
    line: int
    col: int


@dataclass(frozen=True)
class SchemaField:
    name: str
    type_name: str
    line: int
    col: int


@dataclass(frozen=True)
class SchemaDecl:
    name: str
    fields: tuple[SchemaField, ...]
    line: int
    col: int


Declaration = AgentDecl | WorkflowDecl | SchemaDecl


@dataclass(frozen=True)
class Program:
    declarations: tuple[Declaration, ...]
