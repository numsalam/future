# FUTURE language specification — v0.1 (draft)

FUTURE is a domain-specific language for orchestrating AI agents. This document is the
design contract for the implementation. Everything here is enforceable by the runtime;
nothing safety-relevant is left to convention.

## 1. Philosophy

Coding agents (Claude Code, Codex) enforce permissions through harness
configuration and interactive prompts — effective, but the policy is attached
to the *agent*, not to the *program*. Orchestration libraries (LangChain,
CrewAI, AutoGen) leave safety to whatever the developer remembers to code.
Neither declares cost budgets or conditional human-approval checkpoints as
first-class constructs. FUTURE inverts this. Safety properties are
**language-level constructs**:

- A tool call the agent was not granted is a **compile-time error** (statically checkable
  from grants alone), not a runtime surprise.
- A budget is declared where the agent is declared, and the runtime **aborts safely**
  when it is exceeded.
- Human approval is a **statement in the workflow**, not an afterthought.
- Every prompt, tool call, model response, and decision is **journaled** — the audit
  trail is not optional.
- The default model backend is a **deterministic seeded mock**, so programs run offline,
  reproducibly, and testably. Real backends are opt-in seams.

## 2. Source files

- File extension: `.future`
- Encoding: UTF-8
- Comments: `#` to end of line
- Layout: free-form; newlines are whitespace, braces delimit blocks
- Identifiers: `[A-Za-z_][A-Za-z0-9_]*`; keywords are reserved (see §8)

## 3. Top-level declarations

A `.future` file is a sequence of declarations:

```
file        := declaration*
declaration := agentDecl | workflowDecl | schemaDecl
```

### 3.1 `agent` — an agent role definition

```
agentDecl := "agent" IDENT agentBody
agentBody := "{" agentField* "}"
agentField :=
      "model"    ":" modelRef
    | "system"   ":" STRING
    | "grants"   ":" grantList
    | "budget"   ":" budgetList
    | "retries"  ":" NUMBER

modelRef   := IDENT | STRING          # bare or quoted; the checker rejects unknown names
grantList  := grant ("," grant)*
grant      := qualifiedName grantScope?
grantScope := "read" | "mutate"        # default: read
budgetList := budget ("," budget)*
budget     := NUMBER unit
unit       := "tokens" | "usd" | "seconds"
```

Semantics:

- `grants` is the **complete** set of tools the agent may ever call. Absent `grants`
  means the agent may call **no** tools (pure prompting).
- `read` scope allows observation only; `mutate` allows state-changing calls.
  A tool is either read-class or mutate-class; granting `mutate` on a read-only tool
  is a static error.
- `budget` caps are per workflow execution, tracked per agent. Multiple units may be
  declared. Exceeding any cap aborts the workflow **safely**: in-flight steps finish or
  are cancelled, the journal records the abort cause, and the process exits non-zero.
- `retries` is the agent-level default retry count (steps may override).
- `model` is required — an agent without a model is a parse error.
- Field names may collide with structural keywords (e.g. the step field `agent:`);
  inside a field block, `IDENT-or-KEYWORD :` always opens a field, and a comma
  followed by `IDENT :` always starts a new field rather than continuing a list —
  so contextual field names need no extra reserved words.
- A field name appearing twice in the same block is a **parse error** (strict:
  last-wins silently is never acceptable in this language).

### 3.2 `workflow` — an executable orchestration

```
workflowDecl := "workflow" IDENT workflowBody
workflowBody := "{" workflowItem* "}"
workflowItem :=
      "input"  ":" inputDecl ("," inputDecl)*
    | "output" ":" expression
    | stepDecl | forkDecl | gateDecl

inputDecl  := IDENT "(" typeName ")"
typeName   := "string" | "number" | "list" | "map" | "bool"
```

### 3.3 `step` — a sequential unit of work

```
stepDecl := "step" IDENT stepBody
stepBody := "{" stepField* "}"
stepField :=
      "agent"    ":" IDENT
    | "prompt"   ":" STRING
    | "yields"   ":" IDENT "(" typeName ")"
    | "requires" ":" IDENT ("," IDENT)*
    | "retry"    ":" NUMBER backoffSpec?
    | "timeout"  ":" NUMBER "seconds"
    | "validate" ":" IDENT           # schema name

backoffSpec := "backoff" ("linear" | "exponential")
```

Semantics:

- `requires` declares data dependencies; the referenced steps' outputs are available to
  the prompt via `{stepName.field}` interpolation. Cycles are a static error.
- `validate` names a `schema`; a response that fails validation triggers retry (if any)
  and then a hard failure — never a silent pass. `validate` requires the step to
  `yields (map)`; validating a scalar yield is a static error.
- `timeout` exceeding aborts the step and the workflow (fail-closed). v0.1 checks the
  deadline after the model call.
- **Addressing**: a step's response is addressable as `stepName.yieldName` for
  scalar/list yields, and as `stepName.field` for map yields (maps are stored directly;
  traversal continues through nested maps). Unknown keys are hard runtime errors.

### 3.4 `fork` — parallel fan-out

```
forkDecl := "fork" "{" branchDecl+ "}"
branchDecl := "branch" IDENT "{" stepField* "}"
```

All branches run concurrently. The fork completes when all branches complete; the first
branch failure cancels siblings and fails the workflow (fail-closed). Branch outputs are
addressable as `branchName.field`.

Execution modes (v0.2): branches run **sequentially in declaration order by default**
(determinism first); `--concurrent-forks` opts into concurrent execution, and the
journal records the mode. A concurrent run keeps the sequential journal: each branch
writes a private buffered journal flushed in declaration order at the fork barrier,
tool side effects serialize in declaration order (a branch's tools wait for the
previous branch's step to finish), and budget totals reconcile in declaration order —
so for the same seed a successful concurrent run journals exactly what the sequential
run journals. A failing branch cancels siblings at their next seam (attempt start,
after the model call, before backoff sleep, or before tool execution); no sibling
tool runs after a failure is detected. Branch `requires` and prompt references must
target steps/branches declared **before the fork** (the fork is a barrier over them).

### 3.5 `gate` — human approval

```
gateDecl := "gate" IDENT ("when" expression)?
```

- Unconditional gates always pause for approval.
- Conditional gates pause only when the expression evaluates truthy.
- A gate is a **barrier**: it runs only after every step/branch declared before it has
  completed, and its `when` references must be declared before it.
- In interactive mode the CLI prompts; in `--yes` mode gates auto-approve **only if**
  the run was explicitly started with that flag (the journal records the flag).
- Without an approver (a non-interactive run without `--yes`) gates **deny** —
  fail-closed.
- A denied gate aborts the workflow safely.

### 3.6 `schema` — output validation

```
schemaDecl := "schema" IDENT "{" fieldSpec ("," fieldSpec)* "}"
fieldSpec  := IDENT ":" typeName
```

A step validated against a schema must produce a map containing at least the declared
fields with matching types. Extra fields are allowed (forward-compatible) but journaled.

## 4. Expressions

Small, strict expression language for `when` conditions and `output`:

```
expression   := comparison
comparison   := primary (("=" "=" | "!" "=" | "<" | ">" | "<" "=" | ">" "=") primary)?
primary      := literal | reference
literal      := NUMBER | STRING | "true" | "false"
reference    := IDENT ("." IDENT)*        # step/branch output fields
```

Arithmetic is intentionally absent from v0.1: conditions compare, they do not compute.
(LLMs do not do arithmetic in FUTURE; neither do conditions.)

## 5. String interpolation

`"..."` strings interpolate `{reference}` at runtime against the workflow context
(inputs and prior yields). An unresolvable reference is a **hard error** — prompts never
silently ship with raw `{tokens}`. Escapes: `\n`, `\t`, `\"`, `\\`. Unknown escapes are
lexical errors.

Brace content that is not a well-formed reference (`{}`, `{a b}`, an unterminated `{`)
is a **static error**. Substitution is single-pass: values containing `{...}` are
never re-interpolated (injection-safe by construction).

## 6. Runtime semantics

- **Execution order**: workflow items run in declaration order; a step whose `requires`
  names a later step is deferred until its requirements complete (the checker rejects
  cycles, so the schedule always advances). Gates and forks are barriers over the items
  declared before them. Output declarations evaluate after all other items; the last
  output is the workflow result. Fork branches run sequentially by default;
  `--concurrent-forks` opts into concurrent execution (§3.4).
- **Journal**: one JSONL file per run. Every event (run start — including the gate and
  fork execution modes —, prompt issued, model response, tool call with grant check
  result, budget tick, gate decision, abort cause, run end) is a journaled record with
  a monotonic sequence number and UTC timestamp.
- **Budgets**: token and cost accounting is updated before and after every model call
  and tool call; the check is fail-closed (estimate high, never low). Under concurrent
  forks the pre-call estimate is reserved until the call reconciles, so every check
  counts in-flight sibling estimates — parallel branches sharing an agent cannot
  collectively overshoot a cap. In mock mode the
  estimate is exact (the mock is deterministic), and per-call durations are seeded
  values — `seconds` budgets stay reproducible. Real backends report a conservative
  worst-case estimate (character-based prompt tokens plus framing and tool-definition
  allowances, a fixed response allowance, the full HTTP timeout as elapsed time).
- **Grant enforcement**: the runtime re-verifies every tool call against the agent's
  grants (tool and scope) before execution; an ungranted call fails the workflow and is
  journaled. The backend is an untrusted seam — enforcement never trusts it.
- **Real backends**: `model: openai` routes an agent's steps to the OpenAI
  chat-completions adapter, configured via environment variables (FUTURE_API_KEY
  required, FUTURE_MODEL, FUTURE_BASE_URL, FUTURE_USD_PER_MTOK, FUTURE_HTTP_TIMEOUT);
  a missing key is a configuration error (exit 2) before any network activity.
  Transport failures are retryable (429/5xx/connection/malformed response) or hard
  (other 4xx); retryable ones honor the step's retry policy, hard ones fail the step
  immediately, and every failure is journaled (`backend_error`). The API key appears
  only in the Authorization header — never in journals or error messages.
- **Inputs**: missing, undeclared, or type-mismatched inputs are validation errors
  (exit 2) — deny-by-default applies to inputs too.
- **Determinism**: the mock backend derives responses from a seeded PRNG keyed by
  (seed, agent name, prompt hash) — identical inputs produce identical runs.
- **Formatter**: `future fmt FILE...` renders the canonical style from the token
  stream (comments are tokens, so nothing is dropped) and verifies the output
  against the parsed AST before writing — a round-trip mismatch refuses to
  write. `--check` writes nothing and exits 1 when a file would change.
- **Journal viewer**: `future journal FILE.jsonl` renders a run journal as a
  readable timeline (one line per event) plus a closing summary (status, total
  usage vs caps, gate decisions). `--kind`/`--step` filter the timeline;
  `--json` passes the filtered records through as JSONL. Parsing is
  fail-closed: a malformed line is reported with its line number and the
  command exits 2; unknown kinds render generically.
- **Exit codes**: 0 = success, 1 = workflow failure (or, for `fmt --check`, an
  unformatted file), 2 = static (parse/validation) or backend configuration
  error, 3 = budget/timeout abort, 4 = gate denial. Static warnings (§9) are
  advisory and never change exit codes; `--strict` promotes them to errors.

## 7. Tool registry (built-ins, mock-backed)

| Tool | Class | Notes |
|---|---|---|
| `web.search` | read | mock: deterministic result list |
| `web.fetch` | read | mock: deterministic page text |
| `web.download` | mutate | mock fetch saved inside the run directory |
| `fs.read` | read | sandboxed to run directory |
| `fs.write` | mutate | sandboxed to run directory |
| `fs.list` | read | sandboxed to run directory, sorted entries |
| `http.post` | mutate | mock transport in mock mode |
| `http.get` | read | mock transport in mock mode |

Real transports are opt-in seams (`model: openai`, configured via `FUTURE_*`
environment variables), never the default.

## 8. Reserved keywords

```
agent workflow schema step fork branch gate when
input output yields requires retry backoff timeout validate
true false
```

`mock`, `read`, `mutate`, `tokens`, `usd`, `seconds`, `linear`, `exponential`, and type
names are contextual (recognized positionally, not reserved).

## 9. Static checks (fail before any execution)

1. Unknown agent reference in a step (a step without an agent is the same error)
2. Grant for an unregistered tool (runtime tool calls are grant-checked before
   execution — fail-closed, journaled)
3. `mutate` grant on a read-class tool
4. Unknown schema reference in `validate` (and `validate` without `yields (map)`)
5. Unknown reference in `requires`, `when`, `output`, or interpolation — including
   yield-name mismatches, field access on non-map values, references to steps that
   yield nothing, and references not yet available at that point (prompts may only
   use earlier steps or names in `requires`; gates only earlier steps; outputs any)
6. Dependency cycles
7. Duplicate declaration names (agents, workflows, schemas, steps, branches,
   gates, inputs — one namespace per scope)
8. Budget/timeout/retry values out of domain (negative, non-integer where required,
   non-positive timeout)
9. Unknown model name in an agent (known models: `mock`, `openai`)

Checks 1–9 are **errors**: they fail `check` and `run` before any execution
(exit 2). On top of them the checker reports an advisory **warnings tier** —
code smells that never block execution and never change exit codes:

10. **Unused yield** — a step/branch declares `yields` and no reference in the
    workflow (prompt interpolation, gate condition, or output) names it.
    `requires` orders execution but does not read data, so it does not count.
11. **Unused input** — a workflow input that no reference (prompt, gate, or
    output) names.
12. **Dead branch** — a branch that declares `yields` and that nothing
    requires or references. The unused-yield warning is suppressed for a dead
    branch (one warning, the stronger statement); a required branch with an
    unread yield reports unused yield instead. Branches without `yields` are
    never dead-warned — their side effects can be the point.

Warnings carry line/column like errors, are deterministic (inputs in
declaration order, then items in declaration order, after all errors), and
print with a `warning:` prefix: `check` still exits 0 with its `OK:` line;
`run` prints them and proceeds. `--strict` (on `check` and `run`) promotes
warnings to errors: they print as errors and exit 2 — for `run`, before any
execution. `require_clean` raises on errors only.
