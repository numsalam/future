# FUTURE language reference — v0.1

A `.future` file is a program that orchestrates AI agents. This document is the
user-facing reference: every construct, the static checks, and the runtime
semantics. The design rationale lives in [SPEC.md](../SPEC.md); runnable
programs live in [examples/](../examples/).

---

## 1. Toolchain

```
python -m future check FILE.future          # parse + static checks, no execution
python -m future run  FILE.future [flags]   # execute one workflow
python -m future fmt  FILE... [--check]     # canonical formatting, in place
python -m future journal FILE.jsonl [flags] # audit timeline + run summary
```

`run` flags:

| Flag | Meaning |
|---|---|
| `--workflow NAME` | pick a workflow (required when the file declares several) |
| `--seed N` | mock backend seed (default 42); identical seed + inputs = identical run |
| `--input NAME=VALUE` | workflow input, repeatable; lists/maps take JSON |
| `--yes` | auto-approve gates (recorded in the journal) |
| `--concurrent-forks` | run fork branches concurrently (journal order stays deterministic) |
| `--journal PATH` | audit journal path (default `journal/<wf>-<seed>-<ts>.jsonl`) |
| `--run-dir DIR` | sandbox directory for `fs.*` tools (default `.`) |
| `--strict` | promote static warnings to errors: refuse to start the run |

Exit codes:

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | workflow failure (step failed after retries, ungranted tool call, unresolvable reference) |
| 2 | static or validation error (parse, checks, bad inputs) |
| 3 | fail-closed abort (budget exceeded, timeout) |
| 4 | gate denial |

Gates **deny by default**: a non-interactive run without `--yes` denies every
gate that fires. Approval must be explicit.

The checker reports two severities: **errors** block execution (exit 2);
**warnings** — unused yields, unused inputs, dead branches — are advisory.
They print with a `warning:` prefix and never change exit codes: `check`
still exits 0 with its `OK:` line, `run` prints them and proceeds.
`--strict` (on `check` and `run`) promotes warnings to errors: they print as
errors and exit 2 — for `run`, before anything executes.

`fmt` renders the canonical style: 4-space indent, one field per line (source
field order preserved — fmt re-layouts, it never reorders), single space after
`:`, single space before a trailing `#` comment, and blank lines only between
top-level declarations and between workflow items — comments bind to the
declaration that follows them. It renders from the token stream (comments are
tokens, so nothing is dropped) and verifies from the AST: the output is
re-parsed and compared position-insensitively before anything is written; a
mismatch refuses to write (exit 2). `--check` writes nothing and exits 1 when
any file would change.

`journal` renders a run journal in the terminal: one line per event (seq,
kind, and the salient fields — step for `prompt`, tool + granted flag for
`tool_call`, decision for `gate`, cause for `abort`, spent/caps for
`budget`), then a closing summary: workflow, status, total usage vs. budget
caps per agent, and every gate decision. `--kind`/`--step` (both repeatable,
combined as AND) filter the timeline; the summary always describes the whole
journal. `--json` prints the filtered records as JSONL for scripting. Parsing
is fail-closed: any malformed line is reported with its line number and the
command exits 2 — nothing is silently skipped. Unknown kinds render
generically, so a viewer built today reads journals from a future runtime.

---

## 2. Program structure

A file is a sequence of top-level declarations — `agent`, `schema`, `workflow`
— in any order. Comments run from `#` to end of line. Identifiers match
`[A-Za-z_][A-Za-z0-9_]*`. A name declared twice in the same scope (agents,
schemas, workflows; inputs, steps, branches, gates within a workflow) is an
error — last-wins is never acceptable in this language.

The smallest meaningful program:

```future
agent Greeter {
    model: mock
    system: "You answer in one short sentence."
    budget: 1000 tokens
}

workflow Hello {
    input: topic (string)

    step greet {
        agent: Greeter
        prompt: "Say hello to {topic}."
        yields: greeting (string)
    }

    output: greet.greeting
}
```

---

## 3. `agent` — a role definition

```future
agent Reviewer {
    model: mock                          # required; mock = deterministic backend
    system: "You review code changes."   # system prompt
    grants: fs.read                      # complete tool allowance; absent = none
    budget: 30000 tokens, 0.10 usd       # hard caps, per workflow execution
    retries: 1                           # default retry count for its steps
}
```

### Grants (deny-by-default)

`grants` is the **complete** set of tools the agent may ever call. An agent
with no `grants` is a pure prompting agent — it can call **nothing**. Each
grant carries a scope:

| Scope | Allows | Default |
|---|---|---|
| `read` | observation only | yes |
| `mutate` | state-changing calls | — |

Rules enforced statically:

- granting an unregistered tool is an error;
- granting `mutate` on a read-class tool is an error;
- at runtime every proposed tool call is **re-verified** against grants before
  execution — an ungranted call fails the workflow (exit 1) and is journaled.

### Budgets (fail-closed)

`budget` accepts `NUMBER unit` pairs, units: `tokens`, `usd`, `seconds`. Caps
are tracked per agent, per workflow execution. The runtime checks the
**projected** usage before every model call — a call that would exceed a cap
never happens (exit 3, journaled abort).

### `model`

`model` selects the backend an agent's steps run on. Known models:
`mock` (the deterministic seeded backend — no API keys, no network, fully
reproducible) and `openai` (the OpenAI chat-completions adapter). The
static checker rejects any other name. The runtime never trusts the
backend — grants and budgets are enforced outside it.

`openai` is configured by environment variables, never by the program:

| Variable | Default | Meaning |
|---|---|---|
| `FUTURE_API_KEY` | required | API key; unset or empty → exit 2 (fail closed) |
| `FUTURE_MODEL` | `gpt-4o-mini` | provider model name |
| `FUTURE_BASE_URL` | `https://api.openai.com/v1` | API base URL |
| `FUTURE_USD_PER_MTOK` | `2.0` | conservative USD per million tokens |
| `FUTURE_HTTP_TIMEOUT` | `60` | per-request timeout, seconds |

A program whose agents are all `model: mock` never touches these
variables — real backends are strictly opt-in.

---

## 4. `schema` — output validation

```future
schema Review {
    verdict: string
    severity: number
    notes: list
}
```

Types: `string`, `number`, `bool`, `list`, `map`. A step validated against a
schema must produce a map containing at least the declared fields with
matching types. Extra fields are allowed (forward-compatible) but journaled
as a `validation_note`. A response that fails validation triggers the step's
retry policy and then fails hard — never a silent pass.

---

## 5. `workflow` — an executable orchestration

```future
workflow CodeReview {
    input: patch (string)
    step review { ... }
    gate approve_report
    step file_report { ... }
    output: review.verdict
}
```

### Inputs

`input: NAME (TYPE)`, repeatable. Inputs are deny-by-default too: missing,
undeclared, or type-mismatched inputs are validation errors (exit 2). On the
command line: `--input patch="fix parser"`, `--input flags=true`,
`--input rows='[1, 2, 3]'` (lists/maps take JSON).

### Outputs

`output: EXPRESSION`. Output declarations evaluate after everything else; the
**last** output is the workflow result (printed as JSON by the CLI).

---

## 6. `step` — a unit of work

```future
step review {
    agent: Reviewer                     # required
    prompt: "Review this patch: {patch}."
    yields: findings (map)              # response type; absent = side-effect step
    requires: upstream_name             # explicit data dependencies
    validate: Review                    # schema name; requires yields (map)
    retry: 2 backoff linear             # attempts beyond the first
    timeout: 5 seconds                  # fail-closed deadline
}
```

| Field | Semantics |
|---|---|
| `agent` | the role that answers this step |
| `prompt` | interpolated string (see §9) |
| `yields` | `NAME (TYPE)` — names the response for later reference |
| `requires` | comma-separated step/branch names; the step waits for them |
| `validate` | schema the map response must satisfy |
| `retry` | `COUNT` with optional `backoff linear\|exponential` |
| `timeout` | exceeding it aborts the step and the workflow (exit 3) |

A step whose `requires` names a later step is deferred until that step
completes — declaration order is a default, `requires` is the contract.
Cycles are static errors, so the schedule always advances.

---

## 7. `fork` — fan-out

```future
fork {
    branch trends {
        agent: Analyst
        prompt: "Analyze trends in {fetch.raw}."
        yields: trend_report (map)
        validate: Analysis
    }
    branch outliers {
        agent: Analyst
        prompt: "Find outliers in {fetch.raw}."
        yields: outlier_count (number)
    }
}
```

A branch is a step with a name. The fork completes when all branches
complete; the first branch failure cancels the remaining siblings and fails
the workflow (fail-closed). Branch `requires` and prompt references must target
steps/branches declared **before the fork** — the fork is a barrier over them.

Branches run sequentially in declaration order by default (determinism
first). `--concurrent-forks` opts into concurrent execution: model calls run
in parallel while the journal stays identical to a sequential run — branch
events buffer and flush in declaration order at the fork barrier, tool side
effects serialize in declaration order, and budget totals reconcile in
declaration order. A failing branch cancels siblings at their next seam;
no sibling tool runs after a failure is detected.

---

## 8. `gate` — human approval

```future
gate approve_report                    # unconditional: always asks
gate confirm_publish when trends.score < 0.5   # conditional: asks when truthy
```

- A gate is a **barrier**: it runs only after every step/branch declared
  before it has completed, and its `when` references must be declared before
  it.
- Interactive runs prompt on the terminal; `--yes` auto-approves (the journal
  records the mode); a non-interactive run without `--yes` **denies**.
- A denied gate aborts the workflow safely (exit 4). A conditional gate whose
  `when` is falsy is journaled as `skipped` and execution continues.

This is the pattern for human-in-the-loop-before-mutation: declare the gate
**before** the step that mutates state.

---

## 9. Interpolation and addressing

Strings interpolate `{reference}` at runtime against the workflow context
(inputs and prior yields). Substitution is **single-pass**: values containing
`{...}` are never re-interpolated — injection-safe by construction. An
unresolvable reference is a hard error; prompts never silently ship raw
`{tokens}`. Escapes: `\n`, `\t`, `\"`, `\\`.

How a step's response is addressed:

| Yield type | Stored as | Reference |
|---|---|---|
| `map` | the response map itself | `stepName.field` |
| `string`, `number`, `bool`, `list` | `{yieldName: value}` | `stepName.yieldName` |

For map yields, traversal continues through nested maps and unknown keys are
hard runtime errors. For scalar/list yields the yield name is checked
statically — `stepName.wrongName` never runs.

Where references may appear:

| Location | May reference |
|---|---|
| step prompt | inputs, earlier steps, or any step in its `requires` |
| branch prompt | inputs, steps/branches declared before the fork |
| gate `when` | inputs, steps/branches declared before the gate |
| `output` | anything |

Brace content that is not a well-formed reference (`{}`, `{a b}`, an
unterminated `{`) is a **static error**.

---

## 10. Expressions

`when` conditions and `output` use a small strict expression language:

```
expression := comparison
comparison := primary (("==" | "!=" | "<" | ">" | "<=" | ">=") primary)?
primary    := NUMBER | STRING | "true" | "false" | reference
reference  := IDENT ("." IDENT)*
```

Comparisons are strict: ordering (`<`, `>`, `<=`, `>=`) only works between two
numbers or two strings; anything else is a runtime failure. Arithmetic is
intentionally absent from v0.1 — conditions compare, they do not compute.

---

## 11. Static checks (all diagnostics at once)

`check` (and `run` before execution) reports **every** problem in one pass:

1. Unknown agent reference in a step (a step without an agent is the same error)
2. Grant for an unregistered tool
3. `mutate` grant on a read-class tool
4. Unknown schema reference in `validate` (and `validate` without `yields (map)`)
5. Unknown/unavailable reference in `requires`, `when`, `output`, or
   interpolation — including yield-name mismatches, field access on non-map
   values, references to steps that yield nothing, and references not yet
   available at that point
6. Dependency cycles
7. Duplicate declaration names (one namespace per scope)
8. Budget/timeout/retry values out of domain (negative, non-positive timeout)
9. Unknown model name in an agent (known models: `mock`, `openai`)

On top of the errors, the checker reports advisory **warnings** — code
smells that never block execution:

- **unused yield** — a step/branch declares `yields` and nothing references
  it in a prompt, gate, or output (`requires` does not count: it orders
  execution, it does not read data)
- **unused input** — a workflow input nothing references
- **dead branch** — a branch with `yields` that nothing requires or
  references (the unused-yield warning is suppressed for it — one warning,
  the stronger statement; a required branch with an unread yield reports
  unused yield instead)

Diagnostics carry line/column positions:

```
future: error: line 12, col 9: prompt of step 'publish' references 'fetch'
        which is not available at that point (add it to requires)
future: warning: line 46, col 9: dead branch 'factcheck' (nothing requires
        or references its yield 'verdict')
```

---

## 12. Runtime semantics

- **Scheduler**: items run in declaration order; steps defer on forward
  `requires`; gates and forks are barriers over everything declared before
  them; outputs evaluate last (last output wins).
- **Budgets**: usage is estimated before every model call (fail-closed —
  the estimate never undershoots) and recorded after it. Under
  `--concurrent-forks` the estimate is reserved until the call reconciles,
  so every check counts in-flight sibling estimates — parallel branches
  sharing an agent cannot collectively overshoot a cap. In mock mode the
  estimate is exact; real backends report a conservative worst case
  (character-based prompt tokens plus framing and tool-definition
  allowances, a fixed response allowance, the full HTTP timeout as
  elapsed time).
- **Grants**: every tool call is re-verified against the agent's grants
  (tool **and** scope) before execution. The backend is an untrusted seam.
- **Backends**: transport failures are retryable (429, 5xx, connection
  errors, malformed responses) or hard (other 4xx). Retryable errors honor
  the step's retry policy; hard errors fail the step immediately. Every
  backend failure is journaled as `backend_error` before any retry, and
  the API key never appears in journals or error messages.
- **Determinism**: the mock backend keys a PRNG on
  `(seed, agent name, prompt hash)` — identical inputs produce identical
  journals, byte for byte.
- **Sandboxing**: `fs.*` tools are confined to the run directory; absolute
  paths and `..` escapes are rejected. `web.*`/`http.*` are deterministic
  mocks in mock mode.

### Journal events (JSONL, one per line, `seq` + UTC `ts` on every record)

| Kind | Recorded when |
|---|---|
| `run_start` | workflow starts (inputs, seed, gate mode, fork mode) |
| `prompt` | a prompt is issued (step, agent, interpolated text) |
| `model_response` | the model answers (response + usage) |
| `tool_call` | a tool call, with `granted` true/false and result or error |
| `budget` | usage recorded; running totals vs caps |
| `validation_failure` | a yields/schema violation (retryable) |
| `validation_note` | extra schema fields in an otherwise valid response |
| `retry` | an attempt failed; backoff delay before the next |
| `backend_error` | a backend transport/response failure (retryable or hard) |
| `gate` | gate skipped / approved / denied, with the mode |
| `fork_cancelled` | a sibling branch failed; remaining branches cancelled |
| `abort` | fail-closed abort with cause and exit code |
| `run_end` | terminal record: status, output or error |

---

## 13. Built-in tools

| Tool | Class | Behavior in mock mode |
|---|---|---|
| `web.search` | read | deterministic result list |
| `web.fetch` | read | deterministic page text |
| `web.download` | mutate | deterministic page text saved into the run directory |
| `fs.read` | read | real, sandboxed to the run directory |
| `fs.write` | mutate | real, sandboxed to the run directory |
| `fs.list` | read | real, sandboxed; sorted entry names |
| `http.post` | mutate | mock transport; payloads recorded in the journal |
| `http.get` | read | mock transport; deterministic body |

---

## 14. Keywords

Reserved: `agent workflow schema step fork branch gate when input output
yields requires retry backoff timeout validate true false`.

Contextual (usable as names elsewhere): `mock read mutate tokens usd
seconds linear exponential` and the type names.

---

## 15. Examples

| File | Demonstrates |
|---|---|
| [minimal.future](../examples/minimal.future) | smallest program: one agent, one step, one output |
| [research.future](../examples/research.future) | grants, budgets, fork, schema validation, conditional gate |
| [code-review.future](../examples/code-review.future) | read-only vs mutate agents, gate before mutation |
| [data-pipeline.future](../examples/data-pipeline.future) | fan-out, `requires`, seconds budget, publish gate |
