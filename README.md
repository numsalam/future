# FUTURE — the agent language

**Invent. Compile. Inspire.** — FUTURE is a domain-specific language for orchestrating AI agents
with a security mindset. Coding agents enforce permissions through harness settings and
interactive prompts — policy attached to the agent, not the program. FUTURE makes safety a
*language-level construct*: grants, budgets, and human gates are syntax in the workflow itself.

```future
agent Researcher {
    model: mock
    system: "You find credible sources."
    grants: web.search, web.fetch # deny-by-default: only these tools
    budget: 50000 tokens, 0.5 usd # hard caps, enforced by the runtime
}

agent Summarizer {
    model: mock
    system: "You write tight summaries."
    budget: 20000 tokens
}

agent Auditor {
    model: mock
    system: "You verify claims."
    budget: 20000 tokens
}

schema Summary {
    title: string
    confidence: number
}

workflow Research {
    input: query (string)

    step find {
        agent: Researcher
        prompt: "Find sources on {query}"
        yields: sources (list)
        retry: 2 backoff exponential
    }

    fork {
        branch summarize {
            agent: Summarizer
            prompt: "Summarize {find.sources}"
            yields: summary (map)
            validate: Summary
        }
        branch factcheck {
            agent: Auditor
            prompt: "Verify {find.sources}"
            yields: verdict (bool)
        }
    }

    gate human_review when summarize.confidence < 0.7

    output: summarize.title
}
```

## Design pillars

1. **Deny-by-default permissions** — tools must be explicitly granted, scoped `read`/`mutate`
2. **Budgets as syntax** — token/cost caps declared inline, enforced at runtime (fail-closed)
3. **Human gates** — first-class approval steps (`gate ... when ...`); without an approver they DENY
4. **Full audit journal** — every prompt, tool call, and decision journaled automatically (JSONL)
5. **Deterministic by default** — seeded mock backend; runs are reproducible with zero API keys

## Status

Built for the [Syntax Summit](https://devpost.com/software/future-g4yk5i) hackathon (deadline Jan 14, 2027).

- [x] Language spec v0.1 ([SPEC.md](SPEC.md))
- [x] Lexer
- [x] Parser + AST (recursive descent, strict duplicate-field rejection)
- [x] Static checker (SPEC §9: grants, cycles, references, domains — all diagnostics at once)
- [x] Interpreter (permissions, budgets, gates, retries, JSONL journal, exit codes)
- [x] Mock backend + built-in tools + CLI (`check` / `run`)
- [x] Real-backend seam: `model: openai` (env-configured, fail-closed, stdlib-only)
- [x] Concurrent fork execution: `--concurrent-forks` (journal stays sequential-identical)
- [x] Formatter: `future fmt` (canonical style, comments preserved, `--check` for CI)
- [x] Journal viewer: `future journal` (timeline, `--kind`/`--step` filters, `--json`, run summary)
- [x] Warnings tier: unused yields, unused inputs, dead branches (advisory; `--strict` promotes them to errors)
- [x] Editor support: TextMate grammar + VS Code extension (syntax highlighting for `.future`)
- [x] Examples + [language reference](docs/LANGUAGE.md)
- [ ] Demo video

## Usage

```
python -m future check examples/research.future
python -m future fmt examples/*.future            # canonical formatting, in place
python -m future run examples/research.future --seed 42 \
    --input query="quantum computing" --yes
python -m future run examples/research.future --seed 42 \
    --input query="quantum computing" --journal run.jsonl
python -m future journal run.jsonl                # readable audit timeline + summary
```

Exit codes: `0` success, `1` workflow failure (`fmt --check`: an unformatted
file), `2` static/validation/backend configuration error, `3` budget/timeout
abort, `4` gate denial. Every run writes a JSONL audit journal (default
`journal/<workflow>-<seed>-<timestamp>.jsonl`); `future journal FILE.jsonl`
renders one as a readable timeline plus a run summary, exiting `2` on a
malformed journal.

The checker also reports advisory warnings — unused yields, unused inputs,
dead branches. They print with a `warning:` prefix and never change exit
codes; `--strict` (on `check` and `run`) promotes them to errors.
`examples/research.future` contains one on purpose: the `factcheck` branch's
verdict is computed and never read, so the flagship example shows the tier
catching a real design smell.

Real backends are opt-in per agent: `model: openai` routes that agent's steps to
the OpenAI chat-completions adapter, configured via `FUTURE_API_KEY` and friends
(see [docs/LANGUAGE.md](docs/LANGUAGE.md)). Mock-only programs never touch them.

## Examples

| Example | Shows |
|---|---|
| [minimal.future](examples/minimal.future) | the smallest program |
| [research.future](examples/research.future) | grants, budgets, fork, schema validation, conditional gate |
| [code-review.future](examples/code-review.future) | read-only vs mutate agents, human gate before mutation |
| [data-pipeline.future](examples/data-pipeline.future) | fan-out, explicit `requires`, seconds budget, publish gate |

```
python -m future run examples/code-review.future --seed 7 \
    --input patch="fix null-pointer deref in parser"
# → future: gate 'approve_report' denied   (exit 4 — no file written)

python -m future run examples/code-review.future --seed 7 \
    --input patch="fix null-pointer deref in parser" --yes
# → gate approved, report.md written by the granted fs.write
```

Full construct-by-construct documentation: [docs/LANGUAGE.md](docs/LANGUAGE.md).

## Editor support

`editors/vscode/` contains a TextMate grammar plus a minimal extension manifest:

- **VS Code**: open the `editors/vscode` folder and press **F5** — an Extension
  Development Host opens with `.future` files highlighted. Package a `.vsix` with
  `npx @vscode/vsce package`.
- **Other editors**: `syntaxes/future.tmLanguage.json` is a plain TextMate grammar,
  so Sublime Text and other TextMate-compatible editors can load it directly.

Run the tests:

```
python -m pytest tests/ -q        # 392 tests
```

Pure Python 3 standard library. No dependencies, no API keys required.

## Donate

If FUTURE is useful to you, donations are welcome:

- **ETH**: `0x62F3B64aC42C9EE0630B82d78db8a5cb08538029`
- **Solana**: `H1SJcjKLgt8e27XFuHvJpgSBY8MNVwt2R3Lj1n758ztT`
