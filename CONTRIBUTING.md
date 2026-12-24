# Contributing to FUTURE

FUTURE is a domain-specific language for orchestrating AI agents with a
security mindset: deny-by-default grants, budgets as syntax, human gates,
and a full audit journal. Contributions of every size are welcome.

## Setup

```
git clone https://github.com/numsalam/future.git
cd future
python -m venv .venv                              # optional, keeps things tidy
source .venv/bin/activate
pip install pytest                                # the only dev dependency
python -m future check examples/research.future   # verify it works
python -m future fmt --check examples/*.future    # formatting gate
python -m pytest tests/ -q                        # 392 tests
```

Requirements: Python 3.10+ (pure standard library — no dependencies, no API
keys). `pytest` is only needed to run the test suite.

## Where to start

Look for the `good first issue` and `woc-2027` labels in the issue tracker
(`woc-2027` marks ECWoC / Winter of Code 2027 starter issues). Typical entry points:

- Add a tool to the registry (`future/tools.py`) with tests
- Write a new example workflow (`examples/`)
- Improve docs (`README.md`, `docs/LANGUAGE.md`)
- Small CLI features (`future/cli.py`)

Read [SPEC.md](SPEC.md) first — it is the design contract. Anything that
contradicts the spec is a bug; anything that changes the spec is a design
discussion (open an issue before writing code).

## Code rules

The codecheck gate enforces:

- Lines at most 120 characters
- No walrus operator (`:=`)
- No `raise` inside `except` without `from` (always chain the traceback)
- Module-level imports right after the module docstring

Additionally, by project philosophy:

- **Fail-closed everywhere**: an unresolvable situation raises; it never
  guesses, defaults, or continues silently.
- **Determinism**: mock-mode behavior must depend only on (seed, agent,
  prompt). Never introduce wall-clock or dict-ordering dependence.
- **Tests are not optional**: every PR includes tests; the suite must stay
  green (`python -m pytest tests/ -q`).
- **No new dependencies** without discussion — stdlib-only is a feature.

## Pull requests

1. One feature or fix per PR, with tests.
2. Keep the diff focused; style-only churn is noise.
3. Run `python -m future fmt` on changed `.future` files (`fmt --check`
   verifies without writing).
4. Update `README.md` / `docs/LANGUAGE.md` when behavior changes.
5. PRs touching runtime safety (grants, budgets, gates, journal) get extra
   review — expect questions, not criticism.

## Reporting bugs

Open an issue with: the `.future` source, the exact command, expected vs
actual behavior, and the exit code. Include the journal file if one was
produced — it is designed to make debugging tractable.

## Communication

GitHub issues and PRs are the primary channel.
