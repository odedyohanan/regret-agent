# Guide for coding agents

Read [PROGRESS.md](PROGRESS.md) first: it says where the work stands and what is next.

## Keeping track of progress

- Update PROGRESS.md when a milestone changes state, when you stop with work unfinished, and at the end of a session.
- Rewrite "Now" and "Next" so someone with no memory of the conversation can continue. Give exact commands.
- Add one line to "Log" per session. Do not log routine edits.
- Record only what was actually run. Anything untested goes under "Not verified".

## Commands

```bash
uv sync --all-extras
```

```bash
uv run --no-sync pytest -n 6 -q
```

```bash
uv run --no-sync ruff check .
```

Tests take about 25 seconds and make no model calls. Live runs take many minutes and use the user's Claude plan.

## Where things are

| Path in `src/regret_engine/` | Role |
|---|---|
| `cli.py` | `run`, `rerun`, `report` |
| `pipeline.py` | Order of the stages. Start here. |
| `schemas.py` | Pydantic models passed between stages |
| `prompts.py` | Every prompt |
| `llm.py` | Providers, token budget, saved calls |
| `research.py` | Evidence checks and the built-in research loop |
| `sdk_research.py` | Claude Agent SDK research sessions |
| `web.py` | Search, fetch, saved documents |
| `modeling.py` | Static checks on generated models |
| `runner.py` | Monte Carlo harness, copied beside each model |
| `sandbox.py` | Isolation for generated code |
| `lives.py`, `lives.html` | Life-path plots, sample lives, explorer page template |
| `report.py`, `config.py`, `log.py` | Report, budgets, event log |

The design and its reasons are in `docs/ARCHITECTURE.md`; results and known weaknesses are in `docs/EVALUATION.md`.
To debug a run, read its `log.jsonl`, then `llm_calls/`.

## Rules that must hold

- The LLM never supplies the probability. Only `runner.py` computes it.
- The product is many possible lives for any life choice, not one yes/no answer about one topic. Test on varied choices.
- No domain terms in engine code or prompts. Domain content comes from LLM output.
- Every parameter has a verified source or is labelled an assumption. Never weaken a check to make a run pass.
- Test fixtures are synthetic and must never be presented as evidence.
- `runner.py` depends only on NumPy and SciPy, so saved experiments run on their own.
- The repository may become public. Commit no home folder paths, usernames, work email
  addresses or text copied from sources (see `.gitignore`).
- Only what the engine uses goes into git, plus its tests and documentation. `experiments/` and `benchmarks/` stay on the
  author's disk; never force-add them. Git has no copy of them, so do not delete or overwrite them.
  The one exception is `docs/demo/`: a chosen result of an invented person, for visitors who do not run the engine.
- Do not hand-edit files in `experiments/`. They record what actually ran.
- Keep it small: no new frameworks or infrastructure without a need shown by a run.
