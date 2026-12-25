# Regret Engine

Asks "what if I had done X instead?", finds historical evidence, has an LLM write a simulation program for that specific
question, runs it, and reports a distribution with sources. Or it says the evidence is not good enough.

The LLM never states a probability. It plans the research and writes the program; a sandboxed Monte Carlo run produces
the numbers. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and what it borrows from the literature.

Current status and next steps are in [PROGRESS.md](PROGRESS.md).

## Run

```bash
uv sync --extra anthropic
```

```bash
uv run regret-engine run "If I had moved to Moscow in 2018 instead of 2021, what would be the probability of having repaid at least 50% of the original mortgage principal by today?" --interactive
```

`--interactive` asks for the personal facts the question turns on. Otherwise give them with `--context "..."` or
`--input name=value`. Anything you leave out is treated as unknown and shown as such.

| `--provider` | Needs |
|---|---|
| `anthropic` (default) | `ant auth login`, or `ANTHROPIC_API_KEY` |
| `openai` | `--model`, and `OPENAI_BASE_URL` / `OPENAI_API_KEY` for any compatible server |
| `claude-cli` | a logged-in `claude` command |
| `bridge` | `--bridge-dir`; prompts and answers are exchanged as files, so any agent or person can be the model |

### Who does the research

The engine asks Claude to write research questions for your hypothesis and gives each one to its own agent. `--researcher`
picks the kind of agent:

| `--researcher` | What it is | Search |
|---|---|---|
| `agent-sdk` | One [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk) session per question | Claude's web search |
| `loop` | A small built-in loop that works with any provider | Wikipedia and academic papers, plus the web if `BRAVE_API_KEY` is set |

The default, `auto`, uses `agent-sdk` with `--provider claude-cli` and `loop` otherwise. To run everything on a logged-in
`claude`, with no API key:

```bash
uv sync --extra agent-sdk
```

```bash
uv run regret-engine run "..." --provider claude-cli
```

`--agent-turns` limits each session and `--agent-model` changes its model. Both kinds of agent face the same evidence
checks.

Budgets (`--tokens`, `--max-tasks`, `--research-steps`, `--simulations`, `--seed` and others) are listed by
`regret-engine run --help`.

Check that a finished experiment reproduces exactly, or try another seed:

```bash
uv run regret-engine rerun experiments/moscow-mortgage
```

Try personal details on a finished experiment, with no model calls:

```bash
uv run regret-engine rerun experiments/moscow-mortgage --input loan_term_years=15
```

Rebuild a report from saved artifacts with `regret-engine report <folder>`. Results so far and known weaknesses are in
[docs/EVALUATION.md](docs/EVALUATION.md).

## What an experiment folder contains

| File | Content |
|---|---|
| `report.md`, `figures/` | Final report |
| `hypothesis.json` | Formalised hypothesis |
| `research_plan.json` | Generated research questions |
| `evidence.json` | Evidence registry: sources, hashes, quotes, rejected claims |
| `data/`, `documents/`, `extraction/` | Historical datasets, the saved originals, the code that extracted them |
| `simulation/` | Final model spec, program and results; runs with only NumPy and SciPy |
| `sensitivity.json`, `verdict.json` | Sensitivity analysis, reliability decision |
| `model/v1…` | Every model version with its results and review |
| `log.jsonl`, `llm_calls/` | Event log and every prompt and reply |

`llm_calls/` and `hypothesis.json` contain whatever you said about yourself.

## Test

```bash
uv run pytest -n 6
```

Tests use invented numbers and a scripted model. Runs on such data are labelled synthetic in the report.
