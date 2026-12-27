# Regret Engine

Simulates the lives you might have had, or might still have. Ask about any fork: one country or another, one university
or another, a business or a job. The engine interviews you, decides what needs to be known, sends research agents to find
it, writes a simulation for that specific question and runs it thousands of times. You get a page where possible lives
unfold one by one, and the probability of what you have in mind.

The LLM never states a probability. It plans the research and writes the program; a sandboxed Monte Carlo run produces
the numbers. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and what it borrows from the literature.

Current status and next steps are in [PROGRESS.md](PROGRESS.md).

## Run

```bash
uv sync --extra anthropic
```

```bash
uv run regret-engine run "What if I had quit my job in 2019 and opened my own cafe? Would my life be better?"
```

In a terminal the engine first asks what a better life means to you, then for the facts that matter most. Skip anything
you like: it is treated as unknown and shown as such. `--no-interactive` turns the questions off; `--context "..."` and
`--input name=value` give facts directly.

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

`--agent-turns` limits each session and `--agent-model` changes its model (Claude Sonnet by default). Both kinds of agent face the same evidence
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

Some results turn on something only you can judge. The report then lists the question and the probability for each answer,
and `rerun` applies yours, again with no model calls:

```bash
uv run regret-engine rerun experiments/cafe-or-job-3 --answer enjoy_fit=3
```

If you really lived one of the paths, say how it went. The engine then keeps only simulated people whose life on that path
went like yours and shows them on the other paths. It says so if the model almost never produces a life like yours:

```bash
uv run regret-engine rerun experiments/cafe-or-job-3 --fact personal_savings=250000 --fact day_enjoyment@2022=4 --fact burnout=no
```

A fact is a track's value (today, or `@year`), or `yes`, `no` or a year for an event. A new interactive run asks for these.
For a full report and `lives.html`, give the same options to
`run --reuse FOLDER --out NEW_FOLDER --model-rounds 0 --no-interactive`; that makes no model calls if the last model was
reviewed.

Improve the model of an earlier experiment without paying for its research again:

```bash
uv run regret-engine run --reuse experiments/cafe-or-job-2 --out experiments/cafe-or-job-3 --provider claude-cli
```

Rebuild a report from saved artifacts with `regret-engine report <folder>`. Results so far and known weaknesses are in
[docs/EVALUATION.md](docs/EVALUATION.md).

## What an experiment folder contains

| File | Content |
|---|---|
| `report.md`, `figures/` | Final report |
| `lives.html` | Start here: watch simulated lives unfold one at a time and pile up; opens in any browser, works offline |
| `hypothesis.json` | Formalised hypothesis |
| `research_plan.json` | Generated research questions |
| `evidence.json` | Evidence registry: sources, hashes, quotes, rejected claims |
| `data/`, `documents/`, `extraction/` | Historical datasets, the saved originals, the code that extracted them |
| `simulation/` | Final model spec, program and results; runs with only NumPy and SciPy |
| `sensitivity.json`, `verdict.json` | Sensitivity analysis, reliability decision |
| `model/v1…` | Every model version with its results and review |
| `log.jsonl`, `llm_calls/` | Event log and every prompt and reply |

Text copied from web sources may be copyrighted, so git ignores it: `raw` and `text.txt` in `documents/`, `document` in
`extraction/`, and the research calls in `llm_calls/`. Simulations and reports work without them. To recheck a quote, open
the address in `source.json`; its `sha256` shows whether the page is still the same.

`llm_calls/` and `hypothesis.json` contain whatever you said about yourself.

## Test

```bash
uv run pytest -n 6
```

Tests use invented numbers and a scripted model. Runs on such data are labelled synthetic in the report.
