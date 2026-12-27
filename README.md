# Regret Engine

Simulates the lives you might have had, or might still have. Ask about any fork: one country or another, one university
or another, a business or a job. The engine interviews you, decides what needs to be known, sends research agents to find
it, writes a simulation for that specific question and runs it thousands of times. You get a page where possible lives
unfold one by one, and the probability of what you have in mind.

The LLM never states a probability. It plans the research and writes the program; a sandboxed Monte Carlo run produces
the numbers. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and what it borrows from the literature.

Current status and next steps are in [PROGRESS.md](PROGRESS.md).

## See a result without running anything

![Simulated cafe lives piling up, with how it works and example questions](docs/demo/cafe.gif)

The person is invented. The cafe life comes out better in 54% of simulated lives, but over everything unknown the range is
6% to 96%, and one question about the person (how they feel about serving people all day) moves it from 29% to 83%.

For the interactive page, open [docs/demo/cafe-lives.html](docs/demo/cafe-lives.html) and press **Download raw file**
(GitHub shows only its source), then open the file in a browser. It works offline.

## Requirements

- **[Claude Code](https://code.claude.com/docs), installed and logged in.** The engine is built and tested with Claude: it
  calls your `claude` command and uses the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk) for research.
  Runs count against your Claude plan.
- **[uv](https://docs.astral.sh/uv/) and git.** uv installs the Python libraries at the versions in `uv.lock`, in a
  local `.venv`. It needs Python 3.11 or newer and by default downloads one if you have none.
- **macOS, or Linux with [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`).** Code written by the model
  runs in a sandbox. Only macOS has been used so far. Windows is not supported.

## Setup

```bash
git clone https://github.com/odedyohanan/regret-agent.git
```

```bash
cd regret-agent
```

```bash
uv sync --extra agent-sdk
```

## Run

From a terminal:

```bash
uv run regret-engine run "What if I had quit my job in 2019 and opened my own cafe? Would my life be better?" --provider claude-cli
```

The engine first asks what a better life means to you, then for the facts that matter most. Skip anything you like: it is
treated as unknown and shown as such. `--no-interactive` turns the questions off; `--context "..."` and
`--input name=value` give facts directly.

Or from inside Claude Code: open the repository there and ask, for example:

```text
Run the regret engine with --provider claude-cli, in the background, on: "What if I had moved to Berlin in 2020?"
About me: ...
```

There is no interview this way, so put what matters about you in the request; Claude can pass it on with `--context`. For
the interview, use a terminal.

## Limits

- **Time and usage.** Recorded full runs took 34 to 41 minutes and 0.76 to 1.76 million tokens (cache reads not counted).
  The default cap is 2 million tokens (`--tokens`).
- **Results are rough.** The 90% ranges are often wide, and some runs end with "insufficient evidence". Many parameters
  are assumptions, and the checks cover numbers, not whether they mean what the model takes them to mean. See
  [docs/EVALUATION.md](docs/EVALUATION.md).
- **Not advice.** Do not base financial, career or other major decisions on a result.
- **Privacy.** What you say about yourself is sent to the model and saved in the run's folder.

## Providers

| `--provider` | Needs | Tried |
|---|---|---|
| `claude-cli` | a logged-in `claude` command | Yes |
| `bridge` | `--bridge-dir`; prompts and answers are exchanged as files, so any agent or person can be the model | Yes |
| `anthropic` (the default if you give none) | `uv sync --extra anthropic`, then `ant auth login` or `ANTHROPIC_API_KEY` | No real call yet |
| `openai` | `--model`, and `OPENAI_BASE_URL` / `OPENAI_API_KEY` for any compatible server | No real call yet |

### Who does the research

The engine asks the model to write research questions for your hypothesis and gives each one to its own agent.
`--researcher` picks the kind of agent:

| `--researcher` | What it is | Search |
|---|---|---|
| `agent-sdk` | One Claude Agent SDK session per question | Claude's web search |
| `loop` | A small built-in loop that works with any provider | Wikipedia and academic papers, plus the web if `BRAVE_API_KEY` is set (untested) |

The default, `auto`, uses `agent-sdk` with `--provider claude-cli` and `loop` otherwise. `--agent-turns` limits each
session and `--agent-model` changes its model (Claude Sonnet by default). Both kinds of agent face the same evidence
checks.

Budgets (`--tokens`, `--max-tasks`, `--research-steps`, `--simulations`, `--seed` and others) are listed by
`regret-engine run --help`.

Each run is saved in its own folder under `experiments/`, or in the one given with `--out`. In the commands below, replace
`experiments/my-run` with that folder, and the names in capitals with names from its report. Check that a finished
experiment reproduces exactly, or try another seed with `--seed`:

```bash
uv run regret-engine rerun experiments/my-run
```

Try personal details on a finished experiment, with no model calls:

```bash
uv run regret-engine rerun experiments/my-run --input NAME=15
```

Some results turn on something only you can judge. The report then lists the question and the probability for each answer,
and `rerun` applies yours, again with no model calls:

```bash
uv run regret-engine rerun experiments/my-run --answer NAME=3
```

If you really lived one of the paths, say how it went. The engine then keeps only simulated people whose life on that path
went like yours and shows them on the other paths. It says so if the model almost never produces a life like yours:

```bash
uv run regret-engine rerun experiments/my-run --fact SAVINGS=250000 --fact ENJOYMENT@2022=4 --fact BURNOUT=no
```

A fact is a track's value (today, or `@year`), or `yes`, `no` or a year for an event. A new interactive run asks for these.
For a full report and `lives.html`, give the same options to
`run --reuse FOLDER --out NEW_FOLDER --model-rounds 0 --no-interactive`; that makes no model calls if the last model was
reviewed.

Improve the model of an earlier experiment without paying for its research again:

```bash
uv run regret-engine run --reuse experiments/my-run --out experiments/my-run-2 --provider claude-cli
```

Rebuild a report from saved artifacts with `regret-engine report <folder>`. Results so far and known weaknesses are in
[docs/EVALUATION.md](docs/EVALUATION.md).

## Faster simulations: Rust on the GPU

As an experiment, one generated model (the Moscow mortgage) was translated by hand to Rust and to a Mac GPU shader, and
compared on an Apple M3 Pro. A complete engine run:

| Version | Seconds | Against today |
|---|---|---|
| NumPy, 4 processes (what the engine does) | 13.5 | 1x |
| Numba | 3.0 | 4.5x |
| Rust, all CPU cores | 2.8 | 4.9x |
| Rust, GPU | 0.53 | 25x |

The simulation step alone, for 20,000 lives, was about 370 times faster on the GPU (1.4 ms against 512 ms). No life
compared changed its outcome, though the GPU uses 32-bit numbers. This is one model on one computer. The engine does not
use any of it, and the benchmark code is not published.

## What could be done next

- **More kinds of choices.** Countries and universities have not been run yet.
- **Speed.** Have models written so that they can run as compiled or GPU code; today each would need translating by hand.
- **More providers and systems.** Make real runs with the `anthropic` and `openai` providers, Brave search and Linux.
- **Runs.** Resume an interrupted run, and limit the time of a research session.
- **Real lives.** Narrow the range for people who went like your real life, when such lives are rare.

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

Git ignores the whole `experiments/` folder. It contains text copied from web sources, which may be copyrighted, and
`llm_calls/` and `hypothesis.json` contain whatever you said about yourself.

## Test

```bash
uv run pytest -n 6
```

Tests use invented numbers and a scripted model. Runs on such data are labelled synthetic in the report.

## License

[MIT](LICENSE)
