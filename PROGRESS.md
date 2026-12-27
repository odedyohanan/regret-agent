# Progress

Where the project stands. Read this first when resuming, and update it before stopping (rules in [AGENTS.md](AGENTS.md)).

Last updated: 2026-12-27

## Goal

Show someone the lives they might have had, or might still have, for any choice: country, university, business. An LLM
interviews them, decides what to find out, research agents collect it, and generated code simulates thousands of lives.
The result is a probability of what they have in mind plus a plot of possible lives, or a statement that the evidence is
not good enough. The LLM never states a probability. Mortgage and cities were only one example.

## Plan

| # | Milestone | Status |
|---|---|---|
| 1 | Pipeline from question to report, with evidence checks and sandbox | Done |
| 2 | First experiment: Moscow mortgage, 2018 vs 2021 | Done |
| 3 | Second, unrelated experiment: JLPT N2 | Done |
| 4 | Typical borrower details for the mortgage case | Done |
| 5 | Claude Agent SDK research agents | Done |
| 6 | Whole lives over time, turning points, interview, `lives.html` | Done |
| 7 | Faster and cheaper runs, separate budgets | Done |
| 8 | Ask about personal unknowns that decide a result; `--reuse`, `--answer` | Done |
| 9 | Compare with the real life: facts, `--fact`, only people who went alike | Done |

## Now

`lives.html` was rebuilt after a review from the view of a reader without statistics: one life
unfolds, more pile up beside a chart of endings (inspired by https://www.youtube.com/watch?v=4XuoO_lw-u0), a plain answer
comes first, and several answers give one combined result. The four cafe pages and reports were rebuilt with
`regret-engine report`. They have no plain wording, because their framing predates it; new runs ask the model for it.

`experiments/cafe-or-job-3` (invented person) reuses the evidence of `cafe-or-job-2` and gives a conditional estimate:
54% overall, 29% to 83% by the answer to one question. `experiments/cafe-or-job-real-life` adds invented facts about the
path really lived: 60%, with hardly a narrower range. Details in `docs/EVALUATION.md`. Nothing is in progress.
Everything is committed locally; there is no remote.

`experiments/` and `benchmarks/` are on the author's disk only. On 2026-12-27 they were removed from git and its history,
so commit ids from before then no longer exist. A fresh clone has no saved experiments.

The plain 90% range now uses 2,000 people instead of 200 and is steady to about 1 point (2 for `japanese-n2-agent-sdk`).
Measured that way, `moscow-mortgage` and `japanese-n2-agent-sdk` sit right at the 60-point limit; see "How steady the
ranges are" in `docs/EVALUATION.md`. Saved experiments keep their own runner and results. Reports now warn when a verdict
is within 5 points of that limit; `regret-engine report <folder>` adds the warning to a saved run.

`benchmarks/gpu` (local only) compares the mortgage model in NumPy, Numba, JAX and Rust, on the CPU and the Mac GPU. A full engine run
takes 13.5 s today, 3.0 s with Numba and 0.5 s with Rust on the GPU, with the same outcome for every life compared. On
the heavier `cafe-or-job-3`, Numba takes 9.8 s instead of 22.5 s. The engine uses none of it.

What it did lead to: models are now told in `scenario["report"]` whether the report needs their metrics, and may skip
costly ones otherwise; `runner.py` rejects a model whose lives change with it. A copy of the `cafe-or-job-3` model that
uses the flag runs in about half the time with an identical result.

Two more speedups were checked on the saved models, and neither was added:

- A faster `np.interp` and `np.searchsorted` for evenly spaced tables makes the `moscow-mortgage` model 1.5 times as fast
  (0.55 s instead of 0.83 s for 20,000 lives in both scenarios), with the same outcome for every life. Lookups take at
  most 1% of the time in the other five models, so they would gain nothing.
- Translating a generated model into a GPU program by recording its arithmetic looks possible, but is not worth it yet.
  Written out step by step, a life takes 650 to 55,000 operations. Test programs of that length took 3 s to build at
  20,000 steps and 16 s at 55,000, so loops would have to be kept as loops. Five of the six models also use totals over
  all lives; in `cafe-or-job` and `japanese-n2-agent-sdk` the outcome depends on them. No translator was written.
  Asking the LLM for a function per time step would be simpler to translate, but changes what a model may look like.

## Next

Publish the repository on GitHub. Done: private paths, copied source texts, `experiments/` and `benchmarks/` are out of
the whole history, which was scanned for keys, emails and usernames; the MIT license is added. Left, in this order:

1. The author chooses the GitHub name (`regret-engine` was suggested) and whether the repository starts private.
2. Read README.md as a first-time visitor. It shows no example result now that no experiment is published; a screenshot
   of `lives.html` would help. Say that the person in the cafe example is invented, and give the range with the result.
3. Scan again, because the history may have grown. Both commands should print nothing:

```bash
git log --all --name-only --format= | grep -E '^(experiments|benchmarks)/'
```

```bash
git grep -nIE '/Users/[a-z]|sk-ant-|BEGIN [A-Z ]*PRIVATE KEY' $(git rev-list --all) -- ':!PROGRESS.md'
```

4. Run the tests and ruff, then create the repository and push, only when the author says so.

After that, most useful: a live run on another kind of choice, such as countries or universities, by someone who answers
about their own life. It would also test the parts under "Not verified".

```bash
uv run regret-engine run "What if ..." --provider claude-cli
```

## Not verified

- The README's clone-and-setup steps on a fresh machine, asking Claude Code to run the engine, and Linux.
- The plain wording for the page (`title`, `told`, `untold`, `outcome_told`): no live framing has filled it in yet. Tried
  only with wording written by hand. Nobody from the intended audience has tried the page.
- Answering the deciding questions in the terminal during a live run: tests only. `rerun --answer` was used on real data.
- Facts found by the interview and framing prompts in a live run, and the terminal questions about the real path: tests
  with scripted replies only. `--fact` was used on the real cafe model.
- The new prompt rules about shared luck and `scenario["report"]`: no model has been written under them yet.
- The `anthropic` and `openai` providers, and Brave search, have never made a real call.
- Live estimate of output tokens in Agent SDK sessions: unit test only.
- The shared limit on sandboxed processes in a live run: a test, and 166 saved documents converted again.

## Ideas, not agreed

- The range for people who went like the real life still uses about 200 people when such lives are rare.
- Let an interrupted run resume.
- Limit the time of a research session.
- Rerun the mortgage experiment with the new evidence on how long loans last, which was a gap in the first run.

## Log

- 2026-12-24: Built the engine, ran both experiments, added the typical borrower and the Agent SDK researchers. Stopped
  the full live run partway. Added this file and AGENTS.md.
- 2026-12-25: Completed live runs with Agent SDK researchers. Fixed lost findings at the token limit and token
  undercounting; downloads now run three at a time.
- 2026-12-25: Reworked the engine around whole lives after the user said it was too narrow. Ran the cafe question live.
  Measured where time and tokens go.
- 2026-12-25: Built milestone 7 and reran the cafe question; found that unknown personal fit drives the range.
- 2026-12-25: Built milestone 8 and got the first conditional answer to the cafe question.
- 2026-12-25: Built milestone 9, checked it against exact answers, and tried it on the cafe model with invented facts.
- 2026-12-25: Made the plain 90% ranges steadier and found two saved verdicts sitting on the limit. Added a
  close-call warning.
- 2026-12-25: Prepared the repository for publishing: history rewritten without private paths or copied source texts, which
  stay on the author's disk and are ignored by git. Not pushed.
- 2026-12-26: Compared Python, JAX and Rust versions of the mortgage model on the CPU and the Mac GPU, in `benchmarks/gpu`,
  and tried Numba on the cafe model. Added `scenario["report"]`, so that models can skip unused metrics.
- 2026-12-26: Profiled CPU use. A simulation keeps 3 to 4 cores busy for 2 to 93 s; waiting for the model costs almost
  nothing. Sandboxed processes now share one limit of three and run at low priority, and the number check reads each
  distinct number once: 4.8 s of CPU instead of 17.2 s over the documents of `cafe-or-job-2`, with identical results.
- 2026-12-27: Checked a faster table lookup and automatic GPU translation on six saved models. Neither was added.
- 2026-12-27: Reviewed `lives.html` as a reader without statistics and rebuilt it around single lives that unfold and pile up.
- 2026-12-27: Took `experiments/` and `benchmarks/` out of git and its history before publishing, and added the MIT
  license. Not pushed.
