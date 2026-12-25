# Progress

Where the project stands. Read this first when resuming, and update it before stopping (rules in [AGENTS.md](AGENTS.md)).

Last updated: 2026-12-25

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

## Now

`experiments/cafe-or-job-3` (invented person) reuses the evidence of `cafe-or-job-2` and gives a conditional estimate:
54% overall, 29% to 83% by the answer to one question. Details in `docs/EVALUATION.md`. Nothing is in progress. Nothing
since the first commit is committed.

## Next

Nothing agreed. Most useful: calibrate on the real life (see Ideas), and try a choice between countries or universities.

## Not verified

- Answering the deciding questions in the terminal during a live run: tests only. `rerun --answer` was used on real data.
- The `anthropic` and `openai` providers, and Brave search, have never made a real call.
- Live estimate of output tokens in Agent SDK sessions: unit test only.

## Ideas, not agreed

- Calibrate on the real life: keep only simulated people whose lives match what really happened, then show them on the
  other path.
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
