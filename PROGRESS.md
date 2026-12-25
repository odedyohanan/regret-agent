# Progress

Where the project stands. Read this first when resuming, and update it before stopping (rules in [AGENTS.md](AGENTS.md)).

Last updated: 2026-12-25

## Goal

Answer "what if I had done X instead?" with a simulation built for that question from real historical data, or say the
evidence is not good enough. The LLM never states a probability.

## Plan

| # | Milestone | Status |
|---|---|---|
| 1 | Pipeline from question to report, with evidence checks and sandbox | Done |
| 2 | First experiment: Moscow mortgage, 2018 vs 2021 | Done |
| 3 | Second, unrelated experiment: JLPT N2 | Done |
| 4 | Typical borrower details for the mortgage case | Done |
| 5 | Claude Agent SDK research agents | Done |

## Now

All five milestones are done. A complete run on the local Claude login worked: `experiments/japanese-n2-agent-sdk`,
13% vs 5%, conditional. Results and weaknesses are in `docs/EVALUATION.md`. Nothing is in progress.

## Next

Nothing agreed. Pick from "Ideas" below.

## Not verified

- The `anthropic` and `openai` providers, and Brave search, have never made a real call.
- Live estimate of output tokens in Agent SDK sessions: unit test only.

## Ideas, not agreed

- Let an interrupted run resume.
- Limit the time of a research session.
- Rerun the mortgage experiment with the new evidence on how long loans last, which was a gap in the first run.

## Log

- 2026-12-24: Built the engine, ran both experiments, added the typical borrower and the Agent SDK researchers. Stopped
  the full live run partway. Added this file and AGENTS.md.
- 2026-12-25: Completed live runs with Agent SDK researchers. Fixed lost findings at the token limit and token
  undercounting; downloads now run three at a time.
