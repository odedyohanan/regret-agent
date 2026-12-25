# Prototype evaluation

Question: is model construction dynamic, or does the engine only handle one kind of problem?

Two hypotheses were run on live public data, as of 2026-12-24, with the same engine code paths and prompts for modelling.

| | [Mortgage in Moscow](../experiments/moscow-mortgage/report.md) | [Passing JLPT N2](../experiments/japanese-n2/report.md) |
|---|---|---|
| Structure the model chose | Month-by-month loan balance, competing risks (full payoff, refinancing), income limit | Exam-by-exam attempts, study hours against hours needed, hazard of quitting |
| Fitted from data | Response of early repayment to deposit rates; Moscow-to-Russia rate and term gaps | Exam turnout rate |
| Observed history used as input | Monthly rates, terms, debt, early repayments, wages | Sittings held, including pandemic closures |
| Model versions | 3 (revise, revise, accept) | 2 (revise, accept) |
| Result, counterfactual vs actual | 67% vs 32% | 12% vs 3% |
| 90% range over everything unknown | 11% to 100% | 0% to 56% |
| Same, personal facts held at typical values | 43% to 100% | 0% to 17% |
| Verdict | Conditional | Conditional |
| Rerun with the same seed | Identical | Identical |

The programs share no structure beyond the `simulate()` interface, and a test asserts that the engine source contains no
terms from the first domain. So model construction is dynamic across these two. Two cases do not establish generality.

## A complete run on a local Claude login

The language question was run again on 2026-12-25 with `--provider claude-cli`, so every call was a separate, real model
call and each research question had its own Claude Agent SDK session. [Report](../experiments/japanese-n2-agent-sdk/report.md).

| | Bridge run | Agent SDK run |
|---|---|---|
| Counterfactual vs actual | 12% vs 3% | 13% vs 5% |
| 90% range over everything unknown | 0% to 56% | 0% to 64% |
| Same, personal facts held at typical values | 0% to 17% | 0% to 51% |
| Verdict | Conditional | Conditional |
| Rerun with the same seed | Identical | Identical |

It used 760,000 tokens (cache reads not counted) and 35 minutes, 26 of them in one research session. The three sessions
recorded 81 verified items, including official N2 results for each sitting from December 2020 to December 2025.

- Similar averages from two separately built models are mildly reassuring, not proof: both rest on the same kinds of
  assumption, and the ranges differ a lot.
- 21 of the 42 parameters are assumptions. No source gives the chance of passing by hours studied.
- The reviewer had the model's persistence raised from what the course data implied (roughly 15-20% still studying after
  three years) to an assumed 50%. That is explained in the report, but it moved the model away from its evidence.

An earlier attempt the same day, with smaller token limits and before the fix below, gave 4% vs 1% from incomplete
evidence. It is not kept in `experiments/`.

## How the model was called in the first two runs

No API key or valid `claude` login was available, so both runs used the `bridge` provider with Claude subagents answering
the prompts. They were told to use only the prompt. This differs from stateless API calls:

- One agent answered all research threads of an experiment, so findings could leak between tasks.
- In the language run the same agent wrote and reviewed the model, so its "accept" is weak evidence. In the mortgage run
  the reviewer was a separate agent.
- The `anthropic` and `openai` providers have not completed a real call.

## What the runs exposed

Fixed, and covered by tests where practical:

- Verification rejected genuine spreadsheets because comma-separated cells were read as one number. The first mortgage run
  was stopped and restarted after this fix. The language run was not affected.
- Bing's RSS feed returned irrelevant pages and parallel agents hit Wikipedia's rate limit. Search now uses throttled
  Wikipedia and Crossref, plus Brave when `BRAVE_API_KEY` is set (that path is untested). The language run predates this.
- The sandbox allowed listing the names of files in the home folder.
- Agent SDK sessions stopped by the token limit lost all their single-number findings, which are reported only at the end.
  Near its limits an agent may now only finish. This worked in a live session with a tight limit.
- Session tokens were undercounted while running, because the SDK reports output length only at the end. The engine now
  estimates it from the text. Added after the run above and covered by a unit test, not yet by a live run. The step
  counts in that run's log are too high for a related reason.

Open:

- **Search is the weakest part of the built-in loop.** Without a search key, its agents mostly reach sources they already
  know. Agent SDK sessions have real web search.
- **Research time is not limited**, only tokens and turns. One session took 26 minutes, mostly downloading.
- **Verification covers numbers, not meanings.** A real number with the wrong label passes. This happened: American Sign
  Language is labelled "Language" in the language run's enrolment data.
- **Calibration is not validation.** In the mortgage run a multiplier was added after the reviewer compared simulated with
  observed early repayment, so that check no longer tests the model independently.
- **The world-uncertainty limit (60 points) is a judgement.** The mortgage result, at 57 points, only just avoids
  "insufficient evidence".
- Parallel tasks do not share documents or findings.
