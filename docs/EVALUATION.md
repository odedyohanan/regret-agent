# Prototype evaluation

The experiment folders named here are not published, because they contain text copied from sources. A new run of the same
question does its own research and writes its own model, so its numbers will differ.

Question: is model construction dynamic, or does the engine only handle one kind of problem?

Two hypotheses were run on live public data, as of 2026-12-24, with the same engine code paths and prompts for modelling.

| | Mortgage in Moscow (`moscow-mortgage`) | Passing JLPT N2 (`japanese-n2`) |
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
call and each research question had its own Claude Agent SDK session. Experiment: `japanese-n2-agent-sdk`.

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
evidence. It was not kept.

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

## Cafe or office job (life paths)

An invented person in Krakow, two runs with the same answers, 2026-12-25. Both verdicts: insufficient evidence.

| | `cafe-or-job` | `cafe-or-job-2` |
|---|---|---|
| Limits | 1.1M tokens, shared | 2M tokens, separate allowances |
| Tokens, time | 1.22M, 41 min with the interview | 1.76M, 34 min without an interview |
| Research | 1 of 3 critical questions in the first round found nothing; follow-ups had no budget | all 8 questions partly answered |
| Verified evidence | 132 after the first round | 171 |
| Model versions, reviews | 2, 1 | 3, 3 (accepted) |
| Parameters | 139, version 2 | 60 |
| One simulation | about 2 minutes | 5 to 8 seconds |
| Range for one fixed person | 12% to 91% | 13% to 95% |

- The second run reproduces exactly; another seed moves the probability from 54.2% to 53.8%.
- It fails one of its own checks narrowly: 44.2% of cafes open after two years, against at least 45%.
- Two assumptions about how well cafe life suits this person move the probability by 39 and 32 points. No public data can
  settle them. As an experiment outside the engine, counting them as differences between lives instead of ignorance
  narrows the 90% range over all unknowns from 8-96% to 27-78%.
- Revisions by edits still took 290 and 368 seconds, so they saved less time than expected.
- "Stayed employed" shows 0% because the outcome compares the cafe life with that same life.

### With questions about the person: `cafe-or-job-3`

Continues the model of `cafe-or-job-2` on the same evidence: 10 minutes, 743k tokens, no new research. Verdict:
conditional estimate. All checks pass with every earlier range unchanged; a wrong demand formula was the cause of the
early closures.

- Overall 54%, 6% to 96% over everything unknown. Another seed gives 53.7%.
- By how whole days of serving people felt: 29%, 43%, 66%, 83%. By how free the person felt with fixed hours: 26% to 79%.
- With the lowest, second, third and highest answer to both: 20%, 39%, 70%, 84%.
- **It passes narrowly.** With personal unknowns held at typical values the range is 29% to 88%, 59 points wide; the limit
  is 60.
- The questions are sensible proxies, but the link from an answer to a range of the parameter is assumed.
- "Better" counts any difference. In about a third of lives the two paths differ by less than a quarter of a point.

### Checked against a real life: `cafe-or-job-real-life`

The model of `cafe-or-job-3`, with five **invented** facts for the invented person: 250,000 PLN saved today, freedom 5
today, day enjoyment 4 in 2022, no burnout, a new office job in 2021. No model calls, 1 minute 40 seconds.

- The model can produce this life: about 2,572 effective matches among 1.2 million. The enjoyment figure is the unusual
  one; 6% of simulated lives lie below it.
- People like this: 60% (7% to 99%), against 54% (6% to 96%) for everyone. **The facts hardly narrow the range**, because an
  office life says little about how cafe life would suit someone. The questions about the person matter far more: 20% to
  94% by the answer about serving people.
- With personal unknowns held, the range is 36% to 96%, just inside the 60-point limit. Its ends carry sampling error of
  up to about 5 points, so this verdict could go either way with another seed.
- Savings of 900,000 PLN, far outside the simulated 202,000 to 352,000, are refused as a life the model does not produce.

Other seeds give 60% and 61%, but widths of 63 and 58 points with personal unknowns held, so the verdict really is a toss-up.

The method itself was checked on small models with a known exact answer. Average probabilities agree within 1 point and
the ends of the ranges within 5. That check exposed an error in the first version: it dropped people who rarely match, so
the low end came out as 60% instead of 46%.

## How steady the ranges are

The saved experiments drew each 90% range from 200 people. New runs use 2,000 and remove simulation noise. Typical error
of the ends of a range over 8 to 12 seeds, in points, against a reference of 12,000 people:

| Model | Personal unknowns | Before (low, high) | Now (low, high) |
|---|---|---|---|
| `cafe-or-job-3` | drawn | 2.1, 0.7 | 0.9, 0.3 |
| `cafe-or-job-3` | held | 2.3, 1.2 | 0.6, 0.3 |
| `moscow-mortgage` | drawn | 1.8, 0.1 | 0.5, 0.0 |
| `moscow-mortgage` | held | 2.7, 2.9 | 0.8, 0.8 |
| `japanese-n2-agent-sdk` | drawn | 0.1, 4.8 | 0.0, 2.1 |
| `japanese-n2-agent-sdk` | held | 0.1, 4.8 | 0.0, 1.8 |

What this changes for the saved results, which are kept as they ran (width with personal unknowns held; the limit is 60):

- `moscow-mortgage`: 57 points as saved, 59 to 61 now. **It sits on the limit**, so its conditional estimate could as well
  have been "insufficient evidence".
- `japanese-n2-agent-sdk`: 51 as saved, 57 to 61 now. The same holds.
- `cafe-or-job-3`: 59 as saved, 57 to 59 now. It passes, still narrowly.
- `cafe-or-job-2` and `japanese-n2`: same side of the limit as before.

The reports of `moscow-mortgage`, `cafe-or-job-3` and `cafe-or-job-real-life` now carry a "Close call" warning. The report
of `japanese-n2-agent-sdk` does not, because its saved width of 51 is not near the limit; a new run would be flagged.

Ranges for people who went like a real life still use as few as 200 people when such lives are rare, and stay rougher.
