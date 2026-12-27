# Regret Engine: minimal architecture

## What the references contribute

| Reference | What was read | Pattern reused | Left out, and why |
|---|---|---|---|
| [BoxLM](https://arxiv.org/abs/2402.17879) | About half the paper verbatim, the rest summarised | The LLM only *proposes* programs. A library executes them. A separate critic returns natural-language criticism that drives the next proposal. | ELPD-LOO ranking of many candidates. A personal counterfactual has no dataset of repeated outcomes to score a likelihood on. |
| [ModelSMC](https://arxiv.org/abs/2602.18266) | About a sixth verbatim, the rest summarised | The model's ancestry is kept, and the critic returns a structured diagnosis (severity, location, fix). | Particle resampling. The weights need a marginal likelihood, which does not exist here (same reason). |
| [AgentBayes](https://alexfarhang.github.io/agentbayes) | Project page, and the preprint's method section | Data and samples stay in the sandbox. Agents exchange compact structured reports. Runtime failures go to a repair step. | A persistent multimodal REPL. |
| [AuditForecast](https://aclanthology.org/2026.findings-emnlp.1608/) | Abstract and the method up to Stage 2 | A committed quantitative model drives retrieval, and the path from evidence to number is explicit. | LLM-assigned odds multipliers. These are numbers from the LLM, which this project forbids. |
| [Sentence-to-Model](https://doi.org/10.1145/3722212.3725134) | **Not the paper** (ACM returned 403). Only a [third-party summary](https://rmarcus.info/dbscholar/papers/h1ea6a751ef483c4d). | Budgeted explore, prioritise, extract, model stages. | Everything else, since it could not be checked. |

## Pipeline

```
question
   │  interview   LLM ↔ user: what they picture, what "better" means, the facts that matter (optional)
   │  frame       LLM → Hypothesis (scenarios, timeline, tracks, events, measurable outcome, personal inputs)
   │  plan        LLM → ResearchPlan (questions generated for this hypothesis)
   │  research    one agent per question, in parallel: search / fetch / grep / links / extract / finish
   │              → EvidenceRegistry + data/*.csv, checked mechanically
   │  model       LLM → ModelSpec + model.py     ─┐
   │  validate    static checks, no LLM           │ repair / revise,
   │  simulate    sandboxed Monte Carlo           │ bounded rounds
   │  critique    LLM → Critique                 ─┘ (may ask for more research)
   │  verdict     fixed rules, no LLM: estimate / conditional_estimate / insufficient_evidence
   ▼  report + lives.html
```

This is one Python process with plain functions. Every step except research is a single call to
`LLM.complete(system, prompt, schema)`.

## Lives, not end points

The framing step chooses, for each question, up to four *tracks* (sides of a life followed over time) and up to six
*events* (turning points). The generated program returns a path per track and a date, or never, per event, for every
simulated life. `runner.py` rejects missing or malformed paths and computes the quantiles, the share of lives with each
event by each date, and a 90% range for each event.

Most of a run measures ranges and sensitivities, which need the lives but not the metrics. In those calls
`scenario["report"]` is false, and the program may skip metrics that are costly to compute. `runner.py` simulates a batch
both ways and rejects a program whose lives differ. Programs from before this flag ignore it and work as they did.

Life number *i* has the same traits and the same stream of random draws in every scenario. `lives.html` shows both side by
side. Which luck the paths share is the model's assumption, not something data can show. The model prompt asks for luck
that would find the person anywhere to be shared, and for the rest to have draws of its own.

`lives.html` is written for someone who knows no statistics. It starts with one typical life; more are added one, ten or
all at a time, and the pile of endings grows beside them. The wording comes from the framing step (`title`, `told`, `untold`,
`outcome_told`); experiments without it fall back to names. All numbers come from the engine or from counting saved lives:
one answer about the person uses the engine's figure and range, several together are counted among the 5,000 saved lives,
given in tenths without a range. Below 40 effective matches the least influential answer is left out, and the page says which. Without a verdict the page gives no probability.

The timeline may run past today. Then the later part is a projection, marked "now" in the plots.

## Research agents

There are two interchangeable kinds, sharing the same tools, evidence checks and output:

- `ResearchAgent` (`research.py`) is a loop around `LLM.complete`. It works with any provider.
- `SdkResearchAgent` (`sdk_research.py`) is a Claude Agent SDK session, which decides its own steps.

An SDK session gets only the built-in `WebSearch` and the engine's own tools (`fetch`, `grep`, `links`, `extract`,
`finish`), served from inside the engine process. It has no shell, no file access and none of your Claude Code settings.
Search results are leads only: the single way to record evidence is through the engine's tools, which check it against a
saved document. A failed claim is returned once for correction, then recorded as rejected.

Each session has its own token allowance, so one cannot starve another. Once 80% of it or all but three turns are used, a
hook refuses every tool except `finish`. The session is cut off at 125%. If that happens while it is correcting refused
claims, the claims that did pass are kept.

Sessions use Claude Sonnet by default, because the engine catches false claims whichever model makes them. Everything
else uses Claude Opus.

Sessions also count against the total token budget. Tokens read from the prompt cache are not counted, so the figure is lower
than the total the model processed. Transcripts are saved in `llm_calls/`.

The SDK is used for research only. Framing, modelling and critique need one structured answer each, with no tools.

## How each principle is enforced

| Principle | Mechanism |
|---|---|
| The LLM is not a probability generator | No schema has a field for the answer. The probability is computed only in `runner.py`. |
| Not domain-specific | Engine code contains no domain terms (a test checks this). Domain content exists only in LLM output. |
| Traceable parameters | Each parameter is `definition`, `personal`, `evidence`, `estimated` or `assumption`. `evidence` must cite verified items whose value is consistent with the distribution. `estimated` must be computed from a cited dataset by generated code. |
| No hidden numbers | A static check rejects numeric literals in model code, apart from unit constants. |
| No fabricated statistics | A scalar finding needs a verbatim quote that is found in the saved document and contains the value. Datasets are produced by running extraction code on the saved document. Failures stay in the registry as rejected and cannot be cited. |
| History is observed, not simulated | Datasets reach the model as `data`. Rows dated after the as-of date are rejected. |
| Explicit dependencies | Dependency edges must form a DAG over declared names. Parameter correlations use a Gaussian copula. Structural dependence lives in the code. |
| Data stays out of the LLM context | Documents and CSVs live on disk. The LLM sees previews, grep hits and summary statistics. |
| Tested against a real life | Facts about the path really lived never reach a model prompt and are compared with the simulation. |
| It can decline | See below. |

## Two kinds of uncertainty

Each parameter is tagged `aleatory` (luck) or `epistemic` (we do not know). A nested simulation draws the epistemic
parameters in an outer loop, which gives a distribution over the *probability itself*. The verdict rules use its 90% width:

The outer loop draws 2,000 people with 100 lives each, and the spread that is only simulation noise is removed. For the
same work, many people with few lives place the ends of a range better than the reverse, but below about 100 lives each
the ends get distorted. If few lives meet the condition, each person gets more lives and there are fewer people.

- Not knowing the world: too wide with personal inputs held at their medians → `insufficient_evidence`, no headline number.
- Not knowing the person: unknown personal inputs move the answer a lot → `conditional_estimate`, shown by input value.

Some unknowns appear only once a model exists: a taste or a talent that no source can settle, yet decides the result. The
model may attach a question to such an assumption (`ask`), with answers that split its range. The rules then treat it as
not knowing the person. The runner reports the probability for each answer, taken from the same simulated lives, so the
answers add up to the overall figure. In a terminal the engine asks, cuts the range to the chosen part and simulates
again. No LLM turns an answer into a number. Limits on misuse: only assumptions qualify, at most four, every answer must
cover at least 3% of the range, and the critic checks that the question really is about the person. Where one answer ends
and the next begins remains the model's assumption.

## Checking against the real life

If the person lived one of the paths, what they say about it becomes `facts`: values of tracks and events in that scenario.

1. Facts are kept out of the planning, modelling and review prompts, so the model cannot be fitted to them. They are used
   only on the final model.
2. The runner shows where each fact falls among lives simulated without it.
3. It weights simulated lives by how closely their real path matches (Gaussian closeness: typically within 10% of the
   simulated 5-95% spread, or 2% of the stated number; half a year for dates), then redraws people by weight. Traits and
   shared luck implied by the facts carry over to the other paths.
4. The 90% range is computed again: for each matching person, the chance over new luck that also agrees with the facts.
   People who match rarely get more lives, because leaving them out would make the range too narrow, and the part of the
   spread that is only simulation noise is removed.

Fewer than 400 effective matches among up to 1.2 million lives gives `insufficient_evidence`. Matching narrows only what
the facts bear on; it does not show that the model's causes are right. If this step fails or takes too long, the run keeps
its uncalibrated result and says so.

## Close calls

If the width that decides between an estimate and none is within 5 points of the limit, and nothing else blocks the
estimate, the report, `lives.html` and the terminal say so. The status itself does not change.

## When it declines

Too many critical research questions left unanswered, or an unresolved fatal criticism, also gives `insufficient_evidence`.

The critic is not shown the headline probability, so refinement cannot steer towards a preferred answer.

## Budgets

Research may use 60% of the tokens: 70% of that in the first round, the rest for questions the critic adds, split evenly
between the sessions of a round. A revision is refused if less than 15% of all tokens would be left, so that a revised
model can still be reviewed. Without that, the last reviewed version stands. A model that fails its own plausibility checks
gets another round even if the critic accepts it.

`--reuse` starts a new experiment from the framing, evidence and models of an earlier one, and only improves the model.

A model has at most 60 parameters. Revisions and repairs are returned as edits to the code and spec, not as a new program.

Moving one parameter at a time was about 90% of the simulation work, so it uses 4,000 lives per point instead of 20,000.
This part and the nested simulation are spread over up to four processes; the number of processes does not affect results.

## Sandbox

Generated code passes an import allowlist and then runs in a separate process with no network, no view of the home
directory, writes limited to its own folder, and CPU and time limits. This uses `sandbox-exec` on macOS and `bwrap` on
Linux. If neither exists the engine refuses to run unless `--unsafe-no-sandbox` is passed.

At most three such processes run at once, whatever the number of agents, and at low priority. Agents mostly wait for the
model, but the documents they fetch are parsed on this machine: with a limit per agent, 18 conversions could run together
and keep over 7 cores busy. A simulation counts as one process, although it uses up to four itself.
