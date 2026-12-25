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
question + profile
   │  frame       LLM → Hypothesis (measurable outcome, scenarios, variables, personal inputs)
   │  plan        LLM → ResearchPlan (questions generated for this hypothesis)
   │  research    one agent per question, in parallel: search / fetch / grep / links / extract / finish
   │              → EvidenceRegistry + data/*.csv, checked mechanically
   │  model       LLM → ModelSpec + model.py     ─┐
   │  validate    static checks, no LLM           │ repair / revise,
   │  simulate    sandboxed Monte Carlo           │ bounded rounds
   │  critique    LLM → Critique                 ─┘ (may ask for more research)
   │  verdict     fixed rules, no LLM: estimate / conditional_estimate / insufficient_evidence
   ▼  report
```

This is one Python process with plain functions. Every step except research is a single call to
`LLM.complete(system, prompt, schema)`.

## Research agents

There are two interchangeable kinds, sharing the same tools, evidence checks and output:

- `ResearchAgent` (`research.py`) is a loop around `LLM.complete`. It works with any provider.
- `SdkResearchAgent` (`sdk_research.py`) is a Claude Agent SDK session, which decides its own steps.

An SDK session gets only the built-in `WebSearch` and the engine's own tools (`fetch`, `grep`, `links`, `extract`,
`finish`), served from inside the engine process. It has no shell, no file access and none of your Claude Code settings.
Search results are leads only: the single way to record evidence is through the engine's tools, which check it against a
saved document. A failed claim is returned once for correction, then recorded as rejected.

Once 80% of the research tokens or all but three turns are used, a hook refuses every tool except `finish`, so findings
are reported before the session is cut off.

Sessions count against the same token budget. Tokens read from the prompt cache are not counted, so the figure is lower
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
| It can decline | See below. |

## Two kinds of uncertainty

Each parameter is tagged `aleatory` (luck) or `epistemic` (we do not know). A nested simulation draws the epistemic
parameters in an outer loop, which gives a distribution over the *probability itself*. The verdict rules use its 90% width:

- Not knowing the world: too wide with personal inputs held at their medians → `insufficient_evidence`, no headline number.
- Not knowing the person: unknown personal inputs move the answer a lot → `conditional_estimate`, shown by input value.

Too many critical research questions left unanswered, or an unresolved fatal criticism, also gives `insufficient_evidence`.

The critic is not shown the headline probability, so refinement cannot steer towards a preferred answer.

## Sandbox

Generated code passes an import allowlist and then runs in a separate process with no network, no view of the home
directory, writes limited to its own folder, and CPU and time limits. This uses `sandbox-exec` on macOS and `bwrap` on
Linux. If neither exists the engine refuses to run unless `--unsafe-no-sandbox` is passed.
