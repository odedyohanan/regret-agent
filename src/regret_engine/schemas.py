"""Structured messages exchanged between stages, and the artifacts they are saved as."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,59}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Hypothesis -------------------------------------------------------------


class PersonalInput(Strict):
    """Something only the user knows. Numeric; encode yes/no as 0/1 and dates as decimal years."""

    name: Identifier
    description: str
    unit: str
    why_it_matters: str
    value: float | None = Field(None, description="Only if the user stated it; otherwise null. Never guess.")
    stated_as: str | None = Field(None, description="The user's own words that give the value")


class Scenario(Strict):
    name: Identifier
    description: str
    role: Literal["counterfactual", "comparison"]
    settings: dict[Identifier, float] = Field(
        default_factory=dict,
        description="Numeric facts that define the scenario, taken from the question (e.g. a decision date)",
    )


class Variable(Strict):
    name: Identifier
    description: str
    kind: Literal["personal", "historical", "uncertain", "derived", "constraint"]
    depends_on: list[Identifier] = Field(default_factory=list)


class Hypothesis(Strict):
    question: str
    outcome: str = Field(description="Precise, measurable, yes/no at the as-of date")
    success_criterion: str = Field(description="The exact comparison that decides yes or no")
    population_condition: str | None = Field(
        None, description="Event the probability is conditional on, if the question presupposes one"
    )
    as_of: str
    scenarios: list[Scenario] = Field(min_length=2, max_length=4)
    variables: list[Variable] = Field(min_length=1)
    personal_inputs: list[PersonalInput] = Field(max_length=10)
    interpretation_choices: list[str] = Field(description="Ambiguities in the question and how each was resolved")
    not_identifiable: list[str] = Field(
        default_factory=list, description="Things that cannot be learned from public data even in principle"
    )

    @model_validator(mode="after")
    def _roles(self):
        if sum(s.role == "counterfactual" for s in self.scenarios) != 1:
            raise ValueError("exactly one scenario must have role 'counterfactual'")
        names = [s.name for s in self.scenarios]
        if len(set(names)) != len(names):
            raise ValueError("scenario names must be unique")
        if len({frozenset(s.settings) for s in self.scenarios}) != 1:
            raise ValueError("every scenario must define the same setting names")
        inputs = [p.name for p in self.personal_inputs]
        if len(set(inputs)) != len(inputs):
            raise ValueError("personal input names must be unique")
        return self

    @property
    def counterfactual(self) -> Scenario:
        return next(s for s in self.scenarios if s.role == "counterfactual")


# --- Research ---------------------------------------------------------------


class ResearchTask(Strict):
    id: Identifier
    question: str = Field(description="Self-contained. Must not contain the user's personal details.")
    informs: list[Identifier] = Field(description="Hypothesis variables this evidence would inform")
    expected: Literal["dataset", "scalar", "either"]
    priority: Literal["critical", "useful"]
    source_hints: list[str] = Field(default_factory=list, description="Organisations, datasets or URLs likely to help")


class ResearchPlan(Strict):
    tasks: list[ResearchTask] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self):
        ids = [t.id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("task ids must be unique")
        return self


class Search(Strict):
    action: Literal["search"]
    query: str
    language: str = Field("en", pattern="^[a-z]{2,3}$", description="Wikipedia edition to search")


class Fetch(Strict):
    action: Literal["fetch"]
    url: str


class Grep(Strict):
    action: Literal["grep"]
    doc_id: str
    pattern: str = Field(description="Case-insensitive Python regular expression")
    skip: int = Field(0, ge=0, description="Matches to skip, to page through a long list")


class Links(Strict):
    """List links in a saved HTML page whose text or address matches a pattern."""

    action: Literal["links"]
    doc_id: str
    pattern: str


class Extract(Strict):
    """Turn a saved document into a tidy dataset by running code on it in the sandbox."""

    action: Literal["extract"]
    dataset_id: Identifier
    doc_id: str
    description: str
    columns: dict[Identifier, str] = Field(description="Column name -> meaning and unit")
    time_column: Identifier | None = Field(None, description="Column of decimal years, if the data are dated")
    geography: str
    code: str = Field(description="Defines extract(path) returning a pandas DataFrame with exactly these columns")


class ScalarClaim(Strict):
    id: Identifier
    doc_id: str
    description: str
    value: float = Field(description="The number exactly as printed in the quote, before any conversion")
    unit: str
    period: str
    geography: str
    quote: str = Field(description="Short verbatim excerpt from the document that contains the number")


class Finish(Strict):
    action: Literal["finish"]
    scalars: list[ScalarClaim] = Field(default_factory=list)
    summary: str
    gaps: list[str] = Field(default_factory=list, description="What could not be found")


Action = Annotated[Search | Fetch | Grep | Links | Extract | Finish, Field(discriminator="action")]


class ResearchStep(Strict):
    reasoning: str
    actions: list[Action] = Field(min_length=1, max_length=5)


class Source(Strict):
    doc_id: str
    url: str
    title: str
    retrieved_at: str
    sha256: str
    path: str


class Evidence(Strict):
    id: Identifier
    task_id: str
    kind: Literal["scalar", "dataset"]
    description: str
    geography: str
    source: Source | None
    origin: Literal["real", "synthetic"]
    status: Literal["verified", "rejected"]
    problems: list[str] = Field(default_factory=list)
    # scalar
    value: float | None = None
    unit: str | None = None
    period: str | None = None
    quote: str | None = None
    # dataset
    path: str | None = None
    columns: dict[str, str] | None = None
    time_column: str | None = None
    rows: int | None = None
    summary: dict[str, Any] | None = None
    extraction_code: str | None = None


class TaskOutcome(Strict):
    task: ResearchTask
    status: Literal["answered", "partial", "failed"]
    summary: str
    gaps: list[str]
    steps: int


class EvidenceRegistry(Strict):
    items: list[Evidence] = Field(default_factory=list)
    outcomes: list[TaskOutcome] = Field(default_factory=list)

    def verified(self) -> dict[str, Evidence]:
        return {e.id: e for e in self.items if e.status == "verified"}

    @property
    def synthetic(self) -> bool:
        return any(e.origin == "synthetic" for e in self.items)


# --- Model ------------------------------------------------------------------


class Distribution(Strict):
    """family and its args:
    fixed(value) normal(mean,sd) lognormal(median,sigma) uniform(low,high) triangular(low,mode,high)
    beta(a,b) bernoulli(prob). Optional low/high truncate normal and lognormal.
    """

    family: Literal["fixed", "normal", "lognormal", "uniform", "triangular", "beta", "bernoulli"]
    args: dict[str, float]

    @model_validator(mode="after")
    def _args(self):
        need = {
            "fixed": {"value"},
            "normal": {"mean", "sd"},
            "lognormal": {"median", "sigma"},
            "uniform": {"low", "high"},
            "triangular": {"low", "mode", "high"},
            "beta": {"a", "b"},
            "bernoulli": {"prob"},
        }[self.family]
        optional = {"low", "high"} if self.family in ("normal", "lognormal") else set()
        got = set(self.args)
        if not need <= got or not got <= need | optional:
            raise ValueError(f"{self.family} needs args {sorted(need)}, optional {sorted(optional)}; got {sorted(got)}")
        a = self.args
        if any(a.get(k, 1) <= 0 for k in ("sd", "sigma", "median", "a", "b")):
            raise ValueError("scale and shape args must be positive")
        if "low" in a and "high" in a and not a["low"] < a["high"]:
            raise ValueError("low must be below high")
        if self.family == "triangular" and not a["low"] <= a["mode"] <= a["high"]:
            raise ValueError("mode must lie between low and high")
        if self.family == "bernoulli" and not 0 <= a["prob"] <= 1:
            raise ValueError("prob must be in [0,1]")
        return self


class Parameter(Strict):
    name: Identifier
    description: str
    unit: str
    kind: Literal["definition", "personal", "evidence", "estimated", "assumption"] = Field(
        description=(
            "definition: a number fixed by the wording of the question. personal: named as in personal_inputs. "
            "evidence: distribution set from cited verified scalars. estimated: returned by estimate() from cited "
            "datasets (distribution must be null). assumption: judgement, not backed by evidence."
        )
    )
    uncertainty: Literal["epistemic", "aleatory"] = Field(
        "epistemic", description="epistemic: one unknown true value. aleatory: varies by luck between simulated lives."
    )
    distribution: Distribution | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    rationale: str

    @model_validator(mode="after")
    def _consistent(self):
        if (self.kind == "estimated") != (self.distribution is None):
            raise ValueError(f"{self.name}: distribution must be null if and only if kind is 'estimated'")
        if self.kind in ("evidence", "estimated") and not self.evidence_ids:
            raise ValueError(f"{self.name}: kind '{self.kind}' must cite evidence_ids")
        if self.kind == "definition" and self.distribution.family != "fixed":
            raise ValueError(f"{self.name}: a definition must be fixed")
        return self


class Correlation(Strict):
    a: Identifier
    b: Identifier
    rho: float = Field(gt=-1, lt=1)
    rationale: str


class Edge(Strict):
    cause: Identifier
    effect: Identifier
    how: str


class PlausibilityCheck(Strict):
    """Stated before the simulation runs: where the median of a metric should land if the model is sane."""

    metric: Identifier
    scenario: Identifier
    low: float
    high: float
    basis: str


class ModelSpec(Strict):
    title: str
    approach: str = Field(description="Model structure and why it suits this hypothesis")
    parameters: list[Parameter] = Field(min_length=1)
    correlations: list[Correlation] = Field(default_factory=list)
    dependencies: list[Edge] = Field(min_length=1, description="Causal structure over parameters and metrics; acyclic")
    datasets: list[str] = Field(default_factory=list, description="Dataset evidence ids the code reads")
    metrics: dict[Identifier, str] = Field(min_length=1, description="Numeric outputs of simulate() -> meaning, unit")
    checks: list[PlausibilityCheck] = Field(min_length=1)
    limitations: list[str]

    @field_validator("dependencies")
    @classmethod
    def _acyclic(cls, edges: list[Edge]):
        graph: dict[str, set[str]] = {}
        for e in edges:
            graph.setdefault(e.effect, set()).add(e.cause)
        try:
            TopologicalSorter(graph).prepare()
        except CycleError as exc:
            raise ValueError(f"dependencies contain a cycle: {exc.args[1]}") from None
        return edges

    @model_validator(mode="after")
    def _names(self):
        names = [p.name for p in self.parameters]
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be unique")
        by_name = {p.name: p for p in self.parameters}
        for c in self.correlations:
            pair = [by_name.get(c.a), by_name.get(c.b)]
            if None in pair or c.a == c.b:
                raise ValueError(f"correlation {c.a}/{c.b}: both must be distinct declared parameters")
            if any(p.distribution is None or p.distribution.family == "fixed" for p in pair):
                raise ValueError(f"correlation {c.a}/{c.b}: only parameters with a non-fixed distribution")
            if pair[0].uncertainty != pair[1].uncertainty:
                raise ValueError(f"correlation {c.a}/{c.b}: cannot mix aleatory and epistemic; put it in the code")
        for c in self.checks:
            if c.metric not in self.metrics:
                raise ValueError(f"check refers to unknown metric {c.metric}")
        return self


class ModelProposal(Strict):
    """Spec plus the program that implements it."""

    spec: ModelSpec
    code: str
    changes: list[str] = Field(default_factory=list, description="On revision: what changed and which issue it answers")


# --- Results ----------------------------------------------------------------


class Interval(Strict):
    low: float
    high: float

    @property
    def width(self) -> float:
        return self.high - self.low


class MetricSummary(Strict):
    q05: float
    q25: float
    q50: float
    q75: float
    q95: float


class ScenarioResult(Strict):
    probability: float = Field(ge=0, le=1)
    monte_carlo_ci: Interval
    condition_rate: float = Field(ge=0, le=1, description="Share of simulated lives meeting the population condition")
    metrics: dict[str, MetricSummary]


class Sensitivity(Strict):
    parameter: str
    kind: str
    low_value: float
    high_value: float
    p_at_low: float
    p_at_high: float

    @property
    def swing(self) -> float:
        return abs(self.p_at_high - self.p_at_low)


class PersonalCurve(Strict):
    parameter: str
    values: list[float]
    probabilities: list[float]


class SimulationResult(Strict):
    seed: int
    n: int
    outer: int
    inner: int
    primary: str
    scenarios: dict[str, ScenarioResult]
    second_seed_probability: float
    probability_interval_all: Interval = Field(description="90% range of the probability over everything unknown")
    probability_interval_world: Interval = Field(description="Same, personal inputs held at their medians")
    difference_intervals: dict[str, Interval] = Field(description="90% range of primary minus each other scenario")
    sensitivity: list[Sensitivity]
    personal_curves: list[PersonalCurve]
    failed_checks: list[str]
    unused_parameters: list[str]


class Issue(Strict):
    severity: Literal["fatal", "major", "minor"]
    location: str
    problem: str
    fix: str


class Critique(Strict):
    main_diagnosis: str
    issues: list[Issue]
    decision: Literal["accept", "revise", "insufficient"]
    follow_up_research: list[ResearchTask] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def _consistent(self):
        if self.decision == "accept" and any(i.severity == "fatal" for i in self.issues):
            raise ValueError("cannot accept a model with a fatal issue")
        return self


class Verdict(Strict):
    status: Literal["estimate", "conditional_estimate", "insufficient_evidence"]
    reasons: list[str]
