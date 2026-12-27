"""Structured messages exchanged between stages, and the artifacts they are saved as."""

from __future__ import annotations

from datetime import date
from graphlib import CycleError, TopologicalSorter
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,59}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Interview --------------------------------------------------------------


class InterviewQuestion(Strict):
    question: str = Field(description="One plain question, answerable in a sentence")
    why: str = Field(description="How the answer would change the simulated lives, in a few words")


class InterviewTurn(Strict):
    questions: list[InterviewQuestion] = Field(max_length=5, description="Empty when you know enough")


# --- Hypothesis -------------------------------------------------------------


class PersonalInput(Strict):
    """Something only the user knows. Numeric; encode yes/no as 0/1 and dates as decimal years."""

    name: Identifier
    description: str
    unit: str
    why_it_matters: str
    value: float | None = Field(None, description="Only if the user stated it; otherwise null. Never guess.")
    stated_as: str | None = Field(None, description="The user's own words that give the value, copied exactly")


class Scenario(Strict):
    name: Identifier
    title: str | None = Field(None, description="This path as a short heading for the person, in plain words")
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


class Timeline(Strict):
    """The stretch of life that is simulated, in decimal years."""

    start: float
    end: float = Field(description="May lie after the as-of date if the question looks ahead")
    step: float = Field(gt=0, description="Years between points, e.g. 0.25")

    @model_validator(mode="after")
    def _size(self):
        if not self.start < self.end or not 4 <= len(self.points) <= 121:
            raise ValueError("start must be before end, with 4 to 121 points between them")
        return self

    @property
    def points(self) -> list[float]:
        count = int((self.end - self.start) / self.step + 1e-6)
        return [round(self.start + k * self.step, 6) for k in range(count + 1)]


class Track(Strict):
    """One side of a life, followed over time in every scenario."""

    name: Identifier
    title: str | None = Field(None, description="One to three plain words for the person")
    description: str
    unit: str


class LifeEvent(Strict):
    """A turning point that happens at some moment in a life, or never."""

    name: Identifier
    description: str = Field(description="Precise enough to say when it happened")
    told: str | None = Field(
        None, description="The event as one short sentence to the person: 'You ...', present tense, no date"
    )
    untold: str | None = Field(
        None, description="The same for a life in which it never happens, true on every path: 'You never ...'"
    )


class Fact(Strict):
    """Something that really happened to this person. Simulated lives are compared with it; no model sees it."""

    name: Identifier = Field(description="The track or event it is about")
    time: float | None = Field(
        None, description="Decimal year, the middle of the year if only that is known. Required for a track."
    )
    value: float | None = Field(None, description="For a track: its value at that time, in the track's unit")
    happened: bool | None = Field(None, description="For an event: whether it has happened by the as-of date")
    stated_as: str = Field(description="The user's own words that say so, copied exactly")


class Hypothesis(Strict):
    question: str
    outcome: str = Field(description="Precise, measurable, yes/no at the as-of date")
    outcome_told: str | None = Field(
        None, description="The outcome in plain words to the person, to follow 'In 30 of 100 simulated lives, '"
    )
    success_criterion: str = Field(description="The exact comparison that decides yes or no")
    population_condition: str | None = Field(
        None, description="Event the probability is conditional on, if the question presupposes one"
    )
    as_of: str
    scenarios: list[Scenario] = Field(min_length=2, max_length=4)
    # Optional only so that experiments saved before life paths existed still load; see FramedHypothesis.
    timeline: Timeline | None = None
    tracks: list[Track] = Field(default_factory=list)
    events: list[LifeEvent] = Field(default_factory=list)
    real: Identifier | None = Field(None, description="The scenario this person really lived; null if none has begun")
    facts: list[Fact] = Field(default_factory=list, max_length=12, description="How the real path has gone so far")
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
        if "report" in self.scenarios[0].settings:
            raise ValueError("a setting cannot be called 'report'; the engine uses that name")
        inputs = [p.name for p in self.personal_inputs]
        if len(set(inputs)) != len(inputs):
            raise ValueError("personal input names must be unique")
        lives = [x.name for x in (*self.tracks, *self.events)]
        if len(set(lives)) != len(lives) or {"outcome", "condition", "paths", "events"} & set(lives):
            raise ValueError("track and event names must be unique and not outcome, condition, paths or events")
        if self.real and self.real not in names:
            raise ValueError(f"real must be one of {names} or null")
        tracks, events = {t.name for t in self.tracks}, {e.name for e in self.events}
        for f in self.facts:
            if f.name not in tracks | events:
                raise ValueError(f"fact {f.name}: not a track or event; choose from {sorted(tracks | events)}")
            if f.name in tracks and (f.value is None or f.time is None or f.happened is not None):
                raise ValueError(f"fact {f.name}: a track needs time and value, and no 'happened'")
            if f.name in events and (f.happened is None or f.value is not None or (f.time and not f.happened)):
                raise ValueError(f"fact {f.name}: an event needs 'happened', a time only if it happened, and no value")
            if f.time is not None and not self.timeline.start <= f.time <= self.timeline.end:
                raise ValueError(f"fact {f.name}: {f.time:g} lies outside the timeline")
        return self

    @property
    def counterfactual(self) -> Scenario:
        return next(s for s in self.scenarios if s.role == "counterfactual")

    @property
    def lived(self) -> str | None:
        """The scenario that facts are about: the real one, or the only one there is to compare with."""
        others = [s.name for s in self.scenarios if s.role == "comparison"]
        return self.real or (others[0] if len(others) == 1 else None)

    @property
    def as_of_year(self) -> float | None:
        try:
            day = date.fromisoformat(self.as_of)
        except ValueError:
            return None
        return day.year + (day.timetuple().tm_yday - 1) / 365.25

    def without_facts(self) -> dict:
        """What models may see. A model that knew the facts could be fitted to them, and they would test nothing."""
        return self.model_dump(mode="json", exclude={"facts"})


class FramedHypothesis(Hypothesis):
    """What the framing step must return."""

    timeline: Timeline
    tracks: list[Track] = Field(min_length=1, max_length=4, description="What this person would care about over time")
    events: list[LifeEvent] = Field(min_length=1, max_length=6, description="Turning points, good and bad")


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


class Choice(Strict):
    answer: str = Field(description="In the person's own kind of words, e.g. a past experience or reaction")
    up_to: float | None = Field(description="Upper end of the parameter range this answer stands for; null for the last")


class PersonalQuestion(Strict):
    """Lets the person narrow an assumption about themselves. The answers split its range from low to high."""

    question: str = Field(description="Plain, about the person, answerable from their own experience")
    choices: list[Choice] = Field(min_length=2, max_length=5)

    @model_validator(mode="after")
    def _ordered(self):
        cuts = [c.up_to for c in self.choices]
        if cuts[-1] is not None or None in cuts[:-1] or sorted(set(cuts[:-1])) != cuts[:-1]:
            raise ValueError("choices must have rising up_to values, and null only for the last")
        return self

    @property
    def cuts(self) -> list[float]:
        return [c.up_to for c in self.choices[:-1]]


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
    ask: PersonalQuestion | None = Field(
        None, description="Only for an assumption about this very person that they could judge better than any source"
    )

    @model_validator(mode="after")
    def _consistent(self):
        if self.ask and (self.kind != "assumption" or self.distribution.family in ("fixed", "bernoulli")):
            raise ValueError(f"{self.name}: only an assumption with a continuous distribution can have 'ask'")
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


class CodeEdit(Strict):
    old: str = Field(min_length=1, description="Exact text that occurs once in the current code")
    new: str


class ModelRevision(Strict):
    """Changes to the current spec and code. Leave out, or null, whatever stays as it is."""

    code_edits: list[CodeEdit] = Field(default_factory=list, description="Applied in order")
    code: str | None = Field(None, description="The whole program, only if most of it changes")
    set_parameters: list[Parameter] = Field(default_factory=list, description="Parameters to add or replace, by name")
    drop_parameters: list[Identifier] = Field(default_factory=list)
    approach: str | None = None
    correlations: list[Correlation] | None = None
    dependencies: list[Edge] | None = None
    datasets: list[str] | None = None
    metrics: dict[Identifier, str] | None = None
    checks: list[PlausibilityCheck] | None = None
    limitations: list[str] | None = None
    changes: list[str] = Field(description="What changed and which problem it answers")

    def apply(self, current: ModelProposal) -> ModelProposal:
        """The revised proposal. Raises ValueError if an edit does not fit or the result is invalid."""
        code = self.code or current.code
        for k, edit in enumerate(self.code_edits, 1):
            if (found := code.count(edit.old)) != 1:
                raise ValueError(f"code edit {k}: its old text occurs {found} times, not once: {edit.old[:120]!r}")
            code = code.replace(edit.old, edit.new)
        spec = current.spec.model_dump()
        parameters = {p["name"]: p for p in spec["parameters"]}
        if unknown := sorted(set(self.drop_parameters) - set(parameters)):
            raise ValueError(f"cannot drop unknown parameters {unknown}")
        for name in self.drop_parameters:
            del parameters[name]
        parameters.update({p.name: p.model_dump() for p in self.set_parameters})
        spec["parameters"] = list(parameters.values())
        for field in ("approach", "correlations", "dependencies", "datasets", "metrics", "checks", "limitations"):
            if getattr(self, field) is not None:
                spec[field] = self.model_dump(include={field})[field]
        return ModelProposal.model_validate({"spec": spec, "code": code, "changes": self.changes})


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


class EventResult(Strict):
    probability: float = Field(ge=0, le=1, description="Share of lives in which it happens by the end")
    interval: Interval = Field(description="90% range of that probability over everything unknown")
    by_time: list[float] = Field(description="Share of lives in which it has happened by each time")


class ScenarioResult(Strict):
    probability: float = Field(ge=0, le=1)
    monte_carlo_ci: Interval
    condition_rate: float = Field(ge=0, le=1, description="Share of simulated lives meeting the population condition")
    metrics: dict[str, MetricSummary]
    tracks: dict[str, dict[str, list[float]]] = Field(
        default_factory=dict, description="Track -> quantile (q05, q25, q50, q75, q95) -> value at each time"
    )
    events: dict[str, EventResult] = Field(default_factory=dict)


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


class AnswerEffect(Strict):
    share: float = Field(description="Weight of this answer in the assumed range")
    probability: float | None = Field(description="Null if too few of the lives that fit the facts gave this answer")
    interval: Interval | None = Field(description="90% range over everything else unknown")


class PersonalAnswers(Strict):
    parameter: str
    choices: list[AnswerEffect]


class FactCheck(Strict):
    """One real-life fact against what the model produced before it knew the fact."""

    name: str
    time: float | None
    value: float | None
    happened: bool | None
    share: float = Field(description="Track: share of simulated lives below the real value. Event: share that agree")
    low: float | None = Field(description="Track: 5th percentile of the simulated lives")
    high: float | None = Field(description="Track: 95th percentile")
    tolerance: float | None = Field(description="Track: how far off a life may typically be and still count as alike")


class Calibration(Strict):
    """The same results, over only those simulated people whose life on the real path went like this person's."""

    scenario: str
    tried: int
    effective: float = Field(description="How many equally good matches the weighted lives are worth")
    facts: list[FactCheck]
    problem: str | None = Field(description="Why there is no calibrated result")
    scenarios: dict[str, ScenarioResult] = Field(default_factory=dict)
    probability_interval_all: Interval | None = None
    probability_interval_world: Interval | None = None
    difference_intervals: dict[str, Interval] = Field(default_factory=dict)
    answers: list[PersonalAnswers] = Field(default_factory=list)


class SimulationResult(Strict):
    seed: int
    n: int
    outer: int
    inner: int
    primary: str
    timeline: list[float] = Field(default_factory=list)
    scenarios: dict[str, ScenarioResult]
    second_seed_probability: float
    probability_interval_all: Interval = Field(description="90% range of the probability over everything unknown")
    probability_interval_world: Interval = Field(description="Same, personal inputs held at their medians")
    difference_intervals: dict[str, Interval] = Field(description="90% range of primary minus each other scenario")
    sensitivity: list[Sensitivity]
    personal_curves: list[PersonalCurve]
    answers: list[PersonalAnswers] = Field(default_factory=list)
    failed_checks: list[str]
    unused_parameters: list[str]
    calibration: Calibration | None = None

    @property
    def calibrated(self) -> bool:
        return self.calibration is not None and self.calibration.problem is None

    @property
    def shown(self) -> SimulationResult:
        """What to report: the calibrated figures in place of the plain ones where they exist."""
        if not self.calibrated:
            return self
        fields = ("scenarios", "probability_interval_all", "probability_interval_world", "difference_intervals", "answers")
        return self.model_copy(update={f: getattr(self.calibration, f) for f in fields} | {"personal_curves": []})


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
    close_call: str | None = None  # why the status could as well have been another one
