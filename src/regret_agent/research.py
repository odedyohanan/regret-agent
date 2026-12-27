"""Research agents: a bounded action loop per question, with mechanical verification of everything they claim."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import prompts
from .llm import LLM, BudgetExceeded, LLMError
from .log import Log
from .sandbox import EXTRACT_IMPORTS, CodeRejected, SandboxError, check_code, run_python
from .schemas import (
    Evidence,
    EvidenceRegistry,
    Extract,
    Fetch,
    Finish,
    Grep,
    Links,
    ResearchStep,
    ResearchTask,
    ScalarClaim,
    Search,
    TaskOutcome,
)
from .web import DocumentStore, FetchError

EXTRACT_DRIVER = """
import sys, importlib.util
spec = importlib.util.spec_from_file_location("code", "code.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.extract("document").to_csv("out.csv", index=False)
"""
NUMBER = re.compile(r"\d(?:[\d.,'\u00a0\u202f ]*\d)?")
MAX_ROWS = 20_000


def _readings(token: str) -> set[float]:
    """Every plausible reading of a printed number: 1,234 / 1.234 / 1 234,5 / 1'234."""
    token = re.sub(r"['\s\u00a0\u202f]", "", token)
    out = set()
    for thousands, decimal in ((",", "."), (".", ",")):
        try:
            out.add(float(token.replace(thousands, "").replace(decimal, ".")))
        except ValueError:
            pass
    return out


def printed_numbers(text: str, delimited: bool = False) -> set[float]:
    """`delimited` also reads commas as separators between values, as in CSV and JSON."""
    found: set[float] = set()
    if delimited:
        found |= {float(v) for v in set(re.findall(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text))}
    matches = set(NUMBER.findall(text))  # large files repeat the same numbers many times
    for token in matches | {part.strip(",.'") for match in matches for part in match.split()}:
        found |= _readings(token)
    return found


def _normal(text: str) -> str:
    return re.sub(r"[\s\u00a0\u202f|]+", " ", text).replace("−", "-").replace("’", "'").strip().lower()


def verify_scalar(claim: ScalarClaim, store: DocumentStore) -> list[str]:
    if claim.doc_id not in store.sources:
        return [f"document {claim.doc_id} was never fetched"]
    problems = []
    if _normal(claim.quote) not in _normal(store.text(claim.doc_id)):
        problems.append("the quote does not appear in the saved document")
    if not any(np.isclose(abs(claim.value), v, rtol=1e-6, atol=1e-9) for v in printed_numbers(claim.quote)):
        problems.append(f"the quote does not contain the number {claim.value:g}")
    return problems


def verify_dataset(frame: pd.DataFrame, action: Extract, text: str, as_of: float) -> list[str]:
    if list(frame.columns) != list(action.columns):
        return [f"columns are {list(frame.columns)}, declared {list(action.columns)}"]
    if not 1 <= len(frame) <= MAX_ROWS:
        return [f"{len(frame)} rows; expected 1 to {MAX_ROWS}"]
    problems = []
    if action.time_column:
        if action.time_column not in frame:
            return [f"time column {action.time_column} is missing"]
        times = pd.to_numeric(frame[action.time_column], errors="coerce")
        if times.isna().any() or times.min() < 1500:
            problems.append("the time column must hold decimal years")
        elif times.max() > as_of:
            problems.append(f"contains rows dated {times.max():.2f}, after the as-of date {as_of:.2f}")
    numeric = [c for c in frame.select_dtypes("number") if c != action.time_column]
    if not numeric:
        return [*problems, "no numeric data columns"]
    printed = np.array(sorted(printed_numbers(text, delimited=True)))
    for column in numeric:
        values = frame[column].dropna().abs().to_numpy(float)
        if not len(values):
            problems.append(f"{column} is empty")
            continue
        at = np.searchsorted(printed, values)
        near = np.minimum(
            np.abs(printed[np.clip(at, 0, len(printed) - 1)] - values) if len(printed) else np.inf,
            np.abs(printed[np.clip(at - 1, 0, len(printed) - 1)] - values) if len(printed) else np.inf,
        )
        share = float(np.mean(near <= 1e-6 * np.maximum(values, 1)))
        if share < 0.95:
            problems.append(f"only {share:.0%} of the values in {column} appear in the source document")
    return problems


def summarise(frame: pd.DataFrame) -> dict:
    out = {}
    for name in frame.columns:
        col = frame[name]
        if pd.api.types.is_numeric_dtype(col):
            out[name] = {
                "min": float(col.min()), "median": float(col.median()), "max": float(col.max()),
                "missing": int(col.isna().sum()),
            }  # fmt: skip
        else:
            out[name] = {"distinct": int(col.nunique()), "examples": [str(v)[:60] for v in col.unique()[:8]]}
    return out


class ResearchAgent:
    def __init__(self, task: ResearchTask, llm: LLM, store: DocumentStore, root: Path, as_of: float, steps: int,
                 log: Log):  # fmt: skip
        self.task, self.llm, self.store, self.root, self.as_of = task, llm, store, root, as_of
        self.steps, self.log = steps, log
        self.items: list[Evidence] = []
        self.history: list[str] = []
        self.latest: str | None = None

    def run(self) -> tuple[list[Evidence], TaskOutcome]:
        summary, gaps, used = self._investigate()
        good = any(e.status == "verified" for e in self.items)
        status = "failed" if not good else "partial" if gaps else "answered"
        self.log.event("research_done", task=self.task.id, status=status, evidence=len(self.items), steps=used)
        return self.items, TaskOutcome(task=self.task, status=status, summary=summary, gaps=gaps, steps=used)

    def _investigate(self) -> tuple[str, list[str], int]:
        """Work on the question, adding to self.items. Returns a summary, the gaps and the number of steps."""
        used = 0
        try:
            for used in range(1, self.steps + 1):
                step = self.llm.complete("research", prompts.RESEARCH, self._prompt(used), ResearchStep)
                if done := self._apply(step, last=used == self.steps):
                    return done.summary, done.gaps, used
        except (BudgetExceeded, LLMError) as exc:
            return f"Stopped early: {exc}", [self.task.question], used
        return "The agent ran out of steps before finishing.", [], used

    def _question(self) -> str:
        return (
            f"Question: {self.task.question}\nWanted: {self.task.expected}\n"
            f"Source hints: {'; '.join(self.task.source_hints) or 'none'}\nAs-of date (decimal year): {self.as_of:.2f}"
        )

    def _prompt(self, step: int) -> str:
        history = "\n\n".join(self.history) or "(nothing yet)"
        final = "\nThis is your last step: issue finish." if step == self.steps else ""
        return f"{self._question()}\n\nWork so far:\n{history}\n\nStep {step} of {self.steps}.{final}"

    def _apply(self, step: ResearchStep, last: bool) -> Finish | None:
        lines = [f"## Step {len(self.history) + 1}: {step.reasoning}"]
        done = None
        for action in step.actions:
            if isinstance(action, Finish):
                rejected = self._scalars(action.scalars, final=last)
                if rejected and not last:
                    lines.append("finish refused, fix or drop these claims:\n" + "\n".join(rejected))
                else:
                    done = action
                break
            try:
                result = self._do(action)
            except (FetchError, re.error) as exc:
                result = f"error: {exc}"
            except (CodeRejected, SandboxError) as exc:
                result = f"error: {str(exc)[-800:]}"
            label = action.model_dump_json(exclude={"code", "columns"})
            lines.append(f"{label}\n<result>\n{result}\n</result>")
            self.log.event("research_action", task=self.task.id, action=action.action, result=result[:100])
        self.history.append("\n".join(lines))
        return done

    def _do(self, action) -> str:
        if isinstance(action, Search):
            hits = self.store.search(action.query, action.language)
            return "\n".join(f"- {h['title']} | {h['url']} | {h['snippet']}" for h in hits[:9]) or "no results"
        if isinstance(action, Fetch):
            self.latest = None  # a failed fetch must not leave "last" pointing at an older document
            source = self.store.fetch(action.url)
            text, twin = self.store.text(source.doc_id), self.store.twin(source)
            self.latest = source.doc_id
            if twin:
                return (
                    f"doc_id={source.doc_id}: same text as {twin}. Perhaps an error or maintenance page.\n{text[:200]}"
                )
            return f"doc_id={source.doc_id} title={source.title!r} characters={len(text)}\n{text[:1800]}"
        if action.doc_id == "last" and self.latest:
            action.doc_id = self.latest
        if action.doc_id not in self.store.sources:
            return f"error: no saved document {action.doc_id}"
        if isinstance(action, Grep):
            return self._grep(action)
        if isinstance(action, Links):
            pattern = re.compile(action.pattern, re.I)
            found = [
                f"- {t} | {u}" for t, u in self.store.links(action.doc_id) if pattern.search(t) or pattern.search(u)
            ]
            return f"{len(found)} matching links\n" + "\n".join(dict.fromkeys(found[:100]))
        return self._extract(action)

    def _grep(self, action: Grep) -> str:
        pattern = re.compile(action.pattern, re.IGNORECASE)
        lines = self.store.text(action.doc_id).splitlines()
        hits, shown = [i for i, line in enumerate(lines) if pattern.search(line)], []
        printed = -1
        for i in hits[action.skip : action.skip + 15]:
            block = range(max(printed + 1, i - 1), min(len(lines), i + 3))
            if block:
                shown.append(f"[line {block[0]}] " + " / ".join(lines[k][:350] for k in block))
                printed = block[-1]
        return f"{len(hits)} matching lines\n" + "\n".join(shown)

    def _extract(self, action: Extract) -> str:
        check_code(action.code, EXTRACT_IMPORTS, {"extract"})
        work = self.root / "extraction" / f"{self.task.id}__{action.dataset_id}"
        work.mkdir(parents=True, exist_ok=True)
        (work / "code.py").write_text(action.code)
        (work / "driver.py").write_text(EXTRACT_DRIVER)
        (work / "document").write_bytes(self.store.extractable(action.doc_id).read_bytes())
        run_python("driver.py", [], work, timeout=60, unsafe=self.store.unsafe)
        (work / "document").unlink()
        try:
            frame = pd.read_csv(work / "out.csv")
        except pd.errors.EmptyDataError:
            return "rejected: the dataset is empty"
        raw = self.store.extractable(action.doc_id).read_bytes().decode("utf-8", "ignore")
        problems = verify_dataset(frame, action, self.store.text(action.doc_id) + "\n" + raw, self.as_of)
        (self.root / "data").mkdir(exist_ok=True)
        path = f"data/{self.task.id}__{action.dataset_id}.csv"
        if not problems:
            frame.to_csv(self.root / path, index=False)
        self.items = [e for e in self.items if e.id != action.dataset_id]
        self.items.append(
            Evidence(
                id=action.dataset_id, task_id=self.task.id, kind="dataset", description=action.description,
                geography=action.geography, source=self.store.sources[action.doc_id], origin=self.store.origin,
                status="rejected" if problems else "verified", problems=problems, path=None if problems else path,
                columns=dict(action.columns), time_column=action.time_column, rows=len(frame),
                summary=summarise(frame), extraction_code=action.code,
            )
        )  # fmt: skip
        head = pd.concat([frame.head(5), frame.tail(3)]).drop_duplicates().to_csv(index=False)
        if problems:
            return f"rejected: {'; '.join(problems)}\nfirst and last rows:\n{head}"
        return f"verified and saved as {action.dataset_id}: {len(frame)} rows\n{head}{json.dumps(summarise(frame))}"

    def _scalars(self, claims: list[ScalarClaim], final: bool) -> list[str]:
        """Record verified claims. Unverifiable ones go back to the agent once, then are recorded as rejected."""
        checked = [(c, verify_scalar(c, self.store)) for c in claims]
        rejected = [f"- {c.id}: {'; '.join(p)}" for c, p in checked if p]
        if rejected and not final:
            return rejected
        for claim, problems in checked:
            self.items = [e for e in self.items if e.id != claim.id]
            self.items.append(
                Evidence(
                    id=claim.id, task_id=self.task.id, kind="scalar", description=claim.description,
                    geography=claim.geography, source=self.store.sources.get(claim.doc_id), origin=self.store.origin,
                    status="rejected" if problems else "verified", problems=problems, value=claim.value,
                    unit=claim.unit, period=claim.period, quote=claim.quote,
                )
            )  # fmt: skip
        return rejected


def run_research(agents: list[ResearchAgent], registry: EvidenceRegistry, workers: int) -> None:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda a: a.run(), agents))
    taken = {e.id for e in registry.items}
    for items, outcome in results:
        for item in items:
            if item.id in taken:
                item.id = f"{item.id}__{item.task_id}"
            taken.add(item.id)
            registry.items.append(item)
        registry.outcomes.append(outcome)
