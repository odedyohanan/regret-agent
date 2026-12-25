"""Synthetic fixtures. All numbers here are invented for testing the software."""

import json

import pytest

from regret_engine.config import Budget
from regret_engine.llm import Reply
from regret_engine.log import Log
from regret_engine.web import DocumentStore

TABLE = (
    "<html><title>Made-up table</title><table><tr><th>Year</th><th>Rate</th></tr>"
    + "".join(f"<tr><td>{y}</td><td>{r}</td></tr>" for y, r in [(2018, 9.56), (2019, 9.87), (2020, 7.61), (2021, 7.49)])
    + "</table><p>In 2019 the club had 1,234 members, of whom 17.5% left.</p></html>"
)
URL = "https://example.org/table"


@pytest.fixture
def budget():
    return Budget(simulations=4000, outer=60, inner=100, simulation_seconds=60)


@pytest.fixture
def store(tmp_path):
    return DocumentStore(
        tmp_path / "exp" / "documents",
        get=lambda url: TABLE.encode(),
        search=lambda q, language: [{"title": "Made-up table", "url": URL, "snippet": "rates"}],
        origin="synthetic",
    )


@pytest.fixture
def log(tmp_path):
    return Log(tmp_path / "log.jsonl", quiet=True)


class Scripted:
    """Answers by role. A reply may be a dict, a list used in turn, or a function of the prompt."""

    name = "scripted"

    def __init__(self, **replies):
        self.replies, self.prompts = replies, []

    def generate(self, system, prompt):
        from regret_engine import prompts

        role = {
            prompts.INTERVIEW: "interview",
            prompts.FRAME: "frame",
            prompts.PLAN: "plan",
            prompts.RESEARCH: "research",
            prompts.MODEL: "model",
            prompts.REVISE: "revise",
            prompts.CRITIC: "critic",
        }[system]
        self.prompts.append((role, prompt))
        if role == "revise" and "revise" not in self.replies:  # take the next complete model, as a revision
            full = self.replies["model"]
            full = (full.pop(0) if len(full) > 1 else full[0]) if isinstance(full, list) else full
            reply = {"code": full["code"], "set_parameters": full["spec"]["parameters"], "changes": ["rewritten"]}
            return Reply(json.dumps(reply), 100, 50)
        reply = self.replies[role]
        if callable(reply):
            reply = reply(prompt)
        elif isinstance(reply, list):
            reply = reply.pop(0) if len(reply) > 1 else reply[0]
        return Reply(reply if isinstance(reply, str) else json.dumps(reply), 100, 50)


EXTRACT = """
import pandas as pd
def extract(path):
    f = pd.read_html(path)[0]
    f.columns = ["year", "rate"]
    return f
"""

ACCEPT = {"main_diagnosis": "fine", "issues": [], "decision": "accept"}


def personal(name, value=None):
    return {
        "name": name,
        "description": name,
        "unit": "u",
        "why_it_matters": "w",
        "value": value,
        "stated_as": "said so" if value is not None else None,
    }


def hypothesis(inputs, a, b):
    return {
        "question": "synthetic",
        "outcome": "o",
        "success_criterion": "c",
        "as_of": "2024-01-01",
        "scenarios": [
            {"name": "changed", "description": "d", "role": "counterfactual", "settings": a},
            {"name": "actual", "description": "d", "role": "comparison", "settings": b},
        ],
        "timeline": {"start": 2018, "end": 2024, "step": 1},
        "tracks": [{"name": "level", "description": "d", "unit": "u"}],
        "events": [{"name": "crossing", "description": "d"}],
        "variables": [{"name": "driver", "description": "d", "kind": "uncertain"}],
        "personal_inputs": inputs,
        "interpretation_choices": [],
    }


def plan():
    return {
        "tasks": [
            {
                "id": "rates",
                "question": "What were the rates?",
                "informs": ["driver"],
                "expected": "dataset",
                "priority": "critical",
            }
        ]
    }


def research():
    """Two steps: gather and extract, then finish."""

    def reply(prompt):
        if "Step 1 of" in prompt:
            return {
                "reasoning": "find",
                "actions": [{"action": "search", "query": "rates"}, {"action": "fetch", "url": URL}],
            }
        doc = prompt.split("doc_id=")[1].split()[0]
        return {
            "reasoning": "extract",
            "actions": [
                {
                    "action": "extract",
                    "dataset_id": "rate_series",
                    "doc_id": doc,
                    "description": "rates",
                    "columns": {"year": "year", "rate": "percent"},
                    "time_column": "year",
                    "geography": "Nowhere",
                    "code": EXTRACT,
                },
                {
                    "action": "finish",
                    "summary": "ok",
                    "scalars": [
                        {
                            "id": "leave_share",
                            "doc_id": doc,
                            "description": "share leaving",
                            "value": 17.5,
                            "unit": "percent",
                            "period": "2019",
                            "geography": "Nowhere",
                            "quote": "of whom 17.5% left",
                        }
                    ],
                },
            ],
        }

    return reply
