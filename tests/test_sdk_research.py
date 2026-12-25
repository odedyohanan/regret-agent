"""The Agent SDK researcher, with the SDK's session replaced by a script that calls the engine's tools."""

import asyncio
import threading

import pytest

pytest.importorskip("claude_agent_sdk")
from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, ToolUseBlock

from regret_engine import sdk_research
from regret_engine.llm import LLM
from regret_engine.schemas import ResearchTask

from .conftest import EXTRACT, URL, Scripted, plan


@pytest.fixture
def session(tmp_path, store, log, monkeypatch):
    """Build an agent whose session runs `script(agent)`; each yielded value is the tokens used by one turn."""

    def build(script, tokens=100_000):
        llm = LLM(Scripted(), tokens, log, tmp_path / "calls")
        task = ResearchTask.model_validate(plan()["tasks"][0])
        agent = sdk_research.SdkResearchAgent(
            task, llm, store, tmp_path / "exp", 2024.0, 6, log, turns=9, model=None
        )

        async def fake(prompt, options):
            turn = 0
            async for used in script(agent):
                turn += 1
                yield AssistantMessage([TextBlock("…")], "m", usage={"input_tokens": used}, message_id=str(turn))
            yield ResultMessage("success", 1, 1, False, turn, "s", usage={"input_tokens": 700, "output_tokens": 50})

        monkeypatch.setattr(sdk_research, "query", fake)
        return agent

    return build


def scalar(doc, value=17.5):
    return {
        "id": "leave_share",
        "doc_id": doc,
        "description": "d",
        "value": value,
        "unit": "percent",
        "period": "2019",
        "geography": "N",
        "quote": "of whom 17.5% left",
    }


def dataset(doc):
    return {
        "dataset_id": "rates",
        "doc_id": doc,
        "description": "d",
        "columns": {"year": "", "rate": ""},
        "time_column": "year",
        "geography": "N",
        "code": EXTRACT,
    }


def test_evidence_goes_through_the_engines_checks(session):
    async def script(agent):
        text, _ = await agent.call("fetch", {"url": URL})
        doc = text.split("doc_id=")[1].split()[0]
        assert "verified" in (await agent.call("extract", dataset(doc)))[0]
        yield 300
        text, failed = await agent.call("finish", {"summary": "s", "scalars": [scalar(doc, 99)]})
        assert failed and "does not contain" in text and agent.done is None
        assert not (await agent.call("finish", {"summary": "s", "scalars": [scalar(doc)]}))[1]
        yield 300

    agent = session(script)
    items, outcome = agent.run()
    assert outcome.status == "answered" and {e.id: e.status for e in items} == {
        "rates": "verified",
        "leave_share": "verified",
    }
    assert agent.llm.used == 750 and agent.llm.calls == 1


def test_persistent_false_claim_is_recorded_as_rejected(session):
    async def script(agent):
        doc = (await agent.call("fetch", {"url": URL}))[0].split("doc_id=")[1].split()[0]
        for _ in range(2):
            await agent.call("finish", {"summary": "s", "scalars": [scalar(doc, 99)]})
        yield 1

    items, outcome = session(script).run()
    assert outcome.status == "failed" and items[0].status == "rejected"


def test_bad_arguments_and_missing_finish_are_reported(session):
    async def script(agent):
        text, failed = await agent.call("grep", {"doc_id": "d1"})
        assert failed and "pattern" in text
        yield 1

    _, outcome = session(script).run()
    assert outcome.status == "failed" and "without finishing" in outcome.summary


def test_token_budget_stops_the_session(session):
    reached = []

    async def script(agent):
        for turn in range(5):
            reached.append(turn)
            yield 400

    _, outcome = session(script, tokens=600).run()
    assert "token budget" in outcome.summary and len(reached) == 2


def test_only_finish_is_allowed_near_the_limits(session):
    async def script(agent):
        yield 1

    def denied(agent, tool):
        return bool(asyncio.run(agent._gate({"tool_name": tool}, None, None)))

    agent = session(script, tokens=600)
    assert not denied(agent, "WebSearch")
    agent.llm.charge(480)
    assert denied(agent, "WebSearch") and denied(agent, "mcp__engine__fetch")
    assert not denied(agent, "mcp__engine__finish")

    agent = session(script)
    agent.spent_turns = agent.turns - 2
    assert denied(agent, "WebSearch") and not denied(agent, "mcp__engine__finish")


def test_finish_that_crosses_the_token_limit_still_counts(session, monkeypatch):
    agent = session(None, tokens=600)

    async def fake(prompt, options):
        doc = (await agent.call("fetch", {"url": URL}))[0].split("doc_id=")[1].split()[0]
        action = {"summary": "s", "scalars": [scalar(doc)]}
        yield AssistantMessage(
            [ToolUseBlock("t", "mcp__engine__finish", action)], "m", usage={"input_tokens": 900}, message_id="1"
        )
        await agent.call("finish", action)
        yield AssistantMessage([TextBlock("done")], "m", usage={"input_tokens": 1}, message_id="2")

    monkeypatch.setattr(sdk_research, "query", fake)
    items, outcome = agent.run()
    assert outcome.status == "answered" and items[0].status == "verified"


def test_long_output_counts_before_the_session_ends(session, monkeypatch):
    agent = session(None, tokens=600)

    async def fake(prompt, options):
        usage = {"input_tokens": 1, "output_tokens": 24}  # the placeholder the SDK sends, whatever the real length
        yield AssistantMessage([TextBlock("x" * 3000)], "m", usage=usage, message_id="1")
        raise AssertionError("the session should have been stopped")

    monkeypatch.setattr(sdk_research, "query", fake)
    assert "token budget" in agent.run()[1].summary


def test_downloads_run_in_parallel(session, monkeypatch):
    together = threading.Barrier(3, timeout=5)  # breaks unless three downloads are in progress at once

    async def script(agent):
        real = agent.store.get
        monkeypatch.setattr(agent.store, "get", lambda url: (together.wait(), real(URL))[1])
        replies = await asyncio.gather(*(agent.call("fetch", {"url": f"{URL}?{n}"}) for n in range(3)))
        assert not any(failed for _, failed in replies)
        yield 1

    session(script).run()


def test_agent_gets_search_and_engine_tools_only(session):
    async def script(agent):
        yield 1

    options = session(script)._options()
    assert options.tools == ["WebSearch"] and options.setting_sources == [] and options.permission_mode == "dontAsk"
    assert "action" not in str(sdk_research._schema(sdk_research.Fetch)["properties"])


def test_claims_that_passed_survive_a_cut_off_correction(session):
    async def script(agent):
        doc = (await agent.call("fetch", {"url": URL}))[0].split("doc_id=")[1].split()[0]
        claims = [scalar(doc), {**scalar(doc, 99), "id": "wrong"}]
        assert (await agent.call("finish", {"summary": "s", "scalars": claims}))[1]
        yield 5000

    items, outcome = session(script, tokens=600).run()
    assert {e.id: e.status for e in items} == {"leave_share": "verified", "wrong": "rejected"}
    assert outcome.status == "answered" and outcome.summary == "s"


def test_an_allowance_is_its_own_but_counts_in_the_total(session, tmp_path, log):
    whole = LLM(Scripted(), 1000, log, tmp_path / "c")
    a, b = whole.slice(300), whole.slice(300)
    a.charge(300)
    with pytest.raises(sdk_research.BudgetExceeded):
        a.check("research")
    b.check("research")
    assert whole.used == 300
