"""Research agents that run on the Claude Agent SDK.

Claude drives its own session: it searches the web, follows leads and decides when it is done. Its web search only finds
sources. Evidence can enter the registry solely through the engine's own tools, which save the document and verify every
number, exactly as for the built-in loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    HookMatcher,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    create_sdk_mcp_server,
    query,
    tool,
)
from pydantic import ValidationError

from . import prompts
from .llm import BudgetExceeded, LLMError, explain
from .research import ResearchAgent
from .sandbox import CodeRejected, SandboxError
from .schemas import Extract, Fetch, Finish, Grep, Links
from .web import FetchError

DEFAULT_MODEL = "claude-sonnet-5-5"  # false claims are caught by the engine, whichever model makes them
# Single numbers are reported only in finish, so a session cut off without warning loses them. Room is kept to wrap up.
WRAP_UP_AT = 0.8  # fraction of the session's allowance after which only finish is allowed
STOP_AT = 1.25  # fraction at which the session is cut off, leaving room for finish and one correction
WRAP_UP_TURNS = 3
WRAP_UP = "Out of time: the research budget is nearly used. Call finish now with every number you can quote from saved documents."
TOOLS = {
    "fetch": (Fetch, "Save a web document. Returns its doc_id, size and the start of its text."),
    "grep": (Grep, "Find a regular expression in a saved document, with context."),
    "links": (Links, "List a saved page's links that match a pattern, for example to find data files."),
    "extract": (Extract, "Run Python on a saved document to build a dataset, which is then verified and stored."),
    "finish": (Finish, "Report single numbers with quotes, a summary and the gaps. Ends the task."),
}


def _schema(model) -> dict:
    schema = model.model_json_schema()
    del schema["properties"]["action"]
    schema["required"] = [name for name in schema["required"] if name != "action"]
    return schema


def _fresh(usage: dict | None) -> int:
    """Input tokens processed for the first time. Cached re-reads of the session are left out of the budget."""
    return sum((usage or {}).get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens"))


def _written(content: list) -> int:
    """Rough output tokens. During a session the SDK reports only a placeholder; the true total comes at the end."""
    texts = [
        json.dumps(b.input, ensure_ascii=False) if isinstance(b, ToolUseBlock) else b.text
        for b in content
        if isinstance(b, ToolUseBlock | TextBlock)
    ]
    return sum(map(len, texts)) // 3


class SdkResearchAgent(ResearchAgent):
    def __init__(self, *args, turns: int, model: str | None, **kwargs):
        super().__init__(*args, **kwargs)
        self.turns, self.model = turns, model or DEFAULT_MODEL
        self.done: Finish | None = None
        self.refused: Finish | None = None
        self.spent_turns = 0
        self._downloads = asyncio.Semaphore(3)
        self._turn = asyncio.Lock()  # Claude may call tools in parallel; the evidence list is not thread-safe

    def _investigate(self) -> tuple[str, list[str], int]:
        return asyncio.run(self._session())

    async def call(self, name: str, args: dict) -> tuple[str, bool]:
        """Run one engine tool. Returns its text and whether it failed."""
        try:
            action = TOOLS[name][0].model_validate({**args, "action": name})
            if isinstance(action, Fetch):  # the slow part, done in parallel; _do then finds the document saved
                self.latest = None
                async with self._downloads:
                    await asyncio.to_thread(self.store.fetch, action.url)
            async with self._turn:
                if isinstance(action, Finish):
                    text, failed = self._finish(action)
                else:
                    text, failed = await asyncio.to_thread(self._do, action), False
        except ValidationError as exc:
            text, failed = f"invalid arguments:\n{explain(exc)}", True
        except (FetchError, re.error, CodeRejected, SandboxError) as exc:
            text, failed = f"error: {str(exc)[-800:]}", True
        self.log.event("research_action", task=self.task.id, action=name, result=text[:100])
        return text, failed

    def _finish(self, action: Finish) -> tuple[str, bool]:
        if self.done:
            return "already finished", False
        rejected = self._scalars(action.scalars, final=bool(self.refused))
        if rejected and not self.refused:
            self.refused = action
            return "Not finished. Fix or drop these claims and call finish again:\n" + "\n".join(rejected), True
        self.done = action
        return "Recorded. The task is complete; stop here.", False

    async def _gate(self, call: dict, tool_use_id: str | None, context) -> dict:
        """Runs before every tool call. Near the limits, only finish is allowed."""
        low = self.llm.used >= self.llm.token_budget * WRAP_UP_AT
        if call["tool_name"].endswith("__finish") or not (low or self.spent_turns > self.turns - WRAP_UP_TURNS):
            return {}
        self.log.event("research_action", task=self.task.id, action="wrap_up", result=call["tool_name"])
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": WRAP_UP,
            }
        }

    def _options(self) -> ClaudeAgentOptions:
        def wrap(name, model, description):
            @tool(name, description, _schema(model))
            async def handler(args):
                text, failed = await self.call(name, args)
                return {"content": [{"type": "text", "text": text}], "is_error": failed}

            return handler

        folder = self.root / "agent_sessions" / self.task.id
        folder.mkdir(parents=True, exist_ok=True)
        engine = create_sdk_mcp_server("engine", tools=[wrap(n, m, d) for n, (m, d) in TOOLS.items()])
        return ClaudeAgentOptions(
            model=self.model,
            system_prompt=prompts.RESEARCH_SDK,
            tools=["WebSearch"],  # no shell, no files, and no WebFetch: pages it read would bypass verification
            allowed_tools=["WebSearch", *(f"mcp__engine__{name}" for name in TOOLS)],
            mcp_servers={"engine": engine},
            strict_mcp_config=True,
            setting_sources=[],
            permission_mode="dontAsk",
            max_turns=self.turns,
            hooks={"PreToolUse": [HookMatcher(hooks=[self._gate])]},
            cwd=folder,
            extra_args={"no-session-persistence": None},
        )

    async def _session(self) -> tuple[str, list[str], int]:
        prompt = f"{self._question()}\n\nYou have at most {self.turns} turns. Call finish before they run out."
        transcript, seen, live, turns = [], set(), 0, 0
        started, problem, options = time.monotonic(), "", self._options()
        try:
            async with contextlib.aclosing(query(prompt=prompt, options=options)) as messages:
                async for message in messages:
                    if isinstance(message, AssistantMessage):
                        transcript += [
                            {"tool": b.name, "input": b.input} if isinstance(b, ToolUseBlock) else {"text": b.text}
                            for b in message.content
                            if isinstance(b, ToolUseBlock | TextBlock)
                        ]
                        for block in message.content:
                            if isinstance(block, ToolUseBlock) and block.name == "WebSearch":
                                wanted = block.input.get("query", "")
                                self.log.event("research_action", task=self.task.id, action="web_search", result=wanted)
                        live += self.llm.charge(_written(message.content))
                        if message.message_id not in seen:
                            seen.add(message.message_id)
                            turns += 1
                            self.spent_turns = turns
                            live += self.llm.charge(_fresh(message.usage))
                        finishing = any(
                            isinstance(b, ToolUseBlock) and b.name.endswith("__finish") for b in message.content
                        )
                        if not finishing:
                            self.llm.check("research", -int(self.llm.token_budget * (STOP_AT - 1)))
                    elif isinstance(message, ResultMessage):
                        total = _fresh(message.usage) + ((message.usage or {}).get("output_tokens") or 0)
                        live += self.llm.charge(total - live)
                        if message.is_error:
                            problem = "; ".join(message.errors or []) or message.result or message.subtype
        except (ClaudeSDKError, BudgetExceeded, LLMError) as exc:
            problem = problem or str(exc)
        self.llm.record("research", f"agent-sdk:{self.model}", "agent-session", options.system_prompt, prompt,
                        transcript, live, time.monotonic() - started)  # fmt: skip
        if self.refused and not self.done:  # cut off while correcting: keep the claims that did pass
            self._scalars(self.refused.scalars, final=True)
            self.done = self.refused
        if self.done:
            return self.done.summary, self.done.gaps, turns
        return f"Stopped early: {problem or 'the agent ended without finishing'}", [self.task.question], turns
