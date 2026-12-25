"""Provider-agnostic LLM access. A provider turns (system, prompt) into text; everything else is shared."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .log import Log

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    pass


class BudgetExceeded(Exception):
    pass


@dataclass
class Reply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class Provider(Protocol):
    name: str

    def generate(self, system: str, prompt: str) -> Reply: ...


class AnthropicProvider:
    """Uses the official SDK, which finds credentials itself."""

    def __init__(self, model: str | None = None):
        import anthropic

        self.model = model or "claude-opus-5-6"
        self.name = f"anthropic:{self.model}"
        self.client = anthropic.Anthropic()

    def generate(self, system: str, prompt: str) -> Reply:
        with self.client.messages.stream(
            model=self.model,
            max_tokens=64_000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            message = stream.get_final_message()
        if message.stop_reason != "end_turn":
            raise LLMError(f"model stopped early: {message.stop_reason}")
        text = "".join(b.text for b in message.content if b.type == "text")
        return Reply(text, message.usage.input_tokens, message.usage.output_tokens)


class OpenAICompatibleProvider:
    """Any server with a /chat/completions endpoint: OpenAI, vLLM, Ollama, LM Studio, gateways."""

    def __init__(self, model: str | None = None):
        if not model:
            raise LLMError("--model is required with the openai provider")
        self.model = model
        self.name = f"openai:{model}"
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def generate(self, system: str, prompt: str) -> Reply:
        key = os.environ.get("OPENAI_API_KEY")
        response = httpx.post(
            f"{self.base}/chat/completions",
            headers={"Authorization": f"Bearer {key}"} if key else {},
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
            timeout=600,
        )
        if response.status_code != 200:
            raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
        body = response.json()
        choice = body["choices"][0]
        if choice.get("finish_reason") not in ("stop", None):
            raise LLMError(f"model stopped early: {choice['finish_reason']}")
        usage = body.get("usage") or {}
        return Reply(choice["message"]["content"], usage.get("prompt_tokens"), usage.get("completion_tokens"))


class ClaudeCLIProvider:
    """Uses an existing `claude` login. Tools are disabled, so it is a plain completion."""

    def __init__(self, model: str | None = None):
        self.model = model or "claude-opus-5-6"
        self.name = f"claude-cli:{self.model}"

    def generate(self, system: str, prompt: str) -> Reply:
        command = ["claude", "-p", "--model", self.model, "--output-format", "json", "--tools", "", "--system-prompt",
                   system, "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]  # fmt: skip
        try:
            done = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=900)
            body = json.loads(done.stdout)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            raise LLMError(f"claude CLI failed: {exc}") from None
        if body.get("is_error"):
            raise LLMError(f"claude CLI: {body.get('result')}")
        usage = body.get("usage", {})
        read = sum(usage.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return Reply(body["result"], read, usage.get("output_tokens"))


class FileBridgeProvider:
    """Exchanges prompts and answers through a folder, so any external agent or person can act as the model.

    Writes requests/<key>.md and waits for responses/<key>.json. An existing answer is reused, so an interrupted
    experiment resumes where it stopped.
    """

    def __init__(self, folder: Path, timeout: int = 3600):
        self.name = "file-bridge"
        self.folder, self.timeout = folder, timeout
        for sub in ("requests", "responses"):
            (folder / sub).mkdir(parents=True, exist_ok=True)

    def generate(self, system: str, prompt: str) -> Reply:
        text = f"{system}\n\n---\n\n{prompt}\n"
        key = hashlib.sha256(text.encode()).hexdigest()[:12]
        answer = self.folder / "responses" / f"{key}.json"
        if not answer.exists():
            request = self.folder / "requests" / f"{key}.md"
            partial = request.with_suffix(".tmp")
            partial.write_text(text)
            partial.rename(request)
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if answer.exists() and (body := answer.read_text()).strip():
                try:
                    json.loads(body)
                    return Reply(body)
                except json.JSONDecodeError:
                    time.sleep(3)  # may still be being written; if it stays broken, let the repair loop see it
                    return Reply(answer.read_text())
            time.sleep(0.5)
        raise LLMError(f"no answer for request {key} after {self.timeout}s")


def make_provider(kind: str, model: str | None, bridge: Path | None) -> Provider:
    if kind == "bridge":
        if bridge is None:
            raise LLMError("--bridge-dir is required with the bridge provider")
        return FileBridgeProvider(bridge)
    return {"anthropic": AnthropicProvider, "openai": OpenAICompatibleProvider, "claude-cli": ClaudeCLIProvider}[kind](
        model
    )


@dataclass
class LLM:
    """Structured completion with validation, repair, budget and a record of every call."""

    provider: Provider
    token_budget: int
    log: Log
    record_dir: Path
    repairs: int = 2
    used: int = 0
    calls: int = 0
    estimated_usage: bool = False
    parent: LLM | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def slice(self, tokens: int) -> LLM:
        """The same model with an allowance of its own. What it spends also counts here."""
        return LLM(self.provider, tokens, self.log, self.record_dir, self.repairs, parent=self)

    def complete(self, role: str, system: str, prompt: str, schema: type[T], reserve: int = 0) -> T:
        """`reserve` tokens are kept back for later calls: this one is refused if fewer are left."""
        contract = (
            f"\n\nReply with one JSON object and nothing else. It must validate against this JSON Schema:\n"
            f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
        )
        request, problem = prompt + contract, ""
        for attempt in range(self.repairs + 1):
            self.check(role, reserve)
            started = time.monotonic()
            reply = self.provider.generate(system, request)
            self._account(role, schema, system, request, reply, time.monotonic() - started, attempt)
            try:
                return schema.model_validate(parse_json(reply.text))
            except (ValidationError, ValueError) as exc:
                problem = explain(exc)
                self.log.event("llm_invalid_output", role=role, attempt=attempt, problem=problem[:500])
                request = (
                    f"{prompt}{contract}\n\nYour previous reply was:\n{reply.text}\n\n"
                    f"It was rejected:\n{problem}\n\nReturn the full corrected JSON object."
                )
        raise LLMError(f"{role}: no valid {schema.__name__} after {self.repairs + 1} attempts: {problem}")

    def check(self, role: str, reserve: int = 0) -> None:
        if self.used >= self.token_budget - reserve:
            raise BudgetExceeded(f"token budget: {self.used} used of {self.token_budget - reserve} for {role}")

    def charge(self, tokens: int) -> int:
        with self._lock:
            self.used += tokens
        if self.parent:
            self.parent.charge(tokens)
        return tokens

    def _account(self, role, schema, system, request, reply, seconds, attempt):
        measured = reply.input_tokens is not None and reply.output_tokens is not None
        tokens = (
            reply.input_tokens + reply.output_tokens
            if measured
            else (len(system) + len(request) + len(reply.text)) // 4
        )
        self.charge(tokens)
        self.record(role, self.provider.name, schema.__name__, system, request, reply.text, tokens, seconds, attempt,
                    not measured)  # fmt: skip

    def record(self, role, provider, schema, system, prompt, response, tokens, seconds, attempt=0, estimated=False):
        """Save one call or agent session. Its tokens must already be charged."""
        if self.parent:
            self.calls += 1
            return self.parent.record(role, provider, schema, system, prompt, response, tokens, seconds, attempt, estimated)
        with self._lock:
            self.calls += 1
            self.estimated_usage |= estimated
            index = self.calls
        self.record_dir.mkdir(parents=True, exist_ok=True)
        entry = {"role": role, "schema": schema, "provider": provider, "attempt": attempt, "tokens": tokens,
                 "tokens_estimated": estimated, "system": system, "prompt": prompt, "response": response}  # fmt: skip
        (self.record_dir / f"{index:03d}-{role}.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False))
        self.log.event("llm_call", role=role, tokens=tokens, total=self.used, seconds=round(seconds, 1))


def explain(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "\n".join(f"- {'.'.join(map(str, e['loc'])) or 'object'}: {e['msg']}" for e in exc.errors()[:20])
    return str(exc)


def parse_json(text: str) -> object:
    text = text.strip()
    if fenced := re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL):
        text = fenced.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    return value
