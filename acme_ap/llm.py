"""One interface over Grok (xAI) and Claude, so agents never know which model they run on.

Two calls:
  structured(...)  -> one pydantic object (extraction, risk review)
  tool_loop(...)   -> the model calls our tools as often as it needs, then submits a pydantic object

Self-correction lives here too: if the model's output does not validate against the schema, the
validation error goes back to the model and it tries again.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

MAX_SCHEMA_RETRIES = 2


class LLMError(RuntimeError):
    pass


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., object]


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[dict] = field(default_factory=list)


def _submit_tool(schema: type[BaseModel]) -> dict:
    return {"name": "submit", "description": f"Submit your final {schema.__name__}. Call exactly once, last.",
            "parameters": schema.model_json_schema()}


def _run_tool(tools: dict[str, Tool], name: str, args: dict, usage: Usage) -> str:
    tool = tools.get(name)
    if tool is None:
        result = {"error": f"unknown tool {name}"}
    else:
        try:
            result = tool.fn(**args)
        except Exception as exc:  # report tool failures back to the model rather than crash the loop
            result = {"error": f"{type(exc).__name__}: {exc}"}
    usage.tool_calls.append({"tool": name, "args": args, "result": result})
    return json.dumps(result, default=str)


class Claude:
    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
        self.name = f"claude:{self.model}"
        self.usage = Usage()

    def _count(self, resp) -> None:
        self.usage.calls += 1
        self.usage.input_tokens += resp.usage.input_tokens
        self.usage.output_tokens += resp.usage.output_tokens

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        # Constrained decoding rejects schemas with many nullable fields ("Schema is too complex"), so the
        # answer comes back through the submit tool and is validated (and retried) on our side instead.
        return self.tool_loop(system, user, [], schema, max_turns=MAX_SCHEMA_RETRIES + 1, effort="low")

    def tool_loop(self, system: str, user: str, tools: list[Tool], schema: type[T], max_turns: int = 8,
                  effort: str = "medium") -> T:
        by_name = {t.name: t for t in tools}
        api_tools = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]
        submit = _submit_tool(schema)
        api_tools.append({"name": submit["name"], "description": submit["description"],
                          "input_schema": submit["parameters"]})
        messages: list[dict] = [{"role": "user", "content": user}]
        for _ in range(max_turns):
            resp = self.client.messages.create(model=self.model, max_tokens=16000, system=system,
                                               tools=api_tools, messages=messages,
                                               output_config={"effort": effort})
            self._count(resp)
            if resp.stop_reason == "refusal":
                raise LLMError(f"{self.name} refused")
            messages.append({"role": "assistant", "content": resp.content})
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses:
                messages.append({"role": "user", "content": "Call the submit tool with your final answer now."})
                continue
            results, final = [], None
            for b in uses:
                if b.name == "submit":
                    try:
                        final = schema.model_validate(b.input)
                        results.append({"type": "tool_result", "tool_use_id": b.id, "content": "received"})
                    except ValidationError as exc:
                        results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                        "content": f"Schema validation failed, fix and resubmit: {exc}"})
                else:
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": _run_tool(by_name, b.name, dict(b.input), self.usage)})
            if final is not None:
                return final
            messages.append({"role": "user", "content": results})
        raise LLMError(f"{self.name} did not submit within {max_turns} turns")


class Grok:
    """xAI's API is OpenAI-compatible, so the OpenAI SDK talks to it with a different base URL.
    Default model: the fast non-reasoning Grok. It scored 20/20 on the evals at ~7 s an invoice; the
    reasoning models took 30 s to 4 min on the same invoice. Set GROK_MODEL to use another."""

    def __init__(self, model: str | None = None):
        from openai import OpenAI

        key = os.environ.get("XAI_API_KEY")
        if not key:
            raise LLMError("XAI_API_KEY is not set")
        self.client = OpenAI(api_key=key, base_url=os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1"))
        self.model = model or os.environ.get("GROK_MODEL", "grok-4.20-0309-non-reasoning")
        self.name = f"grok:{self.model}"
        self.usage = Usage()

    def _count(self, resp) -> None:
        self.usage.calls += 1
        if resp.usage:
            self.usage.input_tokens += resp.usage.prompt_tokens
            self.usage.output_tokens += resp.usage.completion_tokens

    def structured(self, system: str, user: str, schema: type[T]) -> T:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for _ in range(MAX_SCHEMA_RETRIES + 1):
            resp = self.client.chat.completions.parse(model=self.model, messages=messages, response_format=schema)
            self._count(resp)
            msg = resp.choices[0].message
            if msg.parsed is not None:
                return msg.parsed
            messages += [{"role": "assistant", "content": msg.content or ""},
                         {"role": "user", "content": f"That was not valid {schema.__name__} JSON. Try again."}]
        raise LLMError(f"{self.name} returned no valid {schema.__name__}")

    def tool_loop(self, system: str, user: str, tools: list[Tool], schema: type[T], max_turns: int = 8) -> T:
        by_name = {t.name: t for t in tools}
        api_tools = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                       "parameters": t.parameters}} for t in tools]
        api_tools.append({"type": "function", "function": _submit_tool(schema)})
        messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for _ in range(max_turns):
            resp = self.client.chat.completions.create(model=self.model, messages=messages, tools=api_tools)
            self._count(resp)
            msg = resp.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                messages.append({"role": "user", "content": "Call the submit tool with your final answer now."})
                continue
            final = None
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError as exc:
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": f"Invalid JSON: {exc}"})
                    continue
                if call.function.name == "submit":
                    try:
                        final = schema.model_validate(args)
                        content = "received"
                    except ValidationError as exc:
                        content = f"Schema validation failed, fix and resubmit: {exc}"
                else:
                    content = _run_tool(by_name, call.function.name, args, self.usage)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            if final is not None:
                return final
        raise LLMError(f"{self.name} did not submit within {max_turns} turns")


API_KEYS = {"grok": "XAI_API_KEY", "claude": "ANTHROPIC_API_KEY", "offline": None}


def available_models() -> list[str]:
    """Models with their API key set, in order of preference; offline always."""
    return [m for m, key in API_KEYS.items() if key is None or os.environ.get(key)]


def _provider(name: str):
    if name == "grok":
        return Grok()
    if name == "claude":
        return Claude()
    raise ValueError(f"Unknown model '{name}'. Use grok, claude or offline.")


def get_llm(name: str):
    """'grok', 'claude', or 'offline' (None: every agent falls back to its rule-based path).
    The approval auditor runs on the other provider when its key is set: two models share fewer blind spots."""
    if name == "offline":
        return None
    llm = _provider(name)
    other = next((m for m, key in API_KEYS.items() if key and m != name and os.environ.get(key)), None)
    llm.auditor = _provider(other) if other else llm
    return llm


def label(llm) -> str:
    if llm is None:
        return "offline"
    return llm.name if llm.auditor is llm else f"{llm.name}, auditor {llm.auditor.name}"


def total_usage(llm) -> Usage:
    """Calls and tokens across the main model and the auditor."""
    total = Usage()
    for m in ([] if llm is None else [llm] if llm.auditor is llm else [llm, llm.auditor]):
        total.calls += m.usage.calls
        total.input_tokens += m.usage.input_tokens
        total.output_tokens += m.usage.output_tokens
    return total
