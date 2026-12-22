"""Thin helpers for manual GenAI spans with Sentry SDK 3.x."""
from __future__ import annotations

import json
from contextlib import contextmanager

import sentry_sdk
from sentry_sdk.ai import set_conversation_id

from .config import SENTRY_DSN, ENVIRONMENT, RELEASE, MODEL_NAME


def init_sentry():
    sentry_sdk.init(
        dsn=SENTRY_DSN,
        environment=ENVIRONMENT,
        release=RELEASE,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )


def start_conversation(conversation_id: str):
    sentry_sdk.traces.new_trace()
    set_conversation_id(conversation_id)


def _msgs(role: str, text: str) -> str:
    return json.dumps([{"role": role, "parts": [{"type": "text", "content": text}]}])


@contextmanager
def agent_span(agent_name: str, ticket_text: str):
    with sentry_sdk.start_span(
        name=f"invoke_agent {agent_name}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent_name,
            "gen_ai.input.messages": _msgs("user", ticket_text),
        },
    ) as span:
        yield span


@contextmanager
def chat_span(agent_name: str, convo: list[dict], temperature: float = 0.0):
    with sentry_sdk.start_span(
        name=f"chat {MODEL_NAME}",
        attributes={
            "sentry.op": "gen_ai.chat",
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": MODEL_NAME,
            "gen_ai.provider.name": "openai",
            "gen_ai.agent.name": agent_name,
            "gen_ai.request.temperature": temperature,
            "gen_ai.input.messages": json.dumps(
                [{"role": m["role"], "parts": [{"type": "text", "content": m["content"]}]} for m in convo]
            ),
        },
    ) as span:
        yield span


def finish_chat(span, content: str, usage, finish_reason: str = "stop"):
    span.set_attribute(
        "gen_ai.output.messages",
        json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": content}]}]),
    )
    span.set_attribute("gen_ai.response.finish_reasons", json.dumps([finish_reason]))
    if usage is not None:
        prompt_tokens = getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", 0) or 0
        span.set_attribute("gen_ai.usage.input_tokens", int(prompt_tokens))
        span.set_attribute("gen_ai.usage.output_tokens", int(completion_tokens))


@contextmanager
def tool_span(agent_name: str, tool_name: str, args: dict):
    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": agent_name,
            "gen_ai.tool.name": tool_name,
            "gen_ai.tool.call.arguments": json.dumps(args),
        },
    ) as span:
        yield span


def finish_tool(span, result: dict, error: str | None = None):
    span.set_attribute("gen_ai.tool.call.result", json.dumps(result))
    if error:
        span.status = "error"
        span.set_attribute("error.type", error)
