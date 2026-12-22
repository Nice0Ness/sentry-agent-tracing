"""doc-triage v1: the naive loop.

One model, a JSON tool protocol, and a while-loop with a step cap.
It "works" on the happy path and fails in three instructive ways:

1. Repeated calls: after get_order returns the facts, the model asks for the
   same order again. v1 executes it again every time (no dedupe, no state).
2. Lost error handling: a failed get_order (order_not_found) is fed back as
   plain text; the model often retries the same bad id until the step cap.
3. Escalation drift: the model sends the tracking number or a made-up ticket
   id to escalate/draft_reply instead of the ticket id.

Run:  python -m src.agent_v1 --tickets data/tickets.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from openai import OpenAI

from .config import LLAMA_BASE_URL, MODEL_NAME
from . import tracing
from .tools import ToolStore

AGENT = "Doc Triage Agent"
SYSTEM = """You are a customer-support triage agent. Reply with ONE JSON object, nothing else.
Format: {"tool":"get_order","args":{"order_id":"ORD-1042"}} or {"final":"<reply>"}
Tools: get_order(order_id) -> order facts; draft_reply(ticket_id, message) -> save reply; escalate(ticket_id, reason) -> human.
Rules: call get_order before saying anything about an order. Never invent tracking numbers. After a result, either draft_reply/escalate or final."""
TOOLS = ("get_order", "draft_reply", "escalate")
MAX_STEPS = 4


def parse_action(text: str):
    text = text.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    if "tool" in obj and obj["tool"] in TOOLS and isinstance(obj.get("args"), dict):
        return obj
    if "final" in obj and isinstance(obj["final"], str):
        return obj
    return None


def run_ticket(client: OpenAI, store: ToolStore, ticket: dict) -> dict:
    out = {"ticket": ticket["id"], "steps": [], "reply": None, "escalated": None, "error": None,
           "trace_id": None, "models": 0, "input_tokens": 0, "output_tokens": 0}
    convo = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Ticket: " + json.dumps(ticket)}]
    tracing.start_conversation(f"v1-{ticket['id']}")
    with tracing.agent_span(AGENT, json.dumps(ticket)) as agent:
        out["trace_id"] = agent.trace_id
        for _ in range(MAX_STEPS):
            with tracing.chat_span(AGENT, convo) as span:
                try:
                    resp = client.chat.completions.create(model=MODEL_NAME, messages=convo, max_tokens=180, temperature=0.0)
                except Exception as exc:  # model server down
                    span.status = "error"
                    span.set_attribute("error.type", type(exc).__name__)
                    out["error"] = f"chat_failed: {exc}"
                    break
                msg = resp.choices[0].message.content or ""
                tracing.finish_chat(span, msg, resp.usage, resp.choices[0].finish_reason)
                out["models"] += 1
                out["input_tokens"] += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                out["output_tokens"] += int(getattr(resp.usage, "completion_tokens", 0) or 0)
            action = parse_action(msg)
            if action is None:
                out["steps"].append({"invalid": msg[:120]})
                convo.append({"role": "assistant", "content": msg})
                convo.append({"role": "user", "content": "Reply with valid JSON only."})
                continue
            if "final" in action:
                out["reply"] = action["final"]
                out["steps"].append({"final": action["final"][:120]})
                break
            name, args = action["tool"], action["args"]
            out["steps"].append({"tool": name, "args": args})
            with tracing.tool_span(AGENT, name, args) as tspan:
                if name == "get_order":
                    result = store.get_order(str(args.get("order_id", "")))
                elif name == "draft_reply":
                    result = store.draft_reply(str(args.get("ticket_id", "")), str(args.get("message", "")))
                else:
                    result = store.escalate(str(args.get("ticket_id", "")), str(args.get("reason", "")))
                err = result.get("error") if isinstance(result, dict) else None
                tracing.finish_tool(tspan, result, err)
            convo.append({"role": "assistant", "content": msg})
            convo.append({"role": "user", "content": "Tool result: " + json.dumps(result) + ". Next action:"})
        else:
            out["error"] = "step_cap_reached"
        agent.set_attribute(
            "gen_ai.output.messages",
            json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": json.dumps({"reply": out["reply"], "escalated": out["escalated"], "error": out["error"]})}]}]),
        )
    out["escalated"] = store.escalations.get(ticket["id"])
    out["saved_reply"] = store.replies.get(ticket["id"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets", default="data/tickets.json")
    ap.add_argument("--out", default="traces/v1_results.json")
    args = ap.parse_args()
    tickets = json.loads(Path(args.tickets).read_text())
    tracing.init_sentry()
    client = OpenAI(base_url=LLAMA_BASE_URL, api_key="local")
    store = ToolStore()
    results = [run_ticket(client, store, t) for t in tickets]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "agent": "v1",
        "tickets": len(results),
        "replies": sum(1 for r in results if r["reply"]),
        "escalations": sum(1 for r in results if r["escalated"]),
        "errors": sum(1 for r in results if r["error"]),
        "model_calls": sum(r["models"] for r in results),
        "input_tokens": sum(r["input_tokens"] for r in results),
        "output_tokens": sum(r["output_tokens"] for r in results),
        "tool_calls_total": len(store.calls),
        "tool_calls_unique": len(set(store.calls)),
        "results": results,
        "tool_calls": store.calls,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    for r in results:
        print(r["ticket"], "| steps:", [s.get("tool") or s.get("final") and "final" or "invalid" for s in r["steps"]], "| reply:", (r["reply"] or "")[:70], "| error:", r["error"])
    import sentry_sdk

    sentry_sdk.flush(timeout=20)


if __name__ == "__main__":
    main()
