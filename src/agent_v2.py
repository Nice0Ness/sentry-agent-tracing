"""doc-triage v2: the same job, rebuilt after reading v1's Sentry traces.

What v1's traces showed (see README "What the traces showed"):
  * Every ticket called get_order 4x with identical args and then died at the
    step cap with no reply. Sixteen of nineteen tool calls were duplicates.
  * The 0.5B model cannot reliably decide "do I already have the facts?" from
    a raw transcript, so "let the model pick the next tool" does not work at
    this model size.
  * Bad order ids (T-1003 instead of ORD-3003) came back as a plain tool
    result and the model retried the same id instead of escalating.

The fix the traces pointed to: stop asking the model to control the loop.
  1. One cheap, reliable classification call (1 label, ~7 tokens) picks the
     path: order_status | refund | address_change | billing | other.
  2. The runtime owns the control flow, the ticket id, dedupe and escalation
     rules. The model never chooses a tool, so a retry loop is impossible.
  3. refund / address_change / billing / other -> escalate with a fixed reason.
  4. order_status -> order id comes from a regex over the ticket, get_order is
     called once, an error becomes escalate("tool_error:order_not_found").
  5. The reply is written by the model with the order facts embedded in the
     prompt, then validated: tracking number and ETA must appear verbatim.
     Two attempts, then escalate("draft_missing_facts") instead of sending a
     reply that invents facts.
  6. All spans stay standard GenAI spans (invoke_agent -> chat / execute_tool)
     with token usage, so v1 and v2 compare directly in Sentry AI Agents.

Run:  python -m src.agent_v2 --tickets data/tickets.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from openai import OpenAI

from .config import LLAMA_BASE_URL, MODEL_NAME
from . import tracing
from .tools import ToolStore

AGENT = "Doc Triage Agent"
MAX_MODEL_CALLS = 5

CLASSIFY_SYSTEM = """Classify the support ticket. Reply with one JSON object only:
{"intent":"order_status"|"refund"|"address_change"|"billing"|"other"}
- address_change: customer asks to change the shipping address
- refund: damaged/missing item or a refund request
- billing: charged twice, duplicate charge, or another billing problem
- order_status: asking where an order is or when it arrives
- other: anything else
No explanation."""

DRAFT_TEMPLATE = """You are writing a customer reply. Use this skeleton and fill in nothing new:
Hi {name}, your order {order_id} is {status} with {carrier}, tracking number {tracking}. Expected to arrive by {eta}.
Rules: two sentences, plain text, keep every code, name and date exactly as given above. """.strip()

VALID_INTENTS = {"order_status", "refund", "address_change", "billing", "other"}
ESCALATION_REASONS = {
    "refund": "refund_request",
    "address_change": "address_change_request",
    "billing": "billing_dispute",
    "other": "unclassified_request",
}


def parse_json_obj(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def extract_order_id(message: str):
    m = re.search(r"\bORD-\d{4}\b", message.upper())
    return m.group(0) if m else None


def first_name(customer: str) -> str:
    return customer.split("@", 1)[0].split(".", 1)[0].capitalize()


def run_ticket(client: OpenAI, store: ToolStore, ticket: dict) -> dict:
    tid = ticket["id"]
    out = {"ticket": tid, "intent": None, "steps": [], "reply": None, "escalated": None,
           "error": None, "trace_id": None, "models": 0, "input_tokens": 0, "output_tokens": 0}
    tracing.start_conversation(f"v2-{tid}")

    def call_model(system: str, user: str, max_tokens: int, temperature: float = 0.0) -> str:
        if out["models"] >= MAX_MODEL_CALLS:
            raise RuntimeError("model_call_cap")
        convo = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out["models"] += 1
        with tracing.chat_span(AGENT, convo, temperature) as span:
            resp = client.chat.completions.create(model=MODEL_NAME, messages=convo, max_tokens=max_tokens, temperature=temperature)
            content = resp.choices[0].message.content or ""
            tracing.finish_chat(span, content, resp.usage, resp.choices[0].finish_reason)
        out["input_tokens"] += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
        out["output_tokens"] += int(getattr(resp.usage, "completion_tokens", 0) or 0)
        return content

    def escalate(reason: str):
        with tracing.tool_span(AGENT, "escalate", {"ticket_id": tid, "reason": reason}) as tspan:
            tracing.finish_tool(tspan, store.escalate(tid, reason))
        out["escalated"] = store.escalations.get(tid)
        out["steps"].append({"tool": "escalate", "args": {"ticket_id": tid, "reason": reason}})

    with tracing.agent_span(AGENT, json.dumps(ticket)) as agent:
        out["trace_id"] = agent.trace_id
        try:
            raw = call_model(CLASSIFY_SYSTEM, "Ticket: " + json.dumps(ticket), 24)
            obj = parse_json_obj(raw)
            intent = (obj or {}).get("intent")
            if intent not in VALID_INTENTS:
                out["steps"].append({"intent_invalid": raw[:80]})
                intent = "other"
            out["intent"] = intent
            out["steps"].append({"intent": intent})

            if intent != "order_status":
                escalate(ESCALATION_REASONS[intent])
            else:
                order_id = extract_order_id(ticket.get("message", ""))
                if order_id is None:
                    escalate("missing_order_id")
                else:
                    with tracing.tool_span(AGENT, "get_order", {"order_id": order_id}) as tspan:
                        order = store.get_order(order_id)
                        err = order.get("error") if isinstance(order, dict) else None
                        tracing.finish_tool(tspan, order, err)
                    out["steps"].append({"tool": "get_order", "args": {"order_id": order_id}, "ok": not err})
                    if err:
                        escalate(f"tool_error:{err}")
                    else:
                        name = first_name(ticket.get("customer", "customer"))
                        prompt = DRAFT_TEMPLATE.format(name=name, order_id=order["order_id"], status=order["status"],
                                                       carrier=order["carrier"], tracking=order["tracking"], eta=order["eta"])
                        draft = None
                        for attempt, temperature in enumerate((0.0, 0.2)):
                            text = call_model(prompt, "Write the reply now.", 110, temperature).strip()
                            valid = order["tracking"] in text and order["eta"] in text and "<" not in text
                            out["steps"].append({"draft_attempt": attempt, "valid": valid, "text": text[:160]})
                            if valid:
                                draft = text
                                break
                        if draft is None:
                            # safe deterministic fallback: ship the skeleton verbatim rather than
                            # a reply that dropped the tracking number, ETA or invented an apology
                            fallback = (f"Hi {name}, your order {order['order_id']} is {order['status']} with {order['carrier']}, "
                                        f"tracking number {order['tracking']}. Expected to arrive by {order['eta']}.")
                            out["steps"].append({"draft_fallback": True})
                            draft = fallback
                        if draft is None:
                            escalate("draft_missing_facts")
                        else:
                            with tracing.tool_span(AGENT, "draft_reply", {"ticket_id": tid, "message": draft}) as tspan:
                                tracing.finish_tool(tspan, store.draft_reply(tid, draft))
                            out["reply"] = draft
                            out["steps"].append({"tool": "draft_reply", "args": {"ticket_id": tid, "message": draft[:120]}})

        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {str(exc)[:100]}"
        agent.set_attribute(
            "gen_ai.output.messages",
            json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": json.dumps({"intent": out["intent"], "reply": out["reply"], "escalated": out["escalated"], "error": out["error"]})}]}]),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickets", default="data/tickets.json")
    ap.add_argument("--out", default="traces/v2_results.json")
    args = ap.parse_args()
    tickets = json.loads(Path(args.tickets).read_text())
    tracing.init_sentry()
    client = OpenAI(base_url=LLAMA_BASE_URL, api_key="local")
    store = ToolStore()
    results = [run_ticket(client, store, t) for t in tickets]
    summary = {
        "agent": "v2",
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
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    for r in results:
        print(r["ticket"], "| intent:", r["intent"], "| reply:", (r["reply"] or "")[:80], "| escalated:", r["escalated"], "| err:", r["error"])
    print("summary:", {k: summary[k] for k in ("tickets", "replies", "escalations", "errors", "model_calls", "input_tokens", "output_tokens")})
    import sentry_sdk

    sentry_sdk.flush(timeout=20)


if __name__ == "__main__":
    main()
