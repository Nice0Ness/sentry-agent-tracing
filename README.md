# doc-triage: what Sentry Agent Tracing showed about my 0.5B support agent

A support-triage agent running on a local **Qwen2.5-0.5B-Instruct** model
(llama.cpp server, OpenAI-compatible API) that reads a ticket, looks up the
order, and either drafts the customer reply or escalates to a human.
Everything here is synthetic demo data.

The interesting part is not the agent. It is what the Sentry traces showed
when I ran v1, and what changed when I rebuilt it (v2) based on those traces.

## What the traces showed (v1 -> v2)

5 tickets, same model, same prompt budget. Numbers from `traces/v1_results.json`
and `traces/v2_results.json` (and the Sentry AI Agents view):

| Metric | v1 (naive loop) | v2 (traces read) |
|---|---|---|
| Tickets answered with a reply | 1 / 5 (ungrounded) | 1 / 5 (grounded, T-1001) |
| Escalated safely | 0 / 5 | 4 / 5 |
| Tickets failing at the step cap | 4 / 5 | 0 / 5 |
| Model calls | 19 | 6 |
| Input / output tokens | 5,174 / 362 | 830 / 82 |
| Tool calls (total / unique) | 18 / 5 | 7 / 7 |
| Duplicate `get_order` calls | 13 | 0 |

### Failure 1: the model calls `get_order` forever

v1 gave the model the transcript and let it pick the next action. On every
ticket it called `get_order` with the same order id 4 times in a row and then
hit `MAX_STEPS=4` with no reply:

```
T-1001  get_order({"order_id":"ORD-1042"}) x4  -> step_cap_reached
T-1002  get_order({"order_id":"ORD-2001"}) x4  -> step_cap_reached
T-1003  get_order({"order_id":"T-1003"})   x4  -> step_cap_reached   # bad id, retried 4x
T-1004  get_order({"order_id":"ORD-4044"}) x4  -> step_cap_reached
T-1005  get_order({"order_id":"ORD-9999"}) x2  -> "order not found" (only one that finished)
```

The Sentry trace makes it obvious: `invoke_agent` has 4 child `chat` spans
and 4 `execute_tool get_order` spans with identical arguments, each tool
result followed by another identical call. 13 of 18 tool calls were
duplicates, and the 4 duplicate loops burned 81% of v1's input tokens.

A 0.5B model cannot be trusted to decide "do I already have the facts?" from a
raw transcript. The trace pointed at the architecture, not the prompt:
**don't let the model control the loop.**

### Failure 2: a bad order id is retried instead of escalated

T-1003's message contains `ORD-3003`; v1's model extracted `T-1003`, got
`{"error": "order_not_found"}`, and repeated the same call until the cap.
The trace shows `execute_tool get_order` with `gen_ai.tool.call.result`
`order_not_found` followed by the same `gen_ai.tool.call.arguments` again.

### Failure 3: no grounded reply ever gets written

v1 never called `draft_reply` at all. Its only finished ticket (T-1005,
unknown order) answered with *"The order is not found. Please check the order
ID and try again."* - an ungrounded `final` produced without any successful
`get_order`. So v1 produced 0 grounded replies in 5 tickets, while spending
19 model calls: the trace shows the budget going into the duplicate loop
instead of into the actual reply.

## What v2 does instead

1. **Separate deciding from writing.** One cheap classification call
   (`{"intent": ...}`, ~7 output tokens) chooses the path. That is the one
   thing the 0.5B model does 100% reliably (5/5 tickets).
2. **The runtime owns the loop.** The order id comes from a regex over the
   ticket, `get_order` is called at most once, and the model never chooses a
   tool - so a retry loop is structurally impossible.
3. **Escalation is deterministic.** `refund` -> `refund_request`,
   `address_change` -> `address_change_request`, `billing` -> `billing_dispute`,
   a failed lookup -> `tool_error:order_not_found`. No extra model turn.
4. **Replies are validated.** The draft must contain the tracking number and
   ETA from the real order facts, with no placeholders. If two attempts fail,
   the runtime falls back to a templated reply (or escalates), never to an
   invented one.
5. **Every step is still a standard GenAI span** (`invoke_agent` -> `chat` /
   `execute_tool`, with `gen_ai.usage.*`), so v1 and v2 sit side by side in
   Sentry's AI Agents view and in **Conversations** (`v1-*` vs `v2-*`).

v2 result (from `traces/v2_results.json`):

```
T-1001  order_status    draft_reply: Hi Alice, your order ORD-1042 is in_transit
                         with NZ Post, tracking number NZ987654321.
                         Expected to arrive by 2026-12-24.
T-1002  refund          escalate refund_request
T-1003  address_change  escalate address_change_request
T-1004  billing         escalate billing_dispute
T-1005  order_status    get_order ORD-9999 -> tool_error:order_not_found -> escalate
```

## Demo video

`demo/doc-triage-demo.webm` (also on the DEV submission post) walks through:
the v1 trace tree with the duplicate `get_order` loop, the Sentry AI Agents
overview, the Conversations view, and a live v2 run.

## Screenshots

- `screenshots/01-ai-agents-overview.png` - Agent Runs, LLM calls by model
  (`models/qwen2.5-0.5b-instruct-q4_k_m.gguf` auto-detected), tokens, tool
  calls, and the trace list.
- `screenshots/03-trace-detail-errors.png` - a trace waterfall with the
  `invoke_agent` root and child spans.
- `screenshots/04-tool-calls.png` - `span.op:gen_ai.execute_tool` filtered.

## How the instrumentation works

Sentry Python SDK 3.1.0, manual GenAI spans (`src/tracing.py`):

```python
sentry_sdk.init(dsn=DSN, traces_sample_rate=1.0, release="doc-triage@1.0.0",
                data_collection={"gen_ai": {"inputs": True, "outputs": True}})
```

- `invoke_agent <name>` with `sentry.op=gen_ai.invoke_agent`,
  `gen_ai.agent.name`, `gen_ai.input.messages` / `gen_ai.output.messages`
- `chat <model>` with `gen_ai.request.model`, `gen_ai.usage.input_tokens`,
  `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`
- `execute_tool <name>` with `gen_ai.tool.call.arguments`,
  `gen_ai.tool.call.result`, and `error.type` on failure
- `set_conversation_id("v1-T-1001")` / `("v2-T-1001")` groups turns in the
  Conversations view.

## Run it

Requires the local llama.cpp server:

```bash
./llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf --port 18080
```

Then:

```bash
python -m venv venv && ./venv/bin/pip install sentry-sdk openai
export SENTRY_DSN=...        # from src/config.py or your own project
python -m src.agent_v1 --tickets data/tickets.json
python -m src.agent_v2 --tickets data/tickets.json
```

`SENTRY_DSN` defaults to the demo project in `src/config.py`; override it with
your own.
