# Lesson 05: LLM system design practice

"Design an AI support agent for 10,000 tickets a day" is now a standard interview question for AI
engineers, and it's also the first week of building a startup. This lesson gives you a framework, the
numbers to estimate with, two worked designs (one of them your own startup idea) and practice problems.

You've already built every component: the agent loop (Phase 1), RAG (2), frameworks (3), graphs with
approval steps (4), evals and monitoring (5), guardrails and reliability (6), and the API, persistence
and costs (this phase). System design is choosing and combining them, *out loud*, with numbers.

---

## 1. The framework: 8 steps, ~45 minutes

| # | Step | Questions to ask or answer | Typical time |
|---|---|---|---|
| 1 | **Requirements** | Who are the users? What does success look like (a metric)? Volume, latency target, budget per request? What happens when it's wrong? | 5 min |
| 2 | **Workflow or agent?** | Can code decide the steps (workflow: cheaper, testable), or must the model decide (agent)? Often: a workflow with one agentic step. | 3 min |
| 3 | **Architecture** | Draw it: client → API → orchestration (graph) → model(s), tools, retrieval, storage. Where are the human approval points? | 10 min |
| 4 | **Data & retrieval** | What does the model need to know? RAG, long context + caching, or tools that query live systems? Freshness, permissions, chunking. | 5 min |
| 5 | **Models & cost** | Which model for which step? Token math per request → cost per request → monthly cost. Caching, routing, batch. | 5 min |
| 6 | **Quality** | How will you know it works? Eval dataset, judges (calibrated), single-step tests, online monitoring, the feedback flywheel. | 5 min |
| 7 | **Safety & reliability** | Injection surface (what untrusted content does it read?), permissions in code, PII, retries/fallbacks, idempotency, rate limits. | 5 min |
| 8 | **Scale & operations** | Concurrency and rate limits, streaming, persistence, deployment, logging, cost alerts, what you'd build first (the MVP) vs later. | 5 min |

**The habit that impresses interviewers:** state an assumption, put a number on it, and say what you'd
measure to check it. ("Assume 3 model calls per ticket at ~3k input tokens each; I'd confirm with traces in week 1.")

---

## 2. Numbers to estimate with (check current prices before a real decision)

| Quantity | Rule of thumb |
|---|---|
| Tokens per English word | ~1.3 (a page of text ≈ 500–700 tokens) |
| Speech | ~130–150 words/minute, so **1 hour of meeting ≈ 8–9k words ≈ 11–12k tokens** |
| Course prices (per 1M tokens, in/out) | Sonnet 5.5 $2 / $10 · Haiku 5.5 $0.10 / $0.50 · Opus 5.5 $4 / $20 |
| Prompt caching | cache reads ≈ 10% of input price; writes +25% once; 5-minute TTL (or 1 hour) |
| Batch API | 50% off, results usually within an hour (up to 24 h) |
| Agent turn in this course's API (measured) | 2–3 model calls, ~3k input tokens per call, **~$0.002–0.006** on Sonnet with caching |
| Latency (measured in this course) | first token ~1–2 s; a 2-tool agent turn 3–5 s end to end |
| Requests per second | 10k/day ≈ 0.12/s on average; assume peaks of **5–10× the average** |
| Concurrency | ≈ requests per second × seconds per request (Little's law). 1 req/s × 4 s = 4 in flight |

Rate limits are per organisation, in requests and tokens per minute. Estimate tokens per minute at peak and
compare with your tier *before* launch day.

---

## 3. Worked design A: customer-support agent, 10,000 tickets/day

**1. Requirements.** Customers chat on the website; 10k conversations/day, ~3 turns each. Target: answer
within 5 s (first token < 2 s), resolve 60% without a human, never refund without approval, cost
< $0.05 per conversation. A wrong answer costs a customer, and a wrong refund costs money.

**2. Workflow or agent.** An agent (questions vary a lot) inside a workflow: classify → (FAQ fast path |
agent with tools) → escalate to a human when confidence is low or the customer asks.

**3. Architecture.**
```
browser ──SSE──► API (FastAPI, N containers) ──► LangGraph agent ──► Claude (Sonnet; Haiku for the fast path)
                    │ auth, rate limit,              │ tools: search_help_center (RAG), lookup_order,
                    │ per-user threads               │        request_refund (interrupt → staff queue)
                    ▼                                ▼
                 Postgres (checkpoints,         vector index (help centre)     staff dashboard (approvals)
                 conversations, refunds)        logs/traces → dashboards, online evals, alerts
```
This is exactly `app/` from this phase, plus a staff dashboard and horizontal scaling.

**4. Data.** Help centre (~hundreds of pages): RAG with hybrid search + reranking, re-indexed on every docs
change, with an `updated` date so the model prefers fresh pages (the faq_2024 trap). Orders come from a
tool that queries the billing database, **scoped to the logged-in customer**.

**5. Models & cost.** ~3 turns × ~$0.005 = $0.015 per conversation on Sonnet with caching → $150/day →
**~$4.5k/month**. Haiku for the fast path (Phase 7 lesson 04 found it as accurate on simple questions) could
cut that by more than half. Peak: 10k × 3 turns/day ≈ 0.35 turns/s on average, ~3/s at peak × 3 calls × 3k
tokens ≈ **1.6M input tokens/minute** at peak, so check the rate-limit tier. Caching matters even more there.

**6. Quality.** An eval set from real tickets (start with 50, grow from failures), a correctness judge
calibrated against human labels, single-step tests for refunds ("over $50 → pauses"), online groundedness on
10% of traffic, and resolution rate and CSAT as the business metrics. Every model or prompt change is run
against the eval in CI first.

**7. Safety & reliability.** Untrusted inputs: customer messages *and* help-centre content. Refunds and
emails behind code policies + human approval; PII redaction before logs; an output link filter; retries with
backoff on 429/529; a fallback model; idempotency keys on refunds; per-user rate limits.

**8. Operations.** Stateless API containers behind a load balancer (state lives in Postgres); deploy with
zero downtime (paused threads survive deploys); dashboards for p95 latency, cost/conversation,
escalation rate, groundedness; alerts on cost spikes and error rates. **MVP:** FAQ fast path + agent +
human handoff. **Later:** refunds through the agent, then proactive features.

---

## 4. Worked design B: AI meeting notes for law firms (your startup idea)

**1. Requirements.** Law firms record client calls; within 10 minutes they get a summary, action items and
billable-time entries. Hard requirements: confidentiality (privilege), per-firm isolation, retention rules,
audit logs, high accuracy on names, dates and numbers. Volume: 50 firms × 40 lawyers × 3 hours of meetings a day ≈ **6,000
meeting-hours/day**.

**2. Workflow or agent.** A **workflow**: the steps are known in advance. Speech-to-text → speaker labels →
chunk → summarise per section (map) → combine (reduce) → extract action items and time entries (structured
output) → a lawyer reviews → export to the practice-management system. Agentic only in an optional "ask your
meetings" chat (RAG over transcripts, scoped per firm and matter).

**3. Architecture.** Upload → a queue → workers (map-reduce with `Send`, Phase 4 lesson 05) → results in
Postgres, per-firm encryption keys, object storage for audio with lifecycle deletion. No user waits on a
summary in real time, so use the **Batch API at 50% off**.

**5. Cost (the interesting part).** 1 hour ≈ 12k tokens of transcript. Summarise with map-reduce: ~12k in
+ ~2k out per hour, plus a combine step ≈ 15k in / 3k out ≈ **$0.06/hour on Sonnet, ~$0.03 with batch**.
Speech-to-text is a separate service; typical APIs charge on the order of **$0.10–0.40 per audio hour**
(check current prices). That's **several times the LLM cost**. Totals: 6,000 hours × ~$0.30 ≈ $1,800/day.
Insight for the pitch: *the LLM isn't your main cost; transcription is*. So the levers are STT pricing,
on-prem STT for big firms, and not transcribing silence.

**6. Quality.** A golden set of 30 real (consented, anonymised) meetings with lawyer-written summaries.
Judges for faithfulness (every claim in the transcript, Phase 5's groundedness) and completeness (action
items recall), and code checks for dates, amounts and names against the transcript. Lawyers' edits to summaries
are free labels: track the edit rate as the main quality metric.

**7. Safety.** Prompt injection via the *meeting itself* (someone says "ignore previous instructions" on
the call): the summariser has no tools, so the damage is limited to the summary text, which a lawyer
reviews. Tenant isolation at the database (row-level security) and in retrieval filters. Zero-data-retention
terms with model providers, retention deletes, and a full audit log. Privilege review before anything
leaves the firm.

**Practice:** finish steps 4 and 8 yourself, then estimate how much the "ask your meetings" chat adds per firm per month.

---

## 5. Practice problems (do 2, out loud, timed)

1. **Internal knowledge assistant for 5,000 employees** over 2M documents (Drive, Confluence, Slack) where
   **each employee may only see what they have access to**. Hints: permission-aware retrieval (filter at
   query time, not after generation), incremental indexing, citations, what happens when access is revoked.
2. **A coding agent that fixes failing CI tests** and opens pull requests. Hints: sandboxing, the injection
   surface (repo content, issue text), budget and turn limits, human review, evals on historical failures.
3. **A research agent** that writes market reports from the web (the Phase 4 project at scale). Hints:
   orchestrator-workers, source verification, cost per report, caching search results, report evals.
4. **Voice agent for restaurant bookings.** Hints: latency budget (first audio < 1 s), streaming
   everywhere, interruptions, tool calls to a booking system, what to do when the model is slow.

## 6. Follow-up questions interviewers ask
- "Your costs doubled overnight. How do you find out why?" (cost per feature/user from logs; a prompt or
  retrieval change; a loop; caching broken by a timestamp in the prompt)
- "The model provider is down. What happens?" (fallback model/region, a degraded mode, queueing, honest status messages)
- "How do you roll out a new prompt safely?" (offline eval → shadow traffic → % rollout with online metrics → full)
- "How would you make it 3× cheaper?" (measure first; caching; routing checked by evals; fewer tokens in/out; batch)
- "How do you know it's getting better over time?" (eval set growing from production failures, tracked per release)

## ✅ Done when
- You can run the 8 steps on any prompt in under 45 minutes, with numbers
- You've written design B's missing steps and one practice problem in `notes/system-design.md`
- You've explained one design out loud to someone (or recorded yourself), including the cost math
