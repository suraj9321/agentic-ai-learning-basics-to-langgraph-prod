# Phase 7: Production (Week 7)

**Goal:** by the end of the week, your agent is a real service: an HTTP API that streams, keeps
conversations in Postgres, pauses for human approval across requests and restarts, runs in Docker, knows what
every request costs, and you can design a system like it on a whiteboard with numbers.

## What you're building
`app/` is a complete, small production service: the **Nimbus support API**. It's the support agent from earlier
phases (RAG + tools + a refund that needs staff approval) behind FastAPI, plus a chat UI:

```
browser (app/static/index.html) ──POST /chat (SSE stream)──► FastAPI (app/main.py)
                                                              │ auth (API key → user + role), per-user rate limit,
                                                              │ input limits, per-user thread isolation, JSON logs
                                                              ▼
                                                   LangGraph agent (app/agent.py)
                                                   tools: search_help_center · lookup_order · request_refund ⏸
                                                              │                          (interrupt → staff approves via
                                                              ▼                           POST /staff/threads/.../resume)
                                                   Postgres: checkpoints (conversations + paused runs)
```

```bash
# 1) Local, in-memory (fastest to try)
cd 07-production && uv run uvicorn app.main:app --reload --port 8000      # → http://localhost:8000
# 2) The full stack in Docker: API + Postgres (conversations survive restarts)
cd 07-production && docker compose up --build                             # → http://localhost:8000
#    (port taken? API_PORT=8010 docker compose up --build)
```
In the UI, ask *"I bought Pro annual 3 days ago (order A-1001). Can I get a full refund?"*. The run pauses, and an
approval card appears (in a real product it would be in a staff dashboard). Approve it and the answer streams in.

## Lessons

| # | File | You learn |
|---|---|---|
| 01 | `01_api_basics.py` | FastAPI: endpoints, Pydantic validation, dependencies (auth), **Server-Sent Events**, safe errors, `TestClient` |
| 02 | `02_agent_api.py` | A guided tour of `app/`: streaming agent events, **human approval over HTTP**, the guards (401/403/409/422/429) |
| 03 | `03_postgres_persistence.py` | `PostgresSaver`: state that survives restarts, what's stored, deleting user data, pruning, `PostgresStore` |
| 04 | `04_cost_engineering.py` | Where tokens go, **prompt caching**, **model routing checked with an eval**, effort and token budgets, batch, monthly projections |
| 05 | [`05_system_design.md`](05_system_design.md) | An 8-step framework for LLM system design, estimation numbers, 2 worked designs (one is your startup idea), practice problems |

Then the mini-project: **[`project/`](project/README.md): deploy it, load test it, and harden it.**

Python you'll pick up: `async def`/`await` in a server, async generators (`yield` in an endpoint), context
managers for startup/shutdown (`lifespan`), `pydantic-settings`, dependency injection with `Depends`, `httpx`.

## Suggested week
| Day | Do |
|---|---|
| Mon | Lesson 01. Then read `app/config.py`, `app/agent.py`, `app/main.py` top to bottom. |
| Tue | Lesson 02. Run the app locally and use the UI. Open `/docs`. Try every guard with curl. |
| Wed | `docker compose up`, lesson 03. Kill the API container while a refund is pending; restart; approve. |
| Thu | Lesson 04. Then rerun it with your own traffic assumptions. |
| Fri | Lesson 05: do worked design B's missing steps + one practice problem, out loud. |
| Sat | Project: deploy + load test. `notes/interview-qa.md` for Phase 7. |

## Key concepts cheat sheet
- **Stateless servers, state in a database**: any API process can serve any request, because conversations and paused runs live in Postgres. That's what makes scaling, deploys and crash recovery boring.
- **SSE**: `event: <name>\ndata: <json>\n\n` over a normal HTTP response. One-way, proxy-friendly, perfect for token streams and progress events.
- **Validate before streaming**: once a streaming response starts, its status code is fixed. Do every check in dependencies or the request model.
- **Human-in-the-loop over HTTP**: request 1 ends at the `interrupt`; request 2 (minutes or days later, maybe on another server) resumes the thread with `Command(resume=...)`.
- **Isolation by construction**: thread keys include the user id; tools check ownership; staff-only endpoints check the role.
- **12-factor config**: settings from environment variables; secrets injected at runtime, never baked into images.
- **Docker layering**: dependencies first (cached), code last; a service-specific requirements file; models downloaded at build time; non-root user; healthcheck.
- **Cost levers, in order**: measure → caching → routing (prove it with evals) → fewer tokens in/out → effort → batch.
- **Projection**: cost per request × requests per user per day × users × 30 = your bill. Do it before choosing a price.

**Interview answer, "how would you take this agent to production?"** "Wrap it in an API that streams events
over SSE; put conversations and paused runs in a Postgres checkpointer, so servers are stateless and approvals
survive restarts; authenticate requests and pass the user's id and role as runtime context so tools enforce
permissions; rate-limit per user; validate inputs before any model call; log one structured line per request
with tokens, cost and latency; containerise with pinned dependencies; and gate deploys on the eval suite.
Then measure cost per request and cut it with caching, and with routing or a smaller model if the evals say quality holds."

## Things that will bite you (all found while building this phase)
- **Raising `HTTPException` inside a streaming endpoint fails**: the response has already started. Move checks to dependencies.
- **Sonnet 5.5 sent its final answer in one burst after a tool call** (40+ text deltas within ~10 ms), so the UI showed
  no streaming. Haiku 5.5 streamed normally. We measured it with the raw SDK to rule out our code. Measure *time to first token* and the spread, not just "does it stream".
- **The first Docker image was 5.1 GB** because it installed the whole course's dependencies. With a service-only
  `requirements.txt` it's 1.4 GB.
- **LangChain counts cache writes as `ephemeral_5m_input_tokens`**, not `cache_creation`. Our cost function had to read both.
- **Measure before routing.** Lesson 04's eval found Haiku as accurate as Sonnet on the support questions at 1/16 of the
  cost, so "Haiku, no router" beat the fancier routing design. The API now defaults to Haiku (`AGENT_MODEL`).
- **In-memory things don't scale out**: the rate limiter and the refund idempotency store live in one process's memory.
  With 2+ containers they need Redis or Postgres (project task 3).
- **Never let secrets into the image**: `.env` is in `.dockerignore`, and compose injects it at run time.

## 📺 Recommended videos & resources (by lesson)

| Lesson | Resource | Notes |
|---|---|---|
| 01 | ⭐ [FastAPI tutorial](https://fastapi.tiangolo.com/) · [Server-Sent Events](https://fastapi.tiangolo.com/tutorial/server-sent-events/) | The official tutorial is excellent: first steps, request body, dependencies, then SSE |
| 02–03 | [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence) | Checkpointers (incl. Postgres), threads, stores |
| 03 | [FastAPI in containers](https://fastapi.tiangolo.com/deployment/docker/) · [uv + Docker](https://docs.astral.sh/uv/guides/integration/docker/) | Image layering, caching, small images |
| 04 | ⭐ [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) · [Batch processing](https://platform.claude.com/docs/en/build-with-claude/batch-processing) · [Effort](https://platform.claude.com/docs/en/build-with-claude/effort) (Claude docs) | The three biggest cost levers on the provider side |
| 05 | ⭐ [Building a generative AI platform](https://huyenchip.com/2024/07/25/genai-platform.html) (Chip Huyen) | The components of a production GenAI system, step by step: a great system-design map |
| 05 | [Patterns for building LLM-based systems & products](https://eugeneyan.com/writing/llm-patterns/) (Eugene Yan) | Evals, RAG, caching, guardrails, defensive UX, collecting feedback |
| Project | [The Twelve-Factor App](https://12factor.net/) | Config, stateless processes, logs as event streams: still the standard |
| Project | [LangSmith Deployment](https://docs.langchain.com/langsmith/deployments) | The managed alternative: deploy LangGraph agents with persistence, streaming and HITL built in |
| Project | [Google Cloud Run](https://cloud.google.com/run/docs) · [Fly.io](https://fly.io/docs/) · [Render](https://render.com/docs) | Places that run a Docker container for you, with managed Postgres nearby |

## ✅ Done when
- You can explain each endpoint in `app/main.py` and why each check happens before streaming
- A refund paused in one container is approved after a restart (Postgres)
- You know your cost per request, and one lever you measured that cut it
- You've done one system-design problem out loud, with numbers, in under 45 minutes
- The project: deployed (or fully running in Docker), load tested, with at least 2 hardening tasks done
- `notes/interview-qa.md` has answers for the Phase 7 questions
