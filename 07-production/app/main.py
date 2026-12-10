"""
The Nimbus support API: the agent from agent.py, served over HTTP with streaming.

Endpoints
  GET  /                                 the chat UI (static/index.html)
  GET  /health                           liveness check for the load balancer / Docker
  POST /chat                             send a message → Server-Sent Events: token, tool, interrupt, done, error
  GET  /threads/{thread_id}              the conversation so far (+ a pending approval, if any)
  POST /staff/threads/{user}/{thread}/resume   STAFF ONLY: approve/decline a pending refund → SSE

Production concerns handled here (each one is a lesson in this phase):
  auth (API key → user + role), per-user rate limiting, input size limits, per-user thread isolation,
  a Postgres checkpointer with a connection pool (or in memory for dev), streaming, structured logs
  with cost and latency per request, and friendly errors that don't leak internals.

Run locally (from the repo root):
    cd 07-production && uv run uvicorn app.main:app --reload --port 8000     → open http://localhost:8000
("07-production" can't be part of a Python module name because it starts with a digit, hence the cd.)
"""

import json
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from course_utils.evals import cost_of

from .agent import UserContext, build_agent, get_retriever
from .config import get_settings

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("nimbus-api")
STATIC = Path(__file__).parent / "static"


# ---------------------------------------------------------------------------
# Startup / shutdown: create the checkpointer and the agent ONCE per process
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 🐍 PYTHON NOTE: code before `yield` runs at startup, code after it at shutdown.
    s = get_settings()
    get_retriever()   # load the embedding models now, not during the first user's request
    if s.database_url:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        # A POOL of connections shared by all requests (opening a connection per request is slow).
        # These connection settings are the ones the LangGraph docs require for the Postgres saver.
        async with AsyncConnectionPool(s.database_url, max_size=10, open=False,
                                       kwargs={"autocommit": True, "prepare_threshold": 0,
                                               "row_factory": dict_row}) as pool:
            checkpointer = AsyncPostgresSaver(pool)
            await checkpointer.setup()   # creates the tables on first run (safe to call every time)
            app.state.agent = build_agent(checkpointer)
            log.info(json.dumps({"event": "startup", "checkpointer": "postgres"}))
            yield
    else:
        app.state.agent = build_agent(InMemorySaver())
        log.info(json.dumps({"event": "startup", "checkpointer": "memory (conversations are lost on restart)"}))
        yield


app = FastAPI(title="Nimbus support API", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Auth and rate limiting (FastAPI dependencies)
# ---------------------------------------------------------------------------
class User(BaseModel):
    user_id: str
    role: str


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_recent_requests: dict[str, deque] = defaultdict(deque)


def current_user(api_key: str | None = Depends(api_key_header)) -> User:
    """A DEPENDENCY: FastAPI runs it before the endpoint and passes in the result."""
    found = get_settings().api_keys().get(api_key or "")
    if not found:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")
    return User(user_id=found[0], role=found[1])


def rate_limited_user(user: User = Depends(current_user)) -> User:
    """At most N requests per user per minute (a sliding window). Phase 6 lesson 03, per user."""
    window, now = _recent_requests[user.user_id], time.time()
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= get_settings().rate_limit_per_minute:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute.")
    window.append(now)
    return user
# ⚠️ GOTCHA: this limiter lives in one process's memory. With 2+ server processes or containers, each
# has its own counts. Production uses a shared store (Redis) or the API gateway's rate limiting.


def thread_config(user_id: str, thread_id: str) -> dict:
    # The checkpointer key includes the user id, so one user can never load another user's thread
    # by guessing its id. (Isolation by construction, not by checking.)
    return {"configurable": {"thread_id": f"{user_id}:{thread_id}"}}


# ---------------------------------------------------------------------------
# Streaming: LangGraph stream → Server-Sent Events
# ---------------------------------------------------------------------------
class CostMeter(BaseCallbackHandler):
    def __init__(self):
        self.cost, self.calls, self.tokens_in, self.tokens_out, self.cache_read = 0.0, 0, 0, 0, 0

    def on_llm_end(self, response, **kwargs):
        msg = getattr(response.generations[0][0], "message", None)
        if msg is None:
            return
        usage = msg.usage_metadata or {}
        self.calls += 1
        self.cost += cost_of(msg)
        self.tokens_in += usage.get("input_tokens", 0)
        self.tokens_out += usage.get("output_tokens", 0)
        self.cache_read += (usage.get("input_token_details") or {}).get("cache_read", 0)


async def stream_run(agent, inputs, config: dict, user: User, owner_id: str, thread_id: str, kind: str):
    """Run the agent and translate what happens into SSE events for the browser.
    owner_id = the customer whose conversation this is (for a staff approval, not the staff member)."""
    meter, start, paused = CostMeter(), time.perf_counter(), None
    config = {**config, "callbacks": [meter]}
    try:
        async for chunk in agent.astream(inputs, config, context=UserContext(user_id=owner_id),
                                         stream_mode=["messages", "updates"], version="v2"):
            if chunk["type"] == "messages":
                token, meta = chunk["data"]
                if meta.get("langgraph_node") == "model" and token.text:
                    yield ServerSentEvent(event="token", data={"text": token.text})
            elif chunk["type"] == "updates":
                for node, update in chunk["data"].items():
                    if node == "__interrupt__":
                        paused = update[0].value
                        yield ServerSentEvent(event="interrupt", data=paused)
                    elif isinstance(update, dict):
                        for m in update.get("messages", []):
                            for call in getattr(m, "tool_calls", None) or []:
                                yield ServerSentEvent(event="tool", data={"name": call["name"], "status": "started"})
                            if m.type == "tool":
                                yield ServerSentEvent(event="tool", data={"name": m.name, "status": m.status})
    except Exception as e:
        # Log the details for us; show the user something friendly (never a stack trace or API key).
        log.exception(json.dumps({"event": "error", "user": user.user_id, "thread": thread_id, "error": repr(e)}))
        yield ServerSentEvent(event="error", data={"message": "Sorry, something went wrong. Please try again."})
        return
    latency = time.perf_counter() - start
    summary = {"thread_id": thread_id, "paused_for_approval": paused is not None, "latency_s": round(latency, 2),
               "model_calls": meter.calls, "cost_usd": round(meter.cost, 6)}
    yield ServerSentEvent(event="done", data=summary)
    # ONE structured log line per request: this is what your dashboards and alerts read (Phase 5 lesson 06).
    log.info(json.dumps({"event": kind, "user": user.user_id, **summary, "tokens_in": meter.tokens_in,
                         "tokens_out": meter.tokens_out, "cache_read_tokens": meter.cache_read}))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    # Validated BEFORE the endpoint runs: a too-long message gets a 422 and costs nothing.
    message: str = Field(min_length=1, max_length=get_settings().max_message_chars)
    thread_id: str | None = Field(default=None, max_length=64)    # omit to start a new conversation


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


# ⚠️ GOTCHA (found while building this): a streaming endpoint's body runs AFTER the response has
# started (status 200 already sent). Raising HTTPException in there crashes the stream instead of
# returning a 4xx. So every check (auth, validation, permissions, "is there anything to resume?") lives
# in DEPENDENCIES or the request model, which FastAPI runs before the response starts.
@app.post("/chat", response_class=EventSourceResponse)
async def chat(body: ChatRequest, request: Request, user: User = Depends(rate_limited_user)):
    thread_id = body.thread_id or uuid.uuid4().hex[:12]
    inputs = {"messages": [{"role": "user", "content": body.message}]}
    async for event in stream_run(request.app.state.agent, inputs, thread_config(user.user_id, thread_id),
                                  user, user.user_id, thread_id, "chat"):
        yield event
# 🐍 PYTHON NOTE: an endpoint that uses `yield` + response_class=EventSourceResponse streams: each
# yielded ServerSentEvent is sent to the client immediately as "event: token\ndata: {...}\n\n".


@app.get("/threads/{thread_id}")
async def get_thread(thread_id: str, request: Request, user: User = Depends(current_user)):
    state = await request.app.state.agent.aget_state(thread_config(user.user_id, thread_id))
    messages = [{"role": m.type, "text": m.text, "tool_calls": [c["name"] for c in getattr(m, "tool_calls", None) or []]}
                for m in state.values.get("messages", [])]
    return {"thread_id": thread_id, "messages": messages, "pending_approval": [i.value for i in state.interrupts]}


class Decision(BaseModel):
    approved: bool
    note: str = ""


def staff_user(user: User = Depends(current_user)) -> User:
    if user.role != "staff":   # authorisation in code (Phase 6 lesson 02): customers can't approve refunds
        raise HTTPException(status_code=403, detail="Staff only")
    return user


async def paused_thread(customer_id: str, thread_id: str, request: Request,
                        user: User = Depends(staff_user)) -> dict:
    """Checks there's an approval waiting, BEFORE the streaming response starts (see the GOTCHA above)."""
    config = thread_config(customer_id, thread_id)
    state = await request.app.state.agent.aget_state(config)
    if not state.interrupts:
        raise HTTPException(status_code=409, detail="Nothing is waiting for approval in this thread")
    return config


@app.post("/staff/threads/{customer_id}/{thread_id}/resume", response_class=EventSourceResponse)
async def resume(customer_id: str, thread_id: str, decision: Decision, request: Request,
                 user: User = Depends(staff_user), config: dict = Depends(paused_thread)):
    command = Command(resume={"approved": decision.approved, "note": decision.note, "staff": user.user_id})
    async for event in stream_run(request.app.state.agent, command, config, user, customer_id, thread_id, "resume"):
        yield event
