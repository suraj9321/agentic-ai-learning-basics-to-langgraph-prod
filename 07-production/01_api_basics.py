"""
Lesson 01: Serving an LLM over HTTP with FastAPI: endpoints, validation, auth, errors, streaming.

Until now every lesson was a script you ran in a terminal. A product is a SERVICE: a browser or another
program sends HTTP requests, and your code answers. FastAPI is the standard Python choice: you write
normal (async) functions with type hints, and it handles parsing, validation, docs and streaming.

This lesson builds a tiny API step by step and TESTS it with FastAPI's TestClient, which calls the app
directly, with no server and no network. Lesson 02 then walks through the real app in app/.

Run:  uv run python 07-production/01_api_basics.py
"""

import json
import time

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from fastapi.testclient import TestClient
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

from course_utils import trace

load_dotenv(override=True)
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=300)
app = FastAPI(title="Lesson 01 API")


# ---------------------------------------------------------------------------
# 1. An endpoint: a function + a decorator
# ---------------------------------------------------------------------------
trace.step("1. Endpoints and the TestClient")


@app.get("/health")                  # GET /health calls this function; the dict becomes JSON
async def health():
    return {"status": "ok"}


client = TestClient(app)
r = client.get("/health")
print(f"  GET /health → {r.status_code} {r.json()}")
# 🐍 PYTHON NOTE: `async def` lets the server handle other requests while this one waits for I/O (a model
# call, a database). For LLM apps, where each request waits seconds for the model, async is what lets one
# server process handle many users at once. (Phase 1 lesson 07 covered async and await.)


# ---------------------------------------------------------------------------
# 2. Request and response models: validation for free
# ---------------------------------------------------------------------------
trace.step("2. Pydantic models validate requests (and document them)")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)   # reject empty and huge inputs BEFORE paying for them


class AskResponse(BaseModel):
    answer: str
    tokens: int


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest):
    ai = await cheap.ainvoke(f"Answer in one sentence: {body.question}")   # ainvoke = the async version
    return AskResponse(answer=ai.text, tokens=ai.usage_metadata["total_tokens"])


print(f"  POST /ask        → {client.post('/ask', json={'question': 'What is an API?'}).json()}")
bad = client.post("/ask", json={"question": "x" * 600})
print(f"  POST /ask (600 chars) → {bad.status_code}: {bad.json()['detail'][0]['msg']}")
# The 422 came from Pydantic, before our function ran: no model call, no cost. FastAPI also generates
# interactive docs from these models at /docs when the server runs (try it in lesson 02).


# ---------------------------------------------------------------------------
# 3. Dependencies: auth that runs before the endpoint
# ---------------------------------------------------------------------------
trace.step("3. Dependencies: an API key check")

KEYS = {"key-123": "priya"}


def current_user(x_api_key: str | None = Header(default=None)) -> str:
    # Header(...) reads the X-API-Key header (FastAPI converts x_api_key ↔ X-Api-Key).
    if x_api_key not in KEYS:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return KEYS[x_api_key]


@app.get("/me")
async def me(user: str = Depends(current_user)):   # FastAPI runs current_user first and passes its result in
    return {"user": user}


print(f"  GET /me (no key)   → {client.get('/me').status_code}")
print(f"  GET /me (good key) → {client.get('/me', headers={'X-API-Key': 'key-123'}).json()}")
# 💡 WHY dependencies: the endpoint never runs for unauthenticated requests, and every endpoint that
# needs a user just declares `user = Depends(current_user)`. The real app chains a rate limiter onto it.


# ---------------------------------------------------------------------------
# 4. Streaming with Server-Sent Events (SSE)
# ---------------------------------------------------------------------------
trace.step("4. Streaming tokens with Server-Sent Events")


@app.post("/ask/stream", response_class=EventSourceResponse)
async def ask_stream(body: AskRequest):
    # An endpoint that YIELDS streams: each ServerSentEvent goes to the client immediately.
    async for chunk in cheap.astream(f"Answer in two sentences: {body.question}"):
        if chunk.text:
            yield ServerSentEvent(event="token", data={"text": chunk.text})
    yield ServerSentEvent(event="done", data={"ok": True})


start, first = time.perf_counter(), None
with client.stream("POST", "/ask/stream", json={"question": "Why do chat apps stream their answers?"}) as resp:
    print(f"  content-type: {resp.headers['content-type']}")
    for i, line in enumerate(resp.iter_lines()):
        if i < 6:
            print(f"  wire: {line!r}")           # what actually travels over HTTP
        if line.startswith("data:") and first is None:
            first = time.perf_counter() - start
print(f"  first token after {first:.2f}s; the full answer took {time.perf_counter() - start:.2f}s")
# The SSE format is plain text: "event: <name>\ndata: <json>\n\n" per event. Browsers, curl, and any
# HTTP client can read it. 💡 WHY stream: the user sees the first words in ~1 second instead of staring
# at a spinner for the whole answer. For agents, it also shows progress ("searching...") between tools.
# SSE vs WebSockets: SSE is one-way (server → client) over normal HTTP, which is all a chat answer needs,
# and it works through proxies and load balancers. WebSockets are two-way, for things like live voice.


# ---------------------------------------------------------------------------
# 5. Errors: friendly for users, detailed in your logs
# ---------------------------------------------------------------------------
trace.step("5. Errors")


@app.get("/boom")
async def boom():
    try:
        raise RuntimeError("database password incorrect for user admin@10.0.0.5")   # an internal detail
    except RuntimeError as e:
        print(f"  (server log) {e!r}")                     # log everything for yourself...
        raise HTTPException(status_code=503, detail="Service temporarily unavailable. Please retry.")  # ...not for users


r = client.get("/boom")
print(f"  GET /boom → {r.status_code} {r.json()}")
# ⚠️ GOTCHA: never send exception messages or stack traces to clients: they leak internals (and, with LLM
# apps, sometimes prompts or keys). The real app logs a JSON line and sends a generic SSE "error" event.

# 🧪 TRY:
#   1. Add a GET /ask?question=... endpoint with a query parameter. What happens if you omit it?
#   2. Make /ask/stream also yield an event with the token count at the end (chunk.usage_metadata).
#   3. Run this app for real: save it as a module and start `uv run uvicorn module:app --port 8010`, then
#      `curl -N -X POST localhost:8010/ask/stream -H 'Content-Type: application/json' -d '{"question":"hi"}'`.
#      (-N tells curl not to buffer, so you see the stream.)
