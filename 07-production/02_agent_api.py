"""
Lesson 02: The agent as a service: a guided tour of app/, the Nimbus support API.

Read the three files first, in this order (each is short and heavily commented):
  app/config.py   settings from the environment
  app/agent.py    the agent: tools, a refund that waits for staff approval (interrupt), middleware
  app/main.py     HTTP: auth, rate limits, streaming, persistence, logs
  app/static/index.html   a small chat UI that reads the stream

This lesson drives the real app through TestClient (in-process, nothing to start) and shows each
production behaviour. Then run it for real (section 5) and use it in your browser.

Run:  uv run python 07-production/02_agent_api.py
"""

import json
import time

from fastapi.testclient import TestClient

from app.main import _recent_requests, app   # this file's folder (07-production) is on the import path
from course_utils import trace

CUSTOMER = {"X-API-Key": "demo-key"}
STAFF = {"X-API-Key": "staff-key"}


def sse_events(response) -> list[tuple[str, dict]]:
    """Parse an SSE stream into (event, data) pairs: the browser does the same in index.html."""
    events, name = [], None
    for line in response.iter_lines():
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            events.append((name, json.loads(line[5:].strip())))
    return events


def show(events: list[tuple[str, dict]]) -> dict:
    text = "".join(d["text"] for e, d in events if e == "token")
    for e, d in events:
        if e == "tool":
            print(f"   ⚙️  tool {d['name']}: {d['status']}")
        elif e == "interrupt":
            print(f"   ⏸  interrupt: {d}")
        elif e == "error":
            print(f"   ❌ {d}")
    if text:
        print(f"   🤖 {text}")
    done = next((d for e, d in events if e == "done"), {})
    print(f"   ✔ done: {done}")
    return done


with TestClient(app) as client:   # `with` runs the app's lifespan: startup builds the agent once
    # -----------------------------------------------------------------------
    trace.step("1. A normal question: tokens + tool progress over SSE")
    with client.stream("POST", "/chat", json={"message": "Does Nimbus work with Microsoft Teams?"},
                       headers=CUSTOMER) as r:
        done = show(sse_events(r))
    # Each run logs ONE JSON line (look above the output: {"event": "chat", ...}) with user, latency,
    # tokens, cost and cache hits. That's the raw data for Phase 5's dashboard and alerts.

    # -----------------------------------------------------------------------
    trace.step("2. A refund: the run pauses for a human, over HTTP")
    with client.stream("POST", "/chat", json={"message": "I bought Pro annual 3 days ago, order A-1001. "
                                                         "I'd like a full refund."}, headers=CUSTOMER) as r:
        done = show(sse_events(r))
    thread_id = done["thread_id"]
    pending = client.get(f"/threads/{thread_id}", headers=CUSTOMER).json()["pending_approval"]
    print(f"   GET /threads/{thread_id} → pending_approval: {pending}")
    # The HTTP request has ENDED. The paused run lives in the checkpointer (memory here, Postgres in
    # lesson 03). A staff member could approve it in an hour, from another server, after a deploy...

    r = client.post(f"/staff/threads/demo-user/{thread_id}/resume", json={"approved": True}, headers=CUSTOMER)
    print(f"   customer tries to approve their own refund → {r.status_code} {r.json()}")
    with client.stream("POST", f"/staff/threads/demo-user/{thread_id}/resume", json={"approved": True},
                       headers=STAFF) as r:
        print("   staff approves:")
        show(sse_events(r))
    r = client.post(f"/staff/threads/demo-user/{thread_id}/resume", json={"approved": True}, headers=STAFF)
    print(f"   approving again → {r.status_code} {r.json()}  (nothing is waiting any more)")

    # -----------------------------------------------------------------------
    trace.step("3. The guards (all free: no model is called)")
    print(f"   no API key           → {client.post('/chat', json={'message': 'hi'}).status_code}")
    print(f"   5,000-char message   → {client.post('/chat', json={'message': 'x' * 5000}, headers=CUSTOMER).status_code}")
    print(f"   staff reads the customer's thread → {client.get(f'/threads/{thread_id}', headers=STAFF).json()['messages']}"
          f"  (thread ids are scoped per user)")
    _recent_requests["demo-user"].extend([time.time()] * 10)      # pretend 10 requests just happened
    print(f"   11th request in a minute → {client.post('/chat', json={'message': 'hi'}, headers=CUSTOMER).status_code}")
    _recent_requests["demo-user"].clear()
    # 401 unauthenticated · 422 invalid input · 429 rate limited. Each one is checked BEFORE the stream
    # starts (see the GOTCHA in main.py: a streaming endpoint can't change its status code once it has started).


# -----------------------------------------------------------------------
trace.step("4. What a production request costs")
print("""   Look at the JSON log lines above: model_calls, tokens_in/out, cache_read_tokens, cost_usd.
   The refund flow took 2 model calls to pause and 1 more to finish after approval. Multiply by your
   traffic: lesson 04 turns this into a monthly cost estimate, then cuts it.""")

# -----------------------------------------------------------------------
trace.step("5. Run it for real")
print("""   cd 07-production && uv run uvicorn app.main:app --reload --port 8000
   → open http://localhost:8000          the chat UI (try the refund question, then Approve)
   → open http://localhost:8000/docs     interactive API docs, generated from the Pydantic models
   → curl -N -X POST localhost:8000/chat -H 'X-API-Key: demo-key' -H 'Content-Type: application/json' \\
          -d '{"message": "How do I fix ERR-4012?"}'
   (Port 8000 busy? Use --port 8010 and change the URLs.)""")

# 🧪 TRY:
#   1. In the UI, ask a follow-up in the same chat ("And for order A-2002?"). The thread_id keeps the
#      conversation. Then click "New chat" and ask again: what does the agent remember now?
#   2. Add a GET /threads endpoint that lists the user's own threads. (Hint: you need to store thread ids
#      per user somewhere: that's why real apps have a "conversations" table next to the checkpointer.)
#   3. Make the "tool" events friendlier: map tool names to messages like "Searching the help centre…".
#   4. Kill the server while a refund is pending, restart it, and approve. Works? Not with the in-memory
#      checkpointer. Lesson 03 fixes that.
