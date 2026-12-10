"""
Lesson 03: Persistence in production: the Postgres checkpointer.

InMemorySaver (Phase 4) forgets everything when the process stops: every deploy, crash or restart
wipes all conversations and every paused approval. With 2+ server processes, each one has a different
memory, so a user's next request (on another process) finds nothing. Production needs a SHARED,
DURABLE store: Postgres is the standard choice.

What you'll learn:
  - PostgresSaver: same API as InMemorySaver, different storage
  - Conversations that survive a restart (run this file twice and watch the count grow)
  - What's actually stored, and how big it gets
  - Housekeeping: deleting a user's data (privacy law), pruning old checkpoints
  - PostgresStore for long-term memory, and production settings (pools, managed Postgres)

Needs Postgres. Start the course's database (from the repo root):
    cd 07-production && docker compose up -d db          (listens on localhost:5433)

Run:  uv run python 07-production/03_postgres_persistence.py      (no LLM calls: free)
"""

import operator
import os
import sys
from typing import Annotated, TypedDict

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.postgres import PostgresStore

from course_utils import trace

DB_URL = os.getenv("DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5433/nimbus")

try:
    psycopg.connect(DB_URL, connect_timeout=3).close()
except psycopg.OperationalError as e:
    print(f"❌ Can't reach Postgres at {DB_URL}\n   {str(e).strip().splitlines()[0]}\n"
          "   Start it with:  cd 07-production && docker compose up -d db")
    sys.exit(1)


class Visits(TypedDict):
    visits: Annotated[list[str], operator.add]


def visit(state: Visits) -> dict:
    return {"visits": [f"visit {len(state.get('visits', [])) + 1}"]}


def build(checkpointer):
    g = StateGraph(Visits)
    g.add_node("visit", visit)
    g.add_edge(START, "visit")
    g.add_edge("visit", END)
    return g.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# 1. Same code as Phase 4, durable storage
# ---------------------------------------------------------------------------
trace.step("1. PostgresSaver: state that survives restarts")

THREAD = {"configurable": {"thread_id": "lesson03-demo"}}
with PostgresSaver.from_conn_string(DB_URL) as saver:   # one connection; fine for scripts
    saver.setup()                  # creates/migrates the tables. Safe to call every time
    graph = build(saver)
    graph.invoke({"visits": []}, THREAD)
    print(f"  this run added a visit. Saved visits so far: {graph.get_state(THREAD).values['visits']}")

# A completely new connection and graph object: like a server restart, or a different server.
with PostgresSaver.from_conn_string(DB_URL) as fresh_saver:
    print(f"  a fresh process reads: {build(fresh_saver).get_state(THREAD).values['visits']}")
# 🧪 Run this file again: the list keeps growing across runs. That's what the API's paused refunds
# rely on (lesson 02's TRY 4).


# ---------------------------------------------------------------------------
# 2. What's in the database?
# ---------------------------------------------------------------------------
trace.step("2. Look inside the tables")

with psycopg.connect(DB_URL) as conn:
    for table in ["checkpoints", "checkpoint_blobs", "checkpoint_writes"]:
        n = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"  {table:<20} {n:>6} rows")
    rows = conn.execute("SELECT count(*), pg_size_pretty(sum(pg_column_size(checkpoint))) FROM checkpoints "
                        "WHERE thread_id = %s", ("lesson03-demo",)).fetchone()
    print(f"  thread lesson03-demo: {rows[0]} checkpoints, {rows[1]}")
    biggest = conn.execute("SELECT thread_id, count(*) AS n FROM checkpoints GROUP BY thread_id "
                           "ORDER BY n DESC LIMIT 3").fetchall()
    print(f"  threads with the most checkpoints: {biggest}")
# A checkpoint is saved after EVERY step (Phase 4 lesson 03), not every conversation turn. An agent
# turn with 3 tool calls writes ~8 checkpoints. If you ran lesson 02 against Postgres, its threads
# (named "<user>:<thread>") are here too. Storage grows with traffic, so plan for cleanup (section 3).


# ---------------------------------------------------------------------------
# 3. Housekeeping: delete a user's data, prune old checkpoints
# ---------------------------------------------------------------------------
trace.step("3. Deleting and pruning")

with PostgresSaver.from_conn_string(DB_URL) as saver:
    graph = build(saver)
    temp = {"configurable": {"thread_id": "user-asked-to-be-forgotten"}}
    for _ in range(3):
        graph.invoke({"visits": []}, temp)
    print(f"  before: {len(list(saver.list(temp)))} checkpoints")
    saver.delete_thread("user-asked-to-be-forgotten")
    print(f"  after delete_thread: {len(list(saver.list(temp)))} checkpoints")
    # 💡 WHY: privacy laws (GDPR "right to erasure") and your own privacy policy. Conversations contain
    # personal data. Know where every copy lives: checkpointer, store, logs, traces (Phase 5), backups.

    before = len(list(saver.list(THREAD)))
    saver.prune(["lesson03-demo"], strategy="keep_latest")   # keep only the newest checkpoint
    print(f"  prune keep_latest on lesson03-demo: {before} → {len(list(saver.list(THREAD)))} checkpoints, "
          f"state kept: {build(saver).get_state(THREAD).values['visits'][-1]}")
# Pruning keeps the conversation (the latest state) but drops the history you'd need for time travel
# (Phase 4 lesson 04). A common policy: prune threads idle for 7 days, delete threads idle for 1 year.


# ---------------------------------------------------------------------------
# 4. Long-term memory in Postgres too
# ---------------------------------------------------------------------------
trace.step("4. PostgresStore: Phase 4's long-term memory, durable")

with PostgresStore.from_conn_string(DB_URL) as store:
    store.setup()
    store.put(("memories", "demo-user"), "plan", {"fact": "Is on the Pro annual plan"})
    found = store.search(("memories", "demo-user"))
    print(f"  memories for demo-user: {[i.value['fact'] for i in found]}")
# Same API as InMemoryStore (Phase 4 lesson 03). For semantic search, pass index={"embed": ..., "dims": ...}
# and it uses the pgvector extension (the course's postgres:17 image doesn't include it: use the
# pgvector/pgvector image if you need it).


# ---------------------------------------------------------------------------
# 5. Production settings
# ---------------------------------------------------------------------------
trace.step("5. In the API: async, pooled connections")
print("""  app/main.py uses AsyncPostgresSaver with an AsyncConnectionPool, created ONCE at startup:
      kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
  - autocommit + dict_row: required by the saver (the LangGraph docs list these)
  - prepare_threshold=0: needed behind connection poolers like PgBouncer (common on managed Postgres)
  - a pool (max_size=10): opening a Postgres connection takes milliseconds per request; reuse them
  Managed Postgres: Neon, Supabase, AWS RDS, Google Cloud SQL... give you backups, failover and
  upgrades, so you don't run a database yourself. Point DATABASE_URL at it; nothing else changes.""")
# ⚠️ GOTCHA: the checkpointer stores state with the serializer from Phase 4 lesson 04. Keep state
# JSON-like: if you change a Pydantic class stored in old checkpoints, old threads may fail to load
# after a deploy. Treat state shapes like a database schema: migrate them deliberately.

# 🧪 TRY:
#   1. Run lesson 02 with DATABASE_URL=postgresql://nimbus:nimbus@localhost:5433/nimbus set, then run this
#      file. Find the API's threads in section 2's output.
#   2. Write a cleanup script: delete_thread for every thread whose latest checkpoint is older than N days.
#      (Hint: the checkpoint JSON has a "ts" field; or keep your own threads table with last_active.)
#   3. Stop the db container mid-request in the API (docker compose stop db). What does the user see?
#      What should they see?
