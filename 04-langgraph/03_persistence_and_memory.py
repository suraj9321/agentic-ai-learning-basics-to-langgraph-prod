"""
Lesson 03: Persistence and memory: checkpointers, threads, short-term and long-term memory.

What you'll learn:
  - A CHECKPOINTER saves the state after every step, per thread_id → conversations that persist
  - get_state / get_state_history: look inside a saved conversation
  - Short-term memory: keep the context small (trim what the model sees)
  - Long-term memory: a STORE shared across threads (facts about the user), with semantic search
  - Runtime context: per-run data like user_id that isn't part of the state

Run:  uv run python 04-langgraph/03_persistence_and_memory.py
"""

import uuid
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, trim_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

from course_utils import trace
from course_utils.lc_trace import Tracer
from course_utils.rag import langchain_embeddings

load_dotenv(override=True)
# ⚠️ GOTCHA (from Phase 3 lesson 06): newer Claude models sign each thinking block for the exact
# conversation before it. Section 2 sends the model a TRIMMED history (older messages cut), and a
# kept message with a thinking block would then fail with a 400 ("Invalid signature in thinking
# block"). Short chat replies don't need thinking, so this lesson turns it off. Haiku 5.5 allows
# that at its default effort. Rule of thumb: if you edit history, use a model without thinking,
# or only ever APPEND to the history.
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=2000, thinking={"type": "disabled"})


# ---------------------------------------------------------------------------
# 1. A checkpointer: the state is saved after every step, per thread
# ---------------------------------------------------------------------------
trace.step("1. Checkpointer + thread_id")


def chat(state: MessagesState) -> dict:
    system = SystemMessage("You are a friendly assistant. One sentence per answer.")
    return {"messages": [cheap.invoke([system] + state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("chat", chat)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)
graph = builder.compile(checkpointer=InMemorySaver())   # ← the only change from lesson 01

# The thread_id goes in config["configurable"]. Same thread_id = same conversation.
# (callbacks: our trace panels; they reach every model call inside the graph's nodes)
suraj = {"configurable": {"thread_id": "suraj-1"}, "callbacks": [Tracer()]}
graph.invoke({"messages": [{"role": "user", "content": "Hi! I'm Suraj and I'm learning LangGraph."}]}, suraj)
r = graph.invoke({"messages": [{"role": "user", "content": "What am I learning?"}]}, suraj)
print("🤖 same thread:", r["messages"][-1].text)

other = {"configurable": {"thread_id": "someone-else"}, "callbacks": [Tracer()]}
r = graph.invoke({"messages": [{"role": "user", "content": "What am I learning?"}]}, other)
print("🤖 new thread: ", r["messages"][-1].text)

# Look inside a saved thread. A StateSnapshot has: values (the state), next (nodes still to run),
# config (incl. the checkpoint_id), metadata (which step, which node wrote it), created_at.
snap = graph.get_state(suraj)
print(f"\nthread suraj-1: {len(snap.values['messages'])} messages, next={snap.next}, "
      f"checkpoint_id={snap.config['configurable']['checkpoint_id'][:13]}...")
history = list(graph.get_state_history(suraj))   # newest first
print(f"{len(history)} checkpoints saved:")
for s in reversed(history):
    print(f"  step {s.metadata['step']:>2}  source={s.metadata['source']:<6} "
          f"messages={len(s.values.get('messages', []))}  next={s.next}")
# 💡 WHY one checkpoint per step (not per invoke): that's what lets lesson 04 pause BETWEEN nodes,
# resume after a crash, and "time travel" back to any earlier step.
# ⚠️ GOTCHA: InMemorySaver forgets everything when the program exits. In production use
# SqliteSaver (one machine) or PostgresSaver (a real app): same API, different storage (Phase 7).


# ---------------------------------------------------------------------------
# 2. Short-term memory: keep the context window small
# ---------------------------------------------------------------------------
trace.step("2. Trimming: the model sees only the recent messages")

# The checkpointer keeps EVERY message forever. Sending them all costs more on every turn
# (Phase 1 lesson 02). Option A: trim what the model SEES, but keep the full history in the state.


def chat_trimmed(state: MessagesState) -> dict:
    recent = trim_messages(
        state["messages"],
        strategy="last",          # keep the most recent messages...
        max_tokens=4,             # ...up to this budget...
        token_counter=len,        # ...where "tokens" = number of messages (simple for a demo)
        start_on="human",         # the kept window must start with a user message
    )
    print(f"   ✂️  state has {len(state['messages'])} messages, the model sees {len(recent)}")
    system = SystemMessage("You are a friendly assistant. One sentence per answer.")
    return {"messages": [cheap.invoke([system] + recent)]}


b2 = StateGraph(MessagesState)
b2.add_node("chat", chat_trimmed)
b2.add_edge(START, "chat")
b2.add_edge("chat", END)
trimmed = b2.compile(checkpointer=InMemorySaver())
t = {"configurable": {"thread_id": "trim-demo"}, "callbacks": [Tracer()]}
for msg in ["My name is Suraj.", "I'm building an AI meeting-notes startup.", "Our first customer is a law firm.",
            "What's my name?"]:
    r = trimmed.invoke({"messages": [{"role": "user", "content": msg}]}, t)
    print(f"🧑 {msg}\n🤖 {r['messages'][-1].text}")
# The last answer probably doesn't know your name: it was trimmed away. That's the trade-off.
# For real apps use token_counter=model (counts real tokens) and max_tokens in the thousands.
# Option B is summarisation (Phase 3 lesson 06's SummarizationMiddleware). Option C is to move
# important facts out of the conversation into LONG-TERM memory (section 3).


# ---------------------------------------------------------------------------
# 3. Long-term memory: a store shared across threads
# ---------------------------------------------------------------------------
trace.step("3. Long-term memory with a store")

# A checkpointer remembers ONE conversation. A STORE remembers things across ALL of them: a
# key-value database organised by namespace, like folders: ("memories", "suraj") → {key: value}.
# With an `index`, it also embeds the values so you can search by meaning (Phase 2!).
store = InMemoryStore(index={"embed": langchain_embeddings(), "dims": 384})


# Runtime context: data that's fixed for one run but isn't conversation state, like the user's id.
# Pass it with invoke(..., context={...}); nodes read it from `runtime.context`.
@dataclass
class UserContext:
    user_id: str


class Memories(BaseModel):
    facts: list[str] = Field(description="Durable facts about the user worth remembering in future "
                                         "conversations (name, job, projects, preferences). Empty if none.")


extractor = cheap.with_structured_output(Memories, method="json_schema")


def recall_and_reply(state: MessagesState, runtime: Runtime[UserContext]) -> dict:
    # A node can ask for `runtime`, and LangGraph passes it in: runtime.store, runtime.context...
    namespace = ("memories", runtime.context.user_id)
    question = state["messages"][-1].text
    found = runtime.store.search(namespace, query=question, limit=3)   # semantic search
    known = "\n".join(f"- {item.value['fact']}" for item in found) or "(nothing yet)"
    print(f"   🧠 recalled for {runtime.context.user_id}: {[i.value['fact'] for i in found]}")
    system = SystemMessage(f"You are a helpful assistant. One or two sentences.\n"
                           f"What you remember about this user:\n{known}")
    return {"messages": [cheap.invoke([system] + state["messages"])]}


def remember(state: MessagesState, runtime: Runtime[UserContext]) -> dict:
    last_user = next(m for m in reversed(state["messages"]) if m.type == "human")
    facts = extractor.invoke(f"Extract durable facts from this user message:\n{last_user.text}").facts
    for fact in facts:
        runtime.store.put(("memories", runtime.context.user_id), str(uuid.uuid4()), {"fact": fact})
    print(f"   💾 saved: {facts}")
    return {}   # returning nothing = no state change


b3 = StateGraph(MessagesState, context_schema=UserContext)
b3.add_node("reply", recall_and_reply)
b3.add_node("remember", remember)
b3.add_edge(START, "reply")
b3.add_edge("reply", "remember")
b3.add_edge("remember", END)
assistant = b3.compile(checkpointer=InMemorySaver(), store=store)   # the store is shared by every thread

me = UserContext(user_id="suraj")
assistant.invoke({"messages": [{"role": "user", "content":
                  "I'm Suraj. I'm building a startup for AI meeting notes, and I prefer short answers."}]},
                 {"configurable": {"thread_id": "monday"}, "callbacks": [Tracer()]}, context=me)

# A NEW thread (a new conversation on another day): the checkpointer has nothing, the store does.
r = assistant.invoke({"messages": [{"role": "user", "content": "Suggest a name for my startup."}]},
                     {"configurable": {"thread_id": "tuesday"}, "callbacks": [Tracer()]}, context=me)
print("🤖 (new thread, same user):", r["messages"][-1].text)

r = assistant.invoke({"messages": [{"role": "user", "content": "Suggest a name for my startup."}]},
                     {"configurable": {"thread_id": "someone"}, "callbacks": [Tracer()]}, context=UserContext(user_id="priya"))
print("🤖 (different user):       ", r["messages"][-1].text)
# 💡 WHY the user_id is in the namespace: it's what keeps one user's memories away from another's.
# ⚠️ GOTCHA: a memory store is a prompt-injection target. Anything saved today is pasted into
# tomorrow's system prompt. Decide what may be saved, and let users see and delete their memories.
# Short-term memory = the checkpointer (one thread). Long-term memory = the store (all threads).

trace.show_totals("Lesson 03 totals")

# 🧪 TRY:
#   1. Change max_tokens in section 2 to 6. Does the model remember your name now?
#   2. Replace token_counter=len with token_counter=cheap and max_tokens=200. How many messages fit?
#   3. Say "Actually, I prefer long answers" in a third thread. Now the store has two conflicting
#      facts. How would you UPDATE a memory instead of adding one? (Hint: search first, then put
#      with the same key.)
#   4. Print store.search(("memories", "suraj"), query="food") with no matching facts. What scores
#      do you get? Should recall use a minimum score?
