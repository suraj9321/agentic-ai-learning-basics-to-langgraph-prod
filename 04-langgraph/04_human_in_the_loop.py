"""
Lesson 04: Human-in-the-loop, streaming, and time travel.

What you'll learn:
  - interrupt(): pause a graph mid-run, wait for a human, resume with Command(resume=...)
  - Approve / edit / reject patterns, and the rule "code before interrupt() runs twice"
  - Streaming several modes at once: node updates, your own progress events, LLM tokens
  - Time travel: list a thread's checkpoints, go back, change the state, and run a different future

The example: a refund workflow. Small refunds are automatic; big ones wait for a manager.
Phase 3 lesson 06 blocked big refunds with middleware. This time a human gets to decide.

Run:  uv run python 04-langgraph/04_human_in_the_loop.py
"""

from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from course_utils import trace
from course_utils.lc_trace import Tracer

load_dotenv(override=True)
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=2000)
AUTO_APPROVE_LIMIT = 50   # dollars

ORDERS = {"A-1001": {"plan": "Pro annual", "paid": 1009.80, "days_ago": 3},
          "A-1002": {"plan": "Starter monthly", "paid": 19.00, "days_ago": 2}}
POLICY = "Full refund within 14 days of purchase. After 14 days, no refund on monthly plans; " \
         "annual plans get a pro-rata refund for unused months."


class RefundProposal(BaseModel):
    amount: float = Field(description="Refund amount in USD, following the policy")
    reason: str = Field(description="One sentence, citing the policy")


# ⚠️ GOTCHA: the checkpointer serialises the state at every step. Keep it to JSON-like values
# (str, numbers, lists, dicts, LangChain messages). A Pydantic object in the state works today but
# logs "Deserializing unregistered type ... This will be blocked in a future version", so we
# store proposal.model_dump() (a dict) instead.
class RefundState(TypedDict, total=False):   # total=False: keys may be missing until a node sets them
    order_id: str
    request: str
    order: dict
    proposal: dict      # {"amount": ..., "reason": ...}
    approved: bool
    refunded: float
    reply: str


def lookup(state: RefundState) -> dict:
    get_stream_writer()({"progress": f"🔎 looking up {state['order_id']}"})   # custom event (section 3)
    return {"order": ORDERS[state["order_id"]]}


def propose(state: RefundState) -> dict:
    get_stream_writer()({"progress": "🧮 applying the refund policy"})
    proposer = cheap.with_structured_output(RefundProposal, method="json_schema")
    p = proposer.invoke(f"Policy: {POLICY}\nOrder: {state['order']}\nCustomer: {state['request']}\n"
                        "Propose the refund.")
    return {"proposal": p.model_dump()}


calls_to_review = {"n": 0}


def human_review(state: RefundState) -> dict:
    calls_to_review["n"] += 1
    print(f"   👀 human_review node started (time #{calls_to_review['n']})")
    p = state["proposal"]
    if p["amount"] <= AUTO_APPROVE_LIMIT:
        return {"approved": True}
    # interrupt() SAVES the state (thanks to the checkpointer) and STOPS the run here. The value you
    # pass is shown to the human. When you resume with Command(resume=X), the node runs AGAIN from
    # the top, and this time interrupt() returns X instead of stopping.
    decision = interrupt({"question": f"Approve a ${p['amount']:.2f} refund for {state['order_id']}?",
                          "reason": p["reason"]})
    # decision is whatever the human sent: here {"approved": bool, "amount": optional new amount}
    if decision.get("amount") is not None:
        p = {"amount": decision["amount"], "reason": p["reason"] + " (amount edited by a manager)"}
    return {"approved": decision["approved"], "proposal": p}


def route_after_review(state: RefundState) -> Literal["issue_refund", "reply"]:
    return "issue_refund" if state["approved"] else "reply"


def issue_refund(state: RefundState) -> dict:
    amount = state["proposal"]["amount"]
    get_stream_writer()({"progress": f"💸 refunding ${amount:.2f}"})
    return {"refunded": amount}   # a real app would call the payment API here (AFTER the interrupt)


def reply(state: RefundState) -> dict:
    if state.get("refunded"):
        outcome = f"We refunded ${state['refunded']:.2f}. Reason: {state['proposal']['reason']}"
    else:   # don't pass the proposal's reason here: it argued FOR a refund and confuses the model
        outcome = "A manager reviewed the request and declined the refund. Offer to escalate."
    msg = cheap.invoke(f"Write a 2-sentence reply to the customer. Their request: {state['request']}\n"
                       f"Final decision (don't contradict it): {outcome}")
    return {"reply": msg.text}


builder = StateGraph(RefundState)
for name, fn in [("lookup", lookup), ("propose", propose), ("human_review", human_review),
                 ("issue_refund", issue_refund), ("reply", reply)]:
    builder.add_node(name, fn)
builder.add_edge(START, "lookup")
builder.add_edge("lookup", "propose")
builder.add_edge("propose", "human_review")
builder.add_conditional_edges("human_review", route_after_review)
builder.add_edge("issue_refund", "reply")
builder.add_edge("reply", END)
graph = builder.compile(checkpointer=InMemorySaver())   # ⚠️ interrupts NEED a checkpointer


# ---------------------------------------------------------------------------
# 1. Pause, then resume with an approval
# ---------------------------------------------------------------------------
trace.step("1. interrupt() → pause → Command(resume=...)")

thread = {"configurable": {"thread_id": "refund-1"}, "callbacks": [Tracer()]}
result = graph.invoke({"order_id": "A-1001", "request": "I signed up 3 days ago, please refund me."}, thread)

# The run stopped. The result has an "__interrupt__" key with what we passed to interrupt():
pending = result["__interrupt__"][0]
print(f"\n⏸  paused: {pending.value}")
print(f"   next node to run: {graph.get_state(thread).next}")
# In a web app you'd now return this question to the UI and END the request. Hours later, when
# the manager clicks "Approve", a new request resumes the SAME thread_id:
result = graph.invoke(Command(resume={"approved": True}), thread)
print(f"\n✅ refunded=${result['refunded']:.2f}\n✉️  {result['reply']}")
# ⚠️ GOTCHA: look at the 👀 lines: human_review started TWICE. On resume, the node re-runs from
# the top. Anything before interrupt() must be safe to repeat: no payments, no emails there.
# That's why issue_refund is its own node AFTER the review.


# ---------------------------------------------------------------------------
# 2. Edit and reject
# ---------------------------------------------------------------------------
trace.step("2. Edit the amount / reject")

t2 = {"configurable": {"thread_id": "refund-2"}, "callbacks": [Tracer()]}
graph.invoke({"order_id": "A-1001", "request": "Refund please, the product isn't for us."}, t2)
result = graph.invoke(Command(resume={"approved": True, "amount": 500.0}), t2)   # manager edits
print(f"✏️  edited: refunded ${result['refunded']:.2f} ({result['proposal']['reason']})")

t3 = {"configurable": {"thread_id": "refund-3"}, "callbacks": [Tracer()]}
graph.invoke({"order_id": "A-1001", "request": "Refund please."}, t3)
result = graph.invoke(Command(resume={"approved": False}), t3)
print(f"🚫 rejected: refunded={result.get('refunded')}\n✉️  {result['reply']}")

t4 = {"configurable": {"thread_id": "refund-4"}, "callbacks": [Tracer()]}
result = graph.invoke({"order_id": "A-1002", "request": "Charged by mistake yesterday."}, t4)
print(f"🤖 auto-approved (≤ ${AUTO_APPROVE_LIMIT}): refunded ${result['refunded']:.2f}, "
      f"interrupted={'__interrupt__' in result}")


# ---------------------------------------------------------------------------
# 3. Streaming: updates + custom progress + LLM tokens, together
# ---------------------------------------------------------------------------
trace.step("3. stream_mode=['updates', 'custom', 'messages']")

t5 = {"configurable": {"thread_id": "refund-5"}}   # no Tracer here: the stream IS the output
inputs = {"order_id": "A-1002", "request": "I upgraded by accident, refund the difference?"}
# version="v2": every chunk is a dict {"type": <mode>, "ns": <subgraph path>, "data": ...}
for chunk in graph.stream(inputs, t5, stream_mode=["updates", "custom", "messages"], version="v2"):
    if chunk["type"] == "custom":                       # what nodes sent with get_stream_writer()
        print(f"  {chunk['data']['progress']}")
    elif chunk["type"] == "updates":                    # a node finished
        if "reply" in chunk["data"]:
            print()                                     # end the line of streamed tokens
        print(f"  ✔ {', '.join(chunk['data'])} done")
    elif chunk["type"] == "messages":                   # LLM tokens, as they arrive
        token, meta = chunk["data"]
        if meta["langgraph_node"] == "reply" and token.text:   # only the reply node's tokens
            print(token.text, end="", flush=True)
print()
# ⚠️ GOTCHA: if no tokens appear, check your nodes for model.invoke(..., config={"callbacks": [...]}).
# Passing callbacks to a model INSIDE a node replaces the ones LangGraph uses to capture tokens,
# so stream_mode="messages" goes silent. Pass callbacks once, when you invoke/stream the graph.
# 💡 WHY three modes: "updates" drives a step list in the UI, "custom" shows friendly progress
# ("Looking up your order..."), "messages" types the answer out live. Phase 7 sends these to a
# browser over Server-Sent Events.


# ---------------------------------------------------------------------------
# 4. Time travel: go back to a checkpoint and run a different future
# ---------------------------------------------------------------------------
trace.step("4. Time travel: replay and fork")

history = list(graph.get_state_history(thread))   # thread "refund-1" from section 1, newest first
for s in reversed(history):
    print(f"  step {s.metadata['step']:>2}  next={s.next!s:<20} id={s.config['configurable']['checkpoint_id'][-8:]}")

# The checkpoint just before human_review ran: the proposal exists, no decision yet.
before_review = next(s for s in history if s.next == ("human_review",))
print(f"\n⏪ going back to before human_review: proposal = ${before_review.values['proposal']['amount']:.2f}")

# FORK: change the state at that checkpoint. update_state returns the config of a NEW checkpoint
# branching off the old one. The original history is untouched.
smaller = {"amount": 40.0, "reason": "Goodwill credit instead of a full refund."}
fork = graph.update_state(before_review.config, {"proposal": smaller})
result = graph.invoke(None, {**fork, "callbacks": [Tracer()]})   # None = "continue from here"
print(f"🔀 forked future: refunded ${result['refunded']:.2f} (under the limit, so no interrupt this time)")
print(f"   original thread still says: refunded ${history[0].values['refunded']:.2f}")
# 💡 WHY: debugging ("what if the model had proposed X?") without re-running the expensive steps
# before that point, and "undo" in a UI. Replaying with graph.invoke(None, old_checkpoint_config)
# re-runs everything after that checkpoint, including LLM calls and interrupts.

trace.show_totals("Lesson 04 totals")

# 🧪 TRY:
#   1. Move the 💸 "refund" print into human_review BEFORE interrupt(). Run section 1. How many
#      times does it print? Now you know why payments must be in their own node.
#   2. Resume a thread that isn't paused: graph.invoke(Command(resume=...), t4). What happens?
#   3. Add a second interrupt in issue_refund ("Confirm the payment method?"). Resume twice.
#   4. In section 4, fork with amount=900 instead. Where does the new run stop?
#   5. For agents, an interrupt can live inside a TOOL: an `ask_human(question)` tool that calls
#      interrupt(question). Build it with create_agent + a checkpointer. (LangChain also ships
#      HumanInTheLoopMiddleware, which pauses before chosen tools for approve/edit/reject.)
