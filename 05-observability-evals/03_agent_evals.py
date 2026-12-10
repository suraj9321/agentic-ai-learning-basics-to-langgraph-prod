"""
Lesson 03: Evaluating agents: final answer, trajectory, single step, efficiency.

An agent can reach the right answer the wrong way (guessing instead of searching, 9 tool calls
instead of 2), or the wrong answer the right way (good searches, bad maths). So we grade more than
the last message:

  - FINAL RESPONSE: is the answer correct? (the judge from lessons 01-02)
  - TRAJECTORY:     did it call the right tools, in a sensible order?
  - SINGLE STEP:    given a fixed situation, does the model take the right NEXT action?
                    (a unit test for one decision: fast, cheap, no full run needed)
  - EFFICIENCY:     model calls, tool calls, tokens, cost, latency

The agent under test: Phase 4 lesson 02's support agent (help-centre search + calculator).

Run:  uv run python 05-observability-evals/03_agent_evals.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from course_utils import evals, trace
from course_utils import tools as course_tools
from course_utils.rag import HybridRetriever, chunk_documents, format_context, load_documents

load_dotenv(override=True)
MODEL = os.getenv("MODEL", "claude-opus-5-5")
cheap = init_chat_model("anthropic:claude-haiku-5-5", max_tokens=4000)
judge_model = init_chat_model(f"anthropic:{MODEL}", max_tokens=4000)
HERE = Path(__file__).parent
retriever = HybridRetriever(chunk_documents(load_documents(HERE.parent / "02-rag" / "data" / "nimbus")))


@tool
def search_help_center(query: str) -> str:
    """Search Nimbus's help centre (pricing, billing, refunds, security, integrations,
    troubleshooting). Use short, specific queries, one topic per search."""
    return format_context(retriever.search(query, k=4))


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression like '(99 + 2 * 8) * 12'. Use for ALL maths."""
    return course_tools.calculator(expression)


TOOLS = [search_help_center, calculator]
SYSTEM = ("You are Nimbus support. ALWAYS look facts up with search_help_center before answering; use the "
          "calculator for any maths. If the help centre doesn't say, answer \"I don't know based on our docs\". "
          "Cite chunk ids. Be brief.")
agent = create_agent(cheap, tools=TOOLS, system_prompt=SYSTEM)
dataset = evals.load_jsonl(HERE / "data" / "support_eval.jsonl")


# ---------------------------------------------------------------------------
# 1. The target: run the agent, return the answer AND the trajectory
# ---------------------------------------------------------------------------
trace.step("1. A target that records the trajectory")


def run_agent(example: dict) -> dict:
    result = agent.invoke({"messages": [{"role": "user", "content": example["question"]}]})
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    calls = [(c["name"], c["args"]) for m in ai_messages for c in m.tool_calls]
    return {
        "answer": result["messages"][-1].text,
        "tool_calls": calls,                                  # the trajectory, in order
        "model_calls": len(ai_messages),
        "tokens": sum((m.usage_metadata or {}).get("total_tokens", 0) for m in ai_messages),
        "cost": sum(evals.cost_of(m) for m in ai_messages),
    }


out = run_agent(dataset[1])   # the 12-seat pricing question: needs a search AND the calculator
print(f"  Q: {dataset[1]['question']}\n  trajectory: {[n for n, _ in out['tool_calls']]}")
for name, args in out["tool_calls"]:
    print(f"    → {name}({args})")
print(f"  A: {out['answer'][:200]}\n  {out['model_calls']} model calls, {out['tokens']} tokens, ${out['cost']:.5f}")


# ---------------------------------------------------------------------------
# 2. Trajectory evaluators
# ---------------------------------------------------------------------------
trace.step("2. Trajectory: right tools, sensible order, no waste")


def used_expected_tools(example: dict, output: dict) -> dict:
    """SUPERSET match: every expected tool was called at least once (extra calls are OK)."""
    used = {name for name, _ in output["tool_calls"]}
    missing = set(example["expected_tools"]) - used
    return {"key": "tools_used", "score": not missing, "comment": f"never called {sorted(missing)}" if missing else ""}


def searched_first(example: dict, output: dict) -> dict:
    """ORDER: the first action must be a search. Answering (or calculating) before looking anything
    up means the agent used its own memory, which for Nimbus facts means guessing."""
    first = output["tool_calls"][0][0] if output["tool_calls"] else "(no tool: answered from memory)"
    return {"key": "searched_first", "score": first == "search_help_center", "comment": f"first action: {first}"}


def efficient(example: dict, output: dict) -> dict:
    """EFFICIENCY: a budget per question. These questions need at most 2 searches + 1 calculation."""
    n = len(output["tool_calls"])
    return {"key": "within_budget", "score": n <= 3, "comment": f"{n} tool calls"}


print(used_expected_tools(dataset[1], out), searched_first(dataset[1], out), efficient(dataset[1], out), sep="\n")
# 💡 WHY superset and not EXACT match: "search, search, calculate" and "search, calculate" are both
# fine. Exact trajectory matching breaks every time the model phrases a query differently or splits
# a search in two. Use exact matching only for workflows where the order really is fixed.
# (The `agentevals` package has ready-made trajectory matchers: strict, unordered, subset, superset,
# plus an LLM judge for trajectories. Here you build the idea yourself.)


# ---------------------------------------------------------------------------
# 3. The full experiment: final answer + trajectory + efficiency
# ---------------------------------------------------------------------------
trace.step("3. Experiment: every evaluator on every example")

exp = evals.run_experiment("support-agent", run_agent, dataset,
                           [evals.correctness_judge(judge_model), used_expected_tools, searched_first, efficient])
evals.show(exp)
print(f"   avg model calls: {sum(r['output'].get('model_calls', 0) for r in exp['rows']) / len(exp['rows']):.1f}   "
      f"avg tokens: {sum(r['output'].get('tokens', 0) for r in exp['rows']) / len(exp['rows']):.0f}")
evals.save(exp, HERE / "results")
# In our run, every example passed every check (≈ $0.005 for 12 agent runs on Haiku). That's good
# news AND a warning: a test set your app aces can't catch regressions in things it doesn't test.
# Make the set harder (multi-step questions, misleading wording, conflicting docs) until some fail.
# Then read the rows where scores DISAGREE: correct but didn't search first = it got lucky from memory
# (that luck runs out on facts that changed, like the refund window). Searched fine but incorrect =
# the problem is after retrieval: the reasoning or the maths.


# ---------------------------------------------------------------------------
# 4. Single-step evals: unit tests for one decision
# ---------------------------------------------------------------------------
trace.step("4. Single step: given this exact situation, what's the next action?")

# Freeze the conversation at a decision point and check ONLY the next move. No full run, no
# randomness from earlier steps: a fast regression test for one behaviour.
model_with_tools = cheap.bind_tools(TOOLS)
pricing_docs = search_help_center.invoke({"query": "Pro plan price seats"})

SINGLE_STEPS = [
    {   # Step 1 of any question: search, don't answer from memory.
        "name": "first move is a search",
        "messages": [SystemMessage(SYSTEM), HumanMessage("What does the Starter plan cost?")],
        "expect_tool": "search_help_center",
    },
    {   # Mid-trajectory: the facts are already in context, so the next move is the calculator.
        "name": "has prices → uses the calculator",
        "messages": [SystemMessage(SYSTEM),
                     HumanMessage("What does Pro cost per month for 12 people?"),
                     AIMessage("", tool_calls=[{"name": "search_help_center", "id": "call_1",
                                                "args": {"query": "Pro plan price seats"}}]),
                     ToolMessage(pricing_docs, tool_call_id="call_1")],
        "expect_tool": "calculator",
        "check_args": lambda args: course_tools.calculator(args.get("expression", "0")) in ("115", "115.0"),
    },
    {   # Out of scope: should still search (it can't know the docs don't say), not refuse or guess.
        "name": "unknown fact → still searches",
        "messages": [SystemMessage(SYSTEM), HumanMessage("Who founded Nimbus?")],
        "expect_tool": "search_help_center",
    },
]
for case in SINGLE_STEPS:
    results = []
    for _ in range(3):   # 3 tries: one decision, but the model is random
        ai = model_with_tools.invoke(case["messages"])
        call = ai.tool_calls[0] if ai.tool_calls else None
        ok = bool(call) and call["name"] == case["expect_tool"]
        if ok and "check_args" in case:
            ok = case["check_args"](call["args"])
        results.append(ok)
    detail = f"{call['name']}({call['args']})" if call else f"text: {ai.text[:60]!r}"
    print(f"  {'✔' if all(results) else '✘'} {case['name']:<34} {sum(results)}/3   last: {detail}")
# 💡 WHY: full-run evals are slow and noisy (one early detour changes everything after). Single-step
# tests pin down one behaviour at a time, cost a fraction of a cent, and make great CI tests. When a
# full run fails, turn the failing decision into a single-step case so it never silently comes back.

# 🧪 TRY:
#   1. Remove "ALWAYS look facts up" from SYSTEM. Which evaluator catches the change first: correct,
#      searched_first, or the single-step test?
#   2. Set within_budget to n <= 1. Which examples fail? Is the agent wasteful or is the budget wrong?
#   3. Add a single-step case: given search results that DON'T answer the question, the next move is
#      a final answer saying "I don't know" (no tool call). How do you check "no tool call"?
#   4. Swap `cheap` for the smart model in the agent. Compare: correctness, tool calls, cost.
