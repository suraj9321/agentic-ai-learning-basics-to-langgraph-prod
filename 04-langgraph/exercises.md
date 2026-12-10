# Phase 4 exercises

Write each one as a new file in this folder (e.g. `ex01_*.py`). Use the lessons as reference, not as a
copy-paste source: the point is to wire graphs yourself.

## Graph basics and memory (week 4)
1. **Explain it.** In `notes/interview-qa.md`: what is a reducer, what is a super-step, and why does a
   parallel write to the same key fail without a reducer? Draw the graph from lesson 02 by hand.
2. **Ticket triage, extended.** Take lesson 01 section 4 and add: an `escalate` node for urgency
   `high` that runs before drafting, and a `quality_check` node at the end that uses code (not an LLM)
   to reject replies over 80 words and send them back to be redrafted (max 2 times).
3. **Persistent chat.** Rebuild lesson 03's chat with `SqliteSaver` (`uv add langgraph-checkpoint-sqlite`).
   Run the script twice with the same `thread_id`: the second run should remember the first.
   Then print `get_state_history` and explain each checkpoint's `source` and `step`.
4. **Memory you can see.** Add two commands to lesson 03's long-term-memory assistant: `/memories`
   (list everything stored for the user) and `/forget <text>` (delete the closest memory with
   `store.search` + `store.delete`). Why does this matter for privacy and prompt injection?

## Human-in-the-loop and streaming (week 4)
5. **Approve tool calls in an agent.** Take lesson 02's hand-built agent and add a `review` node between
   `model` and `tools` that calls `interrupt()` only when the model asks for a tool in a `RISKY_TOOLS` set.
   The human can approve, reject (the model gets a ToolMessage saying "rejected by user"), or edit the args.
   Then compare with LangChain's `HumanInTheLoopMiddleware`.
6. **A progress UI in the terminal.** Stream lesson 06's plan-and-execute graph with
   `stream_mode=["updates", "custom", "messages"]` and print: the plan as a checklist, a ✔ as each step
   finishes, and the final answer token by token.

## Patterns and multi-agent (week 5)
7. **Map-reduce over your PDFs.** Use `Send` to summarise every page of `02-rag/project/docs` in parallel
   (max 4 at a time), then reduce into a one-page brief. Then compare: time, cost, and quality vs sending
   the whole document in one prompt.
8. **Supervisor with three experts.** Extend lesson 07 section 1 with a `security_expert` subagent. Write 6
   test questions and record which experts get called for each. Fix the supervisor prompt until routing
   is right for all 6. (Phase 5 turns this into a proper eval.)
9. **Handoffs, done right.** Do 🧪 TRY 3 from lesson 07: make the hand-back from billing to sales work
   without sales "correcting" billing. Try at least two fixes and write down which one worked and why.
10. **Single agent vs multi-agent.** Answer the same 5 questions with (a) one `create_agent` with all the
   tools and (b) lesson 07's supervisor. Make a table: model calls, tokens, cost, latency, answer quality.
   When is the multi-agent version worth it? This table is interview gold.

## Stretch
11. **Functional API.** Rebuild lesson 04's refund workflow with `@entrypoint` and `@task`
   (`from langgraph.func import entrypoint, task`) instead of `StateGraph`. Which version is easier to read?
   Which is easier to draw and debug?
12. **Durable execution.** Make a node in the project crash on purpose halfway through the research (raise an
   exception in one researcher). Then resume the same thread with `graph.invoke(None, config)`. Which nodes
   run again, and which results were kept from the checkpoint?
