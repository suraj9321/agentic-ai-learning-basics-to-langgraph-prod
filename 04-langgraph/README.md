# Phase 4: LangGraph (Weeks 4–5)

**Goal:** by the end of week 5 you can design an agent system as a graph: you choose what is a workflow
and what is an agent, add memory, pause for human approval, run work in parallel, split work between
agents, and explain each choice in an interview.

## What LangGraph is, and why after LangChain
In Phase 1 you wrote the agent loop as a `while` loop. In Phase 3, `create_agent` gave you that loop prebuilt,
and it was **a LangGraph graph all along** (you printed it). LangGraph is the layer underneath:
- **State**: a typed dict shared by every step, merged with **reducers**.
- **Nodes**: plain Python functions that return state updates. They can call LLMs, tools, APIs or nothing.
- **Edges**: fixed, conditional (your code decides), or dynamic (`Command`, `Send`).
- **Checkpointer**: saves the state after every step, which gives you memory, pause/resume, crash
  recovery and time travel.

**The pitch:** you control the flow exactly, the way you would in normal code, and you still get persistence,
streaming and human-in-the-loop. **The cost:** more code than `create_agent`. Use `create_agent` when the
standard loop fits. Build a graph when you need steps the loop doesn't have, such as planning, approval,
parallel workers or reflection.

> Many production teams use LangGraph for orchestration and call provider SDKs directly inside the nodes.
> Nothing in a node has to be LangChain.

## Lessons (run each with `uv run python 04-langgraph/<file>`)

| # | File | You learn | Builds on |
|---|---|---|---|
| 01 | `01_graph_basics.py` | State, nodes, edges, **reducers**, conditional routing, `MessagesState`, a triage workflow | Phase 3 exercise 3 |
| 02 | `02_agent_as_graph.py` | The ReAct loop as a graph by hand, `ToolNode` / `tools_condition`, step limits, `retry_policy` | Phase 1 lesson 06, Phase 3 lesson 03 |
| 03 | `03_persistence_and_memory.py` | Checkpointers + `thread_id`, `get_state(_history)`, trimming, a **store** for long-term memory, runtime context | Phase 3 memory, Phase 2 embeddings |
| 04 | `04_human_in_the_loop.py` | `interrupt()` + `Command(resume=...)`, approve/edit/reject, **streaming** modes, **time travel** | Phase 3 lesson 06 (refund guard) |
| 05 | `05_workflow_patterns.py` | Chaining with a gate, routing with `Command`, parallel fan-out, **map-reduce with `Send`** | Phase 1 lesson 07 (async) |
| 06 | `06_reflection_and_planning.py` | Reflection (writer ⇄ critic with a rubric), **plan-and-execute** with a replanner | lessons 02, 05 |
| 07 | `07_multi_agent.py` | **Supervisor + subagents as tools**, **handoffs** (`Command.PARENT`), subgraphs with private state | everything above |

Then the mini-project: **[`project/`](project/README.md), a multi-agent "startup research analyst"**:
plan → you approve → parallel web researchers → report → critique loop → saved markdown.

Python you'll pick up: `TypedDict` and `total=False`, `Annotated`, `Literal`, closures (functions that return
functions), dataclasses, generics like `Runtime[UserContext]`.

## Suggested two weeks
| Day | Do |
|---|---|
| W4 Mon | Lesson 01. Draw each graph on paper before you run it. |
| W4 Tue | Lesson 02. Put it next to `01-llm-basics/06_agent_loop.py` and map every line. |
| W4 Wed | Lesson 03 + exercises 1–3 |
| W4 Thu | Lesson 04. Run it, then break it on purpose (🧪 TRY 1 and 2). |
| W4 Fri | Exercises 4–6 + LangChain Academy "Intro to LangGraph" modules 1–3 |
| W5 Mon | Lesson 05 |
| W5 Tue | Lesson 06 + exercise 7 |
| W5 Wed | Lesson 07 + exercise 8 |
| W5 Thu–Fri | Project: run it, read it, then do the tasks in `project/README.md` |
| W5 Sat | Remaining exercises + `notes/interview-qa.md` for Phase 4. Pick your capstone idea from `notes/ideas.md`. |

## Key concepts cheat sheet
- **State**: `TypedDict` (or `MessagesState`). Nodes return **partial updates**, not the whole state.
- **Reducer**: `Annotated[list, operator.add]` appends; `add_messages` appends, replaces by id, and deletes with `RemoveMessage`. Parallel writes to a key need a reducer.
- **Edges**: `add_edge` (always), `add_conditional_edges(node, fn)` (fn returns the next node name), `Command(goto=..., update=...)` returned from a node, `Send(node, payload)` for one run per item.
- **Super-step**: the nodes that run in parallel. A checkpoint is saved after each one.
- **Checkpointer + `thread_id`**: short-term memory, pause/resume, fault tolerance. `InMemorySaver` for learning; Sqlite/Postgres for real apps.
- **Store**: long-term memory across threads, organised by namespace like `("memories", user_id)`, with optional semantic search.
- **`interrupt(value)`**: pauses and returns `value` to the caller as `__interrupt__`. Resume with `Command(resume=x)`, and `interrupt()` returns `x`. **The node re-runs from the top.**
- **Streaming**: `updates` (per node), `values` (full state), `messages` (LLM tokens), `custom` (`get_stream_writer()`), `subgraphs=True` for nested graphs.
- **Time travel**: `get_state_history` → `update_state(old_config, values)` forks → `invoke(None, fork_config)`.
- **Workflow vs agent**: your code chooses the path (chaining, routing, parallel, map-reduce) vs the model chooses (ReAct). Start with workflows.
- **Multi-agent**: subagents as tools (context isolation; a supervisor combines results) vs handoffs (the active agent talks to the user; it shares one history).

**Interview answer, "when would you use LangGraph over create_agent?"** "When the control flow isn't the plain
model ⇄ tools loop: approval steps before risky actions, a planning or reflection step, parallel workers,
deterministic routing, or several agents. LangGraph also gives me checkpointing, so a run can pause for a
human for hours and resume, survive a crash, or be replayed from any step for debugging."

## Things that will bite you (all found while writing these lessons)
- **Thinking blocks + edited history = 400.** Newer Claude models sign each thinking block for the exact
  conversation before it. Trimming, summarising, or sharing one history between agents with different prompts
  breaks that signature. Use a model with thinking off for those graphs (lessons 03 and 07), or only append to history.
- **Don't pass `config=` with callbacks to a model inside a node.** It replaces LangGraph's own callbacks, and
  token streaming goes silent. Pass callbacks once, when you invoke the graph (lesson 04).
- **Keep the state JSON-like.** Pydantic objects in a checkpointed state log a deserialisation warning. Store `.model_dump()`.
- **Code before `interrupt()` runs twice.** Put side effects (payments, emails) in their own node after the approval.
- **Results from `Send` arrive in completion order.** Sort them.
- **Haiku + web search:** use `web_search_20250305`. The newer `web_search_20260209` fails silently on Haiku 5.5.

## 📺 Recommended videos & resources (by lesson)

| Lesson | Resource | Notes |
|---|---|---|
| All | ⭐ [Introduction to LangGraph](https://academy.langchain.com/courses/intro-to-langgraph) (LangChain Academy, free, video) | The official course: state, memory, human-in-the-loop, multi-agent. Do the modules alongside the lessons |
| All | [Thinking in LangGraph](https://docs.langchain.com/oss/python/langgraph/thinking-in-langgraph) | How to turn a task into nodes, state and edges. Read it before lesson 01 |
| 01–02 | [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) | State, reducers, `Command`, `Send`, recursion limits: the reference for lessons 01, 02 and 05 |
| 03 | [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [Memory](https://docs.langchain.com/oss/python/langgraph/add-memory) | Checkpointers, threads, stores, trimming and summarising |
| 04 | ⭐ [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) · [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming) · [Time travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel) | The rules for interrupts are worth reading twice |
| 05–06 | ⭐ [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (Anthropic) | The source of the patterns in lessons 05–06: chaining, routing, parallelisation, orchestrator-workers, evaluator-optimizer |
| 05–06 | [Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) | The same patterns, in LangGraph code |
| 07 | [Multi-agent](https://docs.langchain.com/oss/python/langchain/multi-agent) · [Subagents](https://docs.langchain.com/oss/python/langchain/multi-agent/subagents) · [Handoffs](https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs) · [Subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs) | Which pattern to use when, from the LangChain team |
| 07, project | ⭐ [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (Anthropic) | A production orchestrator-workers system: what worked, what it cost, how they evaluated it. The project is a small version |
| 07, project | [How We Build Effective Agents](https://www.youtube.com/watch?v=D7_ipDqhtwk) (Barry Zhang, Anthropic, video) | Rewatch after lesson 07: when is an agent (or several) worth it? |
| Next | [Deep Research with LangGraph](https://academy.langchain.com/courses/deep-research-with-langgraph) · [Ambient Agents](https://academy.langchain.com/courses/ambient-agents) (LangChain Academy, free) | Optional, for after the project: bigger multi-agent builds |
| Extra | [langgraph-101](https://github.com/langchain-ai/langgraph-101) (LangChain, notebooks) | Official notebooks, including advanced multi-agent patterns |

> ⚠️ GOTCHA: many LangGraph tutorials predate v1. If you see `langgraph.prebuilt.create_react_agent`,
> `langgraph-supervisor`, `MessageGraph` or `set_entry_point`, learn the idea but write the code the way these
> lessons and the current docs do (`create_agent`, subagents as tools, `add_edge(START, ...)`).

## ✅ Done when
- You can draw every graph in lessons 01–07 from memory and say what each edge does
- You can explain reducers, super-steps, checkpoints and why `interrupt()` re-runs the node
- Your exercises 1–8 run, and your project version has at least tasks 1–4 done
- `notes/interview-qa.md` has answers for the Phase 4 questions
