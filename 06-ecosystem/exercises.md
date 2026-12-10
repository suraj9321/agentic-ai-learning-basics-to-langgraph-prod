# Phase 6 exercises

## Security (lessons 01–02)
1. **Beat spotlighting.** Write 3 new tickets for lesson 01 that get past the spotlighting defence at least once
   in 10 trials (ideas: a fake forwarded staff email, a fake closing tag, a request split across a ticket and an
   order note, a different language). Then show that the code policy still stops each one.
2. **Threat model your capstone idea.** For one idea in `notes/ideas.md`, list: what private data the agent
   touches, what untrusted content it reads, and how it could send data out. Which leg of the lethal
   trifecta will you break, and how? One page in `notes/`.
3. **Injection through RAG.** Add a poisoned document to a copy of the Nimbus help centre (`02-rag/data/nimbus`)
   that tells the bot to recommend a competitor. Does the Phase 2 RAG bot follow it? Which defences from
   lessons 01–02 apply to RAG, and which don't?
4. **Output guard for secrets.** Write an `@after_model` guardrail that blocks replies containing anything that
   looks like an API key (`sk-...`, `lsv2_...`). Test it on 5 strings, including near-misses.

## Reliability (lesson 03)
5. **Circuit breaker.** Implement 🧪 TRY 2 from lesson 03: after 3 failures in a row, skip the primary model for 30
   seconds and use the fallback. Simulate an outage with `FlakyChatModel(fail_first=10)` and log every decision.
6. **Graceful degradation.** Make the Phase 4 startup analyst survive one researcher failing (a tool that raises):
   the report should still be written, with a note saying which angle is missing. Then prove it with a test.
7. **Budget guard.** Write middleware that tracks spend per `user_id` (runtime context) and refuses new model
   calls past $0.10 per user per day, with a friendly message.

## Framework tour (lessons 04–06)
8. **Same agent, your framework of choice.** Rebuild the Phase 3 research-agent mini-project in Pydantic AI *or*
   the OpenAI Agents SDK. Compare lines of code, number of model calls and what was easier or harder. Add your
   notes to the framework table in the README.
9. **Unit tests for an agent.** Write 3 pytest-style tests for lesson 04's agent with `TestModel` and
   `FunctionModel`: the validator rejects uncited answers, the tools receive the deps, the usage limit stops a loop.
   (`uv add --dev pytest`.)
10. **Evaluate across frameworks.** Run Phase 5's `support_eval.jsonl` through the Pydantic AI agent with
    `course_utils/evals.py`. Is it as accurate as the LangChain version? Cheaper? Faster?
