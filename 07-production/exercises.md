# Phase 7 exercises

## API (lessons 01–02)
1. **List my conversations.** Add a `conversations` table in Postgres (user_id, thread_id, title, last_active),
   write to it on every `/chat`, and add `GET /threads` that lists the user's own threads. Show them in the UI sidebar.
2. **Cancel a run.** When the browser closes the connection mid-answer, does the agent keep running (and costing)?
   Find out (log in `stream_run`), then make it stop. Hint: `await request.is_disconnected()`.
3. **Friendlier progress.** Map tool names to messages ("Searching the help centre…", "Looking up your order…")
   and show them in the UI while the agent works.
4. **Tests.** Write pytest tests for the API with `TestClient` and a fake model (Phase 6 lesson 04's idea, or
   LangChain's `GenericFakeChatModel`) so the tests make no API calls: auth, 422, 429, isolation, the approval flow.

## Persistence and operations (lesson 03)
5. **Idempotency that survives restarts.** `REFUNDS` in `app/agent.py` lives in memory. Move it to a Postgres
   table with a unique key, so a retried approval can't refund twice, even across containers.
6. **Cleanup job.** A script (or a scheduled container) that prunes threads idle for 7 days and deletes threads
   idle for 365 days. How would you make it safe to run twice at the same time?
7. **Structured logs → numbers.** Pipe `docker compose logs api` into a script that prints requests, p95 latency,
   cost per user and error rate (Phase 5 lesson 06's dashboard, from real logs).

## Cost (lesson 04)
8. **Cache the agent.** Check `cache_read_tokens` in the API logs over a 5-message conversation. Which part of
   the prompt is cached on each call, and which isn't? Can you raise the cached share?
9. **Effort sweep.** Run Phase 5's eval through the API's agent at effort low / medium / high. Plot (or tabulate)
   correctness vs cost vs latency. Which setting would you ship?

## System design (lesson 05)
10. Do practice problems 1 and 2 in `notes/system-design.md`, 45 minutes each, then compare with a friend's or an
    LLM's design. Where did your numbers differ, and why?
