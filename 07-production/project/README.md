# 🛠 Mini-project: ship it

You have a working service in `app/`. This project takes it from "runs on my laptop" to "other people can use it,
and I know how it behaves": deploy, load test, harden, and set a cost budget.

## 1. Run the full stack and load test it
```bash
cd 07-production && API_PORT=8010 docker compose up --build -d        # API + Postgres
uv run python 07-production/project/load_test.py --url http://localhost:8010 --requests 12 --concurrency 4
```
Our run (Haiku 5.5 as the agent model, Postgres, one container):
```
12 requests, concurrency 4, 7.6s wall time → statuses {200: 10, 429: 2}
  time to first token  p50 2.27s   p95 3.15s
  total time           p50 2.58s   p95 3.58s
  throughput 1.32 successful chats/s   cost $0.0017 ($0.0002 per chat)
```
- The two 429s are the per-user rate limit (10/minute) doing its job.
- The first version used Sonnet 5.5, and time to first token ≈ total time (3.20 s vs 3.22 s): the final answer
  arrived in one burst after the tool call. We traced it down to the model's streaming behaviour after tool
  results (the raw SDK showed the same), and switched to Haiku 5.5, which streams and was as accurate on our eval.
  That's the kind of finding a load test is for.

## 2. Deploy it (pick one)
Any platform that runs a Docker container and gives you Postgres works. The steps are the same everywhere:
1. **Managed Postgres**: create a database (the platform's own, or Neon / Supabase) and copy its connection URL.
2. **Build and push the image**: from the repo root, `docker build -f 07-production/Dockerfile -t <registry>/nimbus-api .`
   and push it (or let the platform build from the repo using that Dockerfile).
3. **Set environment variables / secrets** on the platform: `ANTHROPIC_API_KEY`, `DATABASE_URL`, `APP_API_KEYS`
   (new, long, random keys: not the demo ones!), and optionally `AGENT_MODEL`, LangSmith variables.
4. **Port and health**: the container listens on 8000; point the platform's health check at `/health`.
5. **HTTPS**: the platform gives you an https URL. API keys must never travel over plain http.

Good options: **Google Cloud Run** (scales to zero; pair with Cloud SQL or Neon), **Fly.io** (fly.toml + `fly deploy`,
Fly Postgres), **Render** (a Web Service from the Dockerfile + Render Postgres), **Railway**. For LangGraph
specifically, **LangSmith Deployment** hosts the graph for you with persistence, streaming and HITL built in;
compare it with running your own API.

⚠️ Before you share the URL: replace the demo keys, keep the rate limit on, set a **spend limit on your
Anthropic account**, and remember the refund tools are fake (good, for a demo).

## 3. Harden it (do at least 2)
1. **Shared rate limiting and idempotency**: run 2 API containers (`docker compose up --scale api=2` behind a
   simple proxy, or 2 instances on your platform). Show that the in-memory rate limiter lets a user through twice as
   often, then move it and the refund idempotency store to Postgres (or Redis).
2. **Graceful shutdown**: a deploy kills containers. What happens to a stream in progress? Make the UI reconnect
   and show the finished answer by reading `GET /threads/{id}`.
3. **Cost guard**: a middleware that tracks spend per user per day (from the CostMeter numbers) and returns a
   friendly message above a limit. Alert (log an "alert" event) when total daily spend crosses a threshold.
4. **Evals in CI**: a GitHub Actions workflow that runs `05-observability-evals`' suite against the agent on every
   pull request and fails if correctness drops (Phase 5 project task 6 + Phase 8 lesson 07).
5. **Observability**: send traces to LangSmith (set the env vars on the container) or OpenTelemetry (Phase 5
   lesson 05), and link the `thread_id` in your logs to the trace.

## 4. Write it up (portfolio)
A short README section: architecture diagram, the load-test table, your cost per conversation and monthly
projection, the two most interesting bugs you hit (streaming bursts and validation inside streams are good ones),
and a link to the live demo. That's a complete "I shipped an agent" story.

## Interview talking points
- Why the API is stateless and Postgres holds conversations and paused runs; what breaks with in-memory state.
- How human approval works across HTTP requests and restarts.
- How you measured latency (time to first token vs total) and cost per request, and what you changed because of it.
- What you'd add before real customers: SSO, per-tenant isolation, shared rate limits, monitoring and alerts,
  eval gates in CI, data retention and deletion.
