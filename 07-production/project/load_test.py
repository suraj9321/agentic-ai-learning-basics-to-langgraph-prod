"""
A small load test for the Nimbus support API: many concurrent chats, with the numbers that matter for an
LLM product. Time to FIRST token matters more than total time, because that's when the user sees an answer start.

    uv run python 07-production/project/load_test.py --url http://localhost:8000 --requests 12 --concurrency 4

Measures per request: HTTP status, time to first token (TTFT), total time, cost (from the "done" event).
Reports p50/p95 and the share of 429s (rate limited). ⚠️ Each successful request costs real money
(~$0.005 on Sonnet with caching); keep --requests small.
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx

QUESTIONS = ["Does Nimbus work with Microsoft Teams?", "How do I fix ERR-4012?", "What does Pro cost per year?",
             "Is my meeting data used to train AI?", "Can I add a 4th seat on Starter?", "Where are my invoices?"]


async def one_chat(client: httpx.AsyncClient, url: str, key: str, question: str) -> dict:
    start, first_token, done = time.perf_counter(), None, {}
    async with client.stream("POST", f"{url}/chat", json={"message": question},
                             headers={"X-API-Key": key}, timeout=120) as r:
        if r.status_code != 200:
            await r.aread()
            return {"status": r.status_code, "total": time.perf_counter() - start}
        event = None
        async for line in r.aiter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                if event == "token" and first_token is None:
                    first_token = time.perf_counter() - start
                if event == "done":
                    done = json.loads(line[5:])
    return {"status": 200, "ttft": first_token, "total": time.perf_counter() - start, "cost": done.get("cost_usd", 0)}


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--key", default="demo-key")
    p.add_argument("--requests", type=int, default=12)
    p.add_argument("--concurrency", type=int, default=4)
    args = p.parse_args()

    sem = asyncio.Semaphore(args.concurrency)   # at most N chats in flight (Phase 1 lesson 07)

    async def limited(i: int):
        async with sem:
            return await one_chat(client, args.url, args.key, QUESTIONS[i % len(QUESTIONS)])

    async with httpx.AsyncClient() as client:
        start = time.perf_counter()
        results = await asyncio.gather(*[limited(i) for i in range(args.requests)])
        wall = time.perf_counter() - start

    ok = [r for r in results if r["status"] == 200]
    by_status = {s: sum(1 for r in results if r["status"] == s) for s in sorted({r["status"] for r in results})}

    def pct(values, q):
        values = sorted(v for v in values if v is not None)
        return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")

    print(f"{args.requests} requests, concurrency {args.concurrency}, {wall:.1f}s wall time → statuses {by_status}")
    if ok:
        ttft, total = [r["ttft"] for r in ok], [r["total"] for r in ok]
        print(f"  time to first token  p50 {statistics.median(v for v in ttft if v):.2f}s   p95 {pct(ttft, 0.95):.2f}s")
        print(f"  total time           p50 {statistics.median(total):.2f}s   p95 {pct(total, 0.95):.2f}s")
        print(f"  throughput {len(ok) / wall:.2f} successful chats/s   cost ${sum(r['cost'] for r in ok):.4f} "
              f"(${sum(r['cost'] for r in ok) / len(ok):.4f} per chat)")
    if by_status.get(429):
        print("  429s: the per-user rate limit (RATE_LIMIT_PER_MINUTE) kicked in. That's the limiter working: "
              "real traffic comes from many users, each with their own limit.")


if __name__ == "__main__":
    asyncio.run(main())
