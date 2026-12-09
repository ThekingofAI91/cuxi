"""通过正式 HTTPS 入口测量一对一 SSE、断线恢复与争鸣续接。"""

import argparse
import asyncio
import json
import os
import statistics
import time
from urllib.parse import urlsplit
from uuid import uuid4

import httpx


async def events(response):
    response.raise_for_status()
    if "text/event-stream" not in response.headers.get("content-type", ""):
        raise ValueError("服务没有返回 SSE")
    async for line in response.aiter_lines():
        if line.startswith("data: "):
            yield json.loads(line[6:])


async def chat(client, query, *, disconnect=False):
    sid, tid = uuid4().hex, uuid4().hex
    start = time.monotonic()
    first = None
    answer = False
    async with client.stream("POST", "/persona/query", json={"session_id": sid, "turn_id": tid, "query": query}) as response:
        async for event in events(response):
            kind = event.get("type")
            if disconnect and kind == "start":
                break
            if kind == "token" and first is None:
                first = round((time.monotonic() - start) * 1000)
            if kind in ("result", "questions"):
                answer = bool(event.get("content"))
            if kind == "error":
                return {"ok": False, "status": event.get("status_code", "sse_error"), "first_ms": first}
            if kind == "end":
                return {"ok": answer, "first_ms": first, "elapsed_ms": round((time.monotonic() - start) * 1000)}
    if disconnect:
        for _ in range(60):
            response = await client.get(f"/conversation/pending/{sid}", params={"turn_id": tid})
            response.raise_for_status()
            turn = response.json()
            if turn.get("status") == "completed":
                return {"ok": turn.get("turn_id") == tid and bool(turn["final_answer"])}
            if turn.get("status") in ("failed", "stopped", "interrupted"):
                return {"ok": False, "status": turn["status"]}
            await asyncio.sleep(1)
    return {"ok": False, "status": "missing_end", "first_ms": first}


async def roundtable(client):
    sid = uuid4().hex
    path = f"/persona/roundtable/{sid}"
    start = time.monotonic()
    async with client.stream("POST", "/persona/roundtable", json={
        "session_id": sid, "topic": "离开熟悉环境如何影响学习",
        "character_ids": ["jung", "adler"], "rounds": 1, "picker": "user",
    }) as response:
        async for event in events(response):
            if event.get("type") == "start":
                break
    for _ in range(90):
        response = await client.get(path + "/snapshot")
        response.raise_for_status()
        snapshot = response.json()
        if snapshot.get("choice_request"):
            choice = snapshot["choice_request"]
            candidates = choice.get("candidates") or []
            async with client.stream("POST", path + "/choice", json={
                "decision_id": choice["decision_id"], "character_id": candidates[0]["id"] if candidates else "__end__",
            }) as resumed:
                async for event in events(resumed):
                    if event.get("type") == "end":
                        return {"ok": True, "session_id": sid, "elapsed_ms": round((time.monotonic() - start) * 1000)}
                    if event.get("type") == "error":
                        return {"ok": False, "status": event.get("status_code", "sse_error")}
            break
        await asyncio.sleep(2)
    return {"ok": False, "status": "missing_completion"}


async def measure(operation):
    try:
        return await operation
    except httpx.HTTPStatusError as error:
        return {"ok": False, "status": error.response.status_code}
    except httpx.TimeoutException:
        return {"ok": False, "status": "timeout"}
    except httpx.TransportError:
        return {"ok": False, "status": "connection"}


async def run(args):
    password = os.environ.get("CHUXI_PROBE_PASSWORD")
    if not password:
        raise ValueError("请通过 CHUXI_PROBE_PASSWORD 提供内测账号密码")
    async with httpx.AsyncClient(base_url=args.url, timeout=args.timeout) as client:
        for route in ("/health", "/ready"):
            (await client.get(route)).raise_for_status()
        (await client.post("/auth/login", json={"account": args.account, "password": password})).raise_for_status()
        marker = uuid4().hex[:8]
        chats = await asyncio.gather(*[
            measure(chat(client, f"荣格如何理解梦与象征？演练编号 {marker}-{index}"))
            for index in range(args.concurrency)
        ])
        recovery = await measure(chat(client, f"象征有什么意义？演练编号 {marker}", disconnect=True))
        meeting = await measure(roundtable(client)) if args.roundtable else None
        times = [row["first_ms"] for row in chats if row.get("first_ms") is not None]
        report = {
            "chat": chats, "recovery": recovery, "roundtable": meeting,
            "completion_rate": sum(row["ok"] for row in chats) / len(chats),
            "first_token_p50_ms": statistics.median(times) if times else None,
            "rate_limited": sum(row.get("status") == 429 for row in chats),
            "timeouts": sum(row.get("status") in (504, "timeout") for row in chats),
        }
        if token := os.environ.get("CHUXI_PROBE_ADMIN_TOKEN"):
            stats = await client.get("/admin/stats", headers={"X-Admin-Token": token})
            stats.raise_for_status()
            report["model_budget"] = stats.json().get("model_budget")
            if meeting and meeting.get("session_id"):
                usage = next((row for row in stats.json()["week"]["recent_stages"]
                              if row["request_id"] == "rt:" + meeting["session_id"]), None)
                if usage:
                    meeting["cost"] = usage["cost"]
                    meeting["prompt_tokens"] = usage["prompt_tokens"]
                    meeting["completion_tokens"] = usage["completion_tokens"]
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report["completion_rate"] == 1 and recovery["ok"] and (meeting is None or meeting["ok"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--account", required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=150)
    parser.add_argument("--roundtable", action="store_true")
    args = parser.parse_args()
    parsed = urlsplit(args.url)
    if parsed.scheme != "https" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("远程预发布必须使用 HTTPS")
    if args.concurrency < 1:
        parser.error("并发数至少为 1")
    try:
        raise SystemExit(0 if asyncio.run(run(args)) else 1)
    except (ValueError, httpx.HTTPError) as error:
        parser.exit(1, f"{error}\n")
