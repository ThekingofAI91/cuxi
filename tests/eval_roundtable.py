"""争鸣质量评测（收获卡 v0）。

跑 N 场真实圆桌会议，把发言记录和纪要交给判官，按「玩家收获卡」打分：
  addressed  困惑被正面回答了吗        0/1
  paths      给出至少两条不同的路径    0/1
  grounded   关键说法有本人依据        0/1
  takeaway   能一句话复述 + 知道怎么做 0/1
每项必须引用会议里的原话作依据，引不上按 0 分计。

用法：先起服务，再 `.venv/Scripts/python.exe tests/eval_roundtable.py`
结果写到 output/roundtable_eval_v0.json（实验期，暂不入 tests/ 基线）。
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.llm_json import extract_json  # noqa: E402
from tests.eval_rag import get_judge_fallback_llm, get_judge_llm  # noqa: E402

BASE = "http://127.0.0.1:8000"
RESULT_PATH = Path(__file__).resolve().parents[1] / "output" / "roundtable_eval_v0.json"

# 每场会议 = 一道「带着困惑来的议题」+ 两名角色。困惑要具体，不要议论题。
MEETINGS = [
    {
        "topic": "面对自卑感，一个人应当如何理解自己并采取行动？",
        "confusion": "我总觉得不如别人，越比越丧，不知道这种自卑到底是坏事还是能变成动力。",
        "characters": ["jung", "adler"],
        "rounds": 3,
    },
    {
        "topic": "考研失败了，这一年算是白费吗？接下来该怎么办？",
        "confusion": "我今年考研没考上，家里说我白读了一年，我自己也怀疑是不是走了弯路。",
        "characters": ["wangyangming", "zhangxuefeng"],
        "rounds": 3,
    },
]

JUDGE_PROMPT = """你扮演一位带着困惑来旁听这场对话的玩家。读完全部发言和主持人的收尾纪要后，回答四个问题。

【议题】{topic}
【玩家的困惑】{confusion}
【发言记录（按顺序）】
{transcript}
【主持人纪要】
{summary}

四个问题，每项 0 或 1，并且每项都要从上面的发言或纪要里逐字引用一句话作依据；引不出原话就按 0 计：
1. addressed：玩家的困惑被正面回答了吗？直接回应议题、没有绕开 = 1。
2. paths：给出了至少两条**不同**的路径或条件化建议（比如「如果你是…那么…」）= 1。
3. grounded：关键说法有本人原著或亲身经历的依据，不是空泛的鸡汤 = 1。
4. takeaway：能用一句话说出结论（写进 one_line），并且玩家知道自己接下来该做什么（写进 action）= 1。

另外指出这场会最差的一次发言（引用原话并说明为什么差），写进 worst。
只输出 JSON，不要解释：
{{"addressed": 0, "paths": 0, "grounded": 0, "takeaway": 0, "total": 0,
 "evidence": {{"addressed_quote": "", "paths_quote": "", "grounded_quote": ""}},
 "one_line": "", "action": "", "worst": "", "note": ""}}"""


def wait_ready(timeout: float = 90.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = httpx.get(BASE + "/persona/characters", timeout=3.0)
            if r.status_code < 500:
                print(f"[eval] server ready in {time.time() - t0:.1f}s")
                return
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit("[eval] server never became ready")


def run_meeting(cfg: dict) -> dict:
    """跑一场会，收集发言记录与纪要。"""
    payload = {"topic": cfg["topic"], "character_ids": cfg["characters"],
               "rounds": cfg["rounds"], "picker": "agent"}
    turns: list[dict] = []
    summary = None
    names: dict[str, str] = {}
    error = None
    t0 = time.time()
    with httpx.stream("POST", BASE + "/persona/roundtable", json=payload, timeout=600.0) as resp:
        if resp.status_code != 200:
            resp.read()
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        buf = ""
        for chunk in resp.iter_text():
            buf += chunk
            parts = buf.split("\n\n")
            buf = parts.pop()
            for block in parts:
                if not block.startswith("data: "):
                    continue
                try:
                    evt = json.loads(block[6:])
                except Exception:
                    continue
                et = evt.get("type")
                if et == "start":
                    for s in evt.get("speakers") or []:
                        names[s["id"]] = s["name"]
                elif et == "speaker_end":
                    turns.append({
                        "round": evt.get("round"),
                        "speaker_id": evt.get("character_id"),
                        "name": evt.get("name") or names.get(evt.get("character_id"), ""),
                        "content": evt.get("content") or "",
                    })
                elif et == "summary":
                    summary = evt.get("data")
                elif et == "error":
                    error = evt.get("content")
    print(f"[eval] 会议完成 {time.time() - t0:.0f}s，{len(turns)} 次发言，error={error}")
    return {"topic": cfg["topic"], "confusion": cfg["confusion"], "turns": turns,
            "summary": summary, "error": error}


async def judge(meeting: dict, llm, fallback) -> dict:
    transcript = "\n".join(
        f"[{t['name']} | 第 {t['round']} 轮] {t['content']}" for t in meeting["turns"]
    )
    summary = json.dumps(meeting["summary"], ensure_ascii=False) if meeting["summary"] else "（无）"
    prompt = JUDGE_PROMPT.format(topic=meeting["topic"], confusion=meeting["confusion"],
                                 transcript=transcript, summary=summary)
    try:
        resp = await llm.ainvoke(prompt)
        obj = extract_json(getattr(resp, "content", "")) or {}
    except Exception as e:
        print(f"[eval] 判官失败: {e}")
        obj = {}
    if not obj and fallback is not None:
        try:
            resp = await fallback.ainvoke(prompt)
            obj = extract_json(getattr(resp, "content", "")) or {}
        except Exception as e:
            print(f"[eval] 备用判官也失败: {e}")
    return obj


async def main() -> int:
    wait_ready()
    llm, fallback = get_judge_llm(), get_judge_fallback_llm()
    results = []
    for i, cfg in enumerate(MEETINGS, 1):
        print(f"\n===== 会议 {i}/{len(MEETINGS)}：{cfg['topic'][:24]} =====")
        meeting = run_meeting(cfg)
        score = await judge(meeting, llm, fallback)
        print(f"[eval] 收获卡: {json.dumps(score, ensure_ascii=False)[:400]}")
        results.append({**meeting, "harvest": score})
        await asyncio.sleep(5)
    total = sum(int((r.get("harvest") or {}).get("total") or 0) for r in results)
    print(f"\n[eval] 收获分合计 {total}/{4 * len(results)}")
    RESULT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] 已写入 {RESULT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
