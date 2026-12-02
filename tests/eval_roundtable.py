"""争鸣质量评测（收获卡 v0 + 满分范文对照）。

跑 N 场真实圆桌会议，收集发言与纪要，然后可选地打两种分：
- 收获卡（四问 0/1，合计 0-4）：困惑被正面回答 / 至少两条路径 / 说法有本人依据 / 能一句话带走
- 对照分（0-10）：把一篇满分范文当尺子，按同一标准给会议打分

开关：--no-judge 只收集会议记录不打分；--from-json 对已保存的记录重新打分。
结果写到 output/roundtable_eval_v0.json（实验期，暂不入 tests/ 基线）。

用法：
  .venv/Scripts/python.exe tests/eval_roundtable.py
  .venv/Scripts/python.exe tests/eval_roundtable.py --no-judge
  .venv/Scripts/python.exe tests/eval_roundtable.py --from-json output/roundtable_eval_v0.json \
      --reference output/reference_damaige_love6.txt
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.roundtable_judge import calibrated, harvest_card  # noqa: E402
from tests.eval_rag import get_judge_fallback_llm, get_judge_llm  # noqa: E402

BASE = "http://127.0.0.1:8000"
RESULT_PATH = Path(__file__).resolve().parents[1] / "output" / "roundtable_eval_v0.json"
DEFAULT_REFERENCE = Path(__file__).resolve().parents[1] / "output" / "reference_damaige_love6.txt"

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


async def main() -> int:
    ap = argparse.ArgumentParser(description="圆桌质量评测")
    ap.add_argument("--no-judge", action="store_true", help="只收集会议记录，不打分")
    ap.add_argument("--reference", type=str, default="", help="满分范文文本路径（触发 0-10 对照分）")
    ap.add_argument("--from-json", type=str, default="", help="跳过跑会，对已保存的记录重新打分")
    ap.add_argument("--out", type=str, default=str(RESULT_PATH))
    args = ap.parse_args()

    results: list[dict] = []
    if args.from_json:
        results = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        print(f"[eval] 载入 {len(results)} 场已保存的会议")
    else:
        wait_ready()
        for i, cfg in enumerate(MEETINGS, 1):
            print(f"\n===== 会议 {i}/{len(MEETINGS)}：{cfg['topic'][:24]} =====")
            results.append(run_meeting(cfg))
            await asyncio.sleep(5)

    if not args.no_judge:
        llm, fallback = get_judge_llm(), get_judge_fallback_llm()
        reference_text = ""
        if args.reference:
            reference_text = Path(args.reference).read_text(encoding="utf-8")
        for i, meeting in enumerate(results, 1):
            card = await harvest_card(meeting, llm, fallback)
            meeting["harvest"] = card
            line = " / ".join(f"{k}={card.get(k)}" for k in ("addressed", "paths", "grounded", "takeaway"))
            print(f"[eval] 会议 {i} 收获卡: {line}  total={card.get('total')}")
            if reference_text:
                cal = await calibrated(meeting, reference_text, llm, fallback,
                                       reference_note="Michael 大麦哥《关于爱情想明白了的六件事》")
                meeting["calibrated"] = cal
                print(f"[eval] 会议 {i} 对照分: {cal.get('score')}  维度={cal.get('dimensions')}")
            await asyncio.sleep(4)

    total = sum(int((r.get("harvest") or {}).get("total") or 0) for r in results)
    print(f"\n[eval] 收获分合计 {total}/{4 * len(results)}")
    out = Path(args.out)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] 已写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
