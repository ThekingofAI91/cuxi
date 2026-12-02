"""圆桌质量判官：独立模块，可开关。

两个判官：
- harvest_card   玩家收获卡：四问 0/1，每问必须逐字引用会议原话，合计 0-4
- calibrated     满分范文对照：把一篇范文当 10 分，按同一把尺子给会议打 0-10

开关方式：tests/eval_roundtable.py --no-judge 关掉打分，只收集会议记录。
判官只是尺子，不是门槛——分数低不拦截任何东西，只用来对比改动前后的质量。
"""
from __future__ import annotations

import json

from src.core.llm_json import extract_json

HARVEST_PROMPT = """你扮演一位带着困惑来旁听这场对话的玩家。读完全部发言和主持人的收尾纪要后，回答四个问题。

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

CALIBRATED_PROMPT = """你是一位严格的内容评审。

第一篇是**满分范文（10 分）**，第二篇是一场「圆桌对话」的完整记录。
两篇题材不同没有关系——比的不是内容，而是「给一个带着人生困惑的年轻人答疑」这件事做得好不好。
请按同一把尺子给第二篇打 0-10 分（可以有 0.5），尺子是四个维度：
- depth：对困惑的回答是否说到根上，还是停留在正确的废话
- actionable：读完知不知道具体怎么做
- grounded：说法背后有没有真实经历或原著依据，是不是鸡汤
- expression：语言具体、有画面，还是空泛套话

先各用一句话说明范文在四个维度上做到了什么，再指出对话每一项差在哪、差多少分，最后给总分。
只输出 JSON，不要解释：
{{"score": 0, "dimensions": {{"depth": 0, "actionable": 0, "grounded": 0, "expression": 0}},
 "reference_strengths": ["", "", "", ""], "gaps": ["", ""], "worst": ""}}"""


def _transcript_text(meeting: dict) -> str:
    return "\n".join(
        f"[{t.get('name') or t.get('speaker_id')} | 第 {t.get('round')} 轮] {t.get('content')}"
        for t in meeting.get("turns") or []
    )


async def _ask(llm, prompt: str, fallback) -> dict:
    try:
        resp = await llm.ainvoke(prompt)
        obj = extract_json(getattr(resp, "content", "")) or {}
        if obj:
            return obj
    except Exception as e:
        print(f"[judge] 判官失败: {e}")
    if fallback is not None:
        try:
            resp = await fallback.ainvoke(prompt)
            return extract_json(getattr(resp, "content", "")) or {}
        except Exception as e:
            print(f"[judge] 备用判官也失败: {e}")
    return {}


async def harvest_card(meeting: dict, llm, fallback=None) -> dict:
    """玩家收获卡：四问 0/1，合计 0-4。"""
    prompt = HARVEST_PROMPT.format(
        topic=meeting.get("topic", ""),
        confusion=meeting.get("confusion", ""),
        transcript=_transcript_text(meeting),
        summary=json.dumps(meeting.get("summary"), ensure_ascii=False)
        if meeting.get("summary") else "（无）",
    )
    return await _ask(llm, prompt, fallback)


async def calibrated(meeting: dict, reference_text: str, llm, fallback=None,
                     reference_note: str = "") -> dict:
    """把满分范文当尺子，给会议打 0-10 分。"""
    prompt = CALIBRATED_PROMPT.format()
    prompt = (
        f"【满分范文（10 分）】{reference_note}\n{reference_text}\n\n"
        f"【圆桌对话记录】议题：{meeting.get('topic', '')}\n"
        f"玩家的困惑：{meeting.get('confusion', '')}\n"
        f"{_transcript_text(meeting)}\n\n"
        f"【主持人纪要】\n"
        f"{json.dumps(meeting.get('summary'), ensure_ascii=False) if meeting.get('summary') else '（无）'}\n\n"
        + prompt
    )
    return await _ask(llm, prompt, fallback)
