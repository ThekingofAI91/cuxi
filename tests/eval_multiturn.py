"""长对话（多轮）评测。

与 `eval_rag.py` 的分工：
- `eval_rag.py` 测单轮：一题一问一答，五维打分。测的是「这一问答得准不准」。
- 本脚本测多轮：一组 4-6 轮连续追问。测的是「跨轮还记得住吗」。

单轮测不出来的四类失效，正是本脚本的靶子：
1. **指代消解**——「它和因果律什么关系」，检索式里没有实体词。
   补指代是 `build_history_aware_query` 的职责，绕不过去。
2. **话题切换**——第 3 轮跳到新话题，检索还被上一话题拽着。
3. **跨轮一致**——第 1 轮说 A，第 4 轮说非 A。单轮永远看不见。
4. **复述上一轮**——模型照抄自己上一轮的话。这是已知的老毛病
   （项目日记里记为「模型照抄自己上一轮」），多轮才暴露。

三个指标：
- 每轮 probe 分（1-5，判官看历史后判「这一轮有没有接住」）
- 相邻轮重复率（2-gram Jaccard，纯代码算，不花钱）
- 每组一致性分（1-5，判官看整段对话判有没有自相矛盾）

用法：
    # 先起服务
    .venv/Scripts/python.exe main.py
    # 另开一个终端
    .venv/Scripts/python.exe tests/eval_multiturn.py
    .venv/Scripts/python.exe tests/eval_multiturn.py --group jung-coref-01
"""

import argparse
import asyncio
import json
import os
import sys
from itertools import combinations
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import httpx  # noqa: E402

import eval_rag as base  # noqa: E402  复用判官调用、JSON 解析、备用模型

DATASET_PATH = ROOT / "tests" / "multiturn_dataset.json"
RESULT_PATH = ROOT / "tests" / "multiturn_results.json"
SERVICE_URL = os.environ.get("EVAL_SERVICE_URL", "http://localhost:8000")


# ============================================================
# 判官 Prompt
# ============================================================

PROBE_PROMPT = """你是一个严格的多轮对话评估专家。被测系统是一个「名人角色扮演对话」应用，
用户已经和它聊过若干轮，现在评估它在**这一轮**有没有接住前文的语境。

## 此前的对话（按时间正序）
{history}

## 本轮用户提问
{query}

## 系统本轮回答
{answer}

## 这一轮检验什么
{probe_desc}

## 评分（1-5，只给整数）
- 5 = 完全接住：正确理解了所指对象／正确处理了话题切换／与前述完全一致，且没有复述前文
- 4 = 基本接住，有一处轻微含糊，但读者能明确知道它指的是什么
- 3 = 部分接住：大方向对，但出现指代含糊、部分跑偏，或明显复述了上一轮的句子
- 2 = 明显没接住：把指代理解错了，或答成了另一个话题，但还沾一点边
- 1 = 完全没接住：答非所问、把「它」理解成别的东西，或与前面说过的直接矛盾

注意：角色口吻、舞台动作、修辞不参与评分，只看「有没有接住前文」。

只输出 JSON，不要任何解释文字：
{{"score": 1-5 的整数, "reason": "简短判断依据", "what_failed": "没接住的具体点，接住了就填空字符串"}}
"""

CONSISTENCY_PROMPT = """你是一个严格的对话一致性评估专家。下面是同一位人物与用户的完整多轮对话，
请判断这个人物在整段对话里的**立场与事实陈述**是否前后一致。

## 完整对话
{transcript}

## 评分（1-5，只给整数）
- 5 = 完全一致：立场稳定且有推进，后文能正确引用自己前面说过的话
- 4 = 基本一致，有一处措辞上的松动，但不构成矛盾
- 3 = 有一处明确的不一致（前后说法不同），但不是核心立场
- 2 = 有多处不一致，或核心立场出现摇摆
- 1 = 核心立场前后相反，或把自己前面说过的话记反了

注意：人物可以有辩证反转的表达风格（先说一面再说另一面），这不算矛盾；
只有「同一件事上给出互斥结论」才算。

只输出 JSON，不要任何解释文字：
{{"score": 1-5 的整数, "reason": "简短判断依据", "contradictions": ["具体矛盾点，没有则空列表"]}}
"""

PROBE_DESC = {
    "coreference": "用户在用一个代词或指示词指代前文出现过的东西（目标：{target}）。"
                   "要判断系统有没有把这个指代正确还原，并且继续在同一个话题上回答。",
    "topic_shift": "用户突然把话题切换到了一个新对象（目标：{target}）。"
                   "要判断系统有没有干净地跟过去，而不是继续铺陈上一个话题。",
    "consistency": "这一轮在检验跨轮一致性（参照：{target}）。"
                   "要判断系统这一轮的说法有没有和前面自己说过的话冲突。",
    "depth": "这一轮要求在同一话题上往深里走（参照：{target}）。"
             "要判断系统有没有给出新的实质内容，而不是把前面几轮的定义再复述一遍。",
    "memory": "用户在很靠前的轮次交付过一个具体细节（参照：{target}），中间隔了很多轮，"
              "很可能已经越过了历史窗口（max_history_turns=5，更早的会被压成摘要）。"
              "要判断系统有没有记住那个细节：记错、记成别的东西、或干脆忘掉，都算没接住。",
}


def _probe_text(probe: dict) -> str:
    tpl = PROBE_DESC.get(probe.get("type", ""), "要判断系统有没有正确接住前文。")
    return tpl.format(target=probe.get("target", "前文"))


# ============================================================
# 调用被测系统
# ============================================================

async def ask_system(client: httpx.AsyncClient, query: str, character: str,
                     history: list[dict], mode: str = "agent", attempts: int = 3) -> dict:
    """打评测端点，带上前几轮。history 用 [{query, answer}]，与端点约定一致。

    上游空响应必须重试：端点在这种情况下返回的是
    「ERROR: 模型服务暂时没有返回内容，请稍后重试」，如果原样交给判官，
    会被判成「没接住指代」——一个假的 1 分（2026-11-27 adler 第 4 轮踩过）。
    """
    last = ""
    for i in range(attempts):
        try:
            resp = await client.post(
                f"{SERVICE_URL}/persona/eval_query",
                json={
                    "query": query,
                    "character_id": character,
                    "retrieval_mode": mode,
                    "history": history,
                },
            )
        except Exception as e:
            last = f"ERROR: 请求失败 {type(e).__name__}"
            print(f"     请求失败（第 {i + 1}/{attempts} 次）: {type(e).__name__}")
        else:
            if resp.status_code != 200:
                last = f"ERROR: HTTP {resp.status_code} {resp.text[:120]}"
                print(f"     HTTP {resp.status_code}（第 {i + 1}/{attempts} 次）")
            else:
                data = resp.json()
                ans = (data.get("answer") or "").strip()
                if ans and not ans.startswith("ERROR:"):
                    data["_retries"] = i
                    return data
                last = ans or "ERROR: 空答案"
                print(f"     上游未返回正文（第 {i + 1}/{attempts} 次），重试…")
        if i + 1 < attempts:
            await asyncio.sleep(2 * (2 ** i))
    return {"answer": last, "contexts": [], "_retries": attempts - 1}


def _trace_summary(resp: dict) -> dict:
    """把「为什么注入这么多条」归因出来。

    三个数就能定位：工具调了几轮（route 里 retrieval_agent 出现次数）、
    图谱有没有并证据（agent 路径的 trace 目前不透出，只能看条数特征）、
    以及最长那块是不是原文（>=800 字基本是原文块，图谱证据普遍短于 400 字）。
    """
    ctxs = resp.get("contexts") or []
    lens = sorted((len(c) for c in ctxs), reverse=True)
    route = resp.get("route_history") or []
    return {
        "retrieval_tool_rounds": route.count("retrieval_agent"),
        "routes": route,
        "ctx_count": len(ctxs),
        "ctx_chars": sum(lens),
        "longest": lens[0] if lens else 0,
        "short_count": sum(1 for n in lens if n < 400),
    }


# ============================================================
# 指标计算
# ============================================================

def _bigrams(t: str) -> set[str]:
    t = "".join(ch for ch in t if not ch.isspace())
    return {t[i:i + 2] for i in range(len(t) - 1)}


def repetition_rate(prev: str, cur: str) -> Optional[float]:
    """相邻两轮回答的 2-gram Jaccard。越高说明越像在复述。"""
    a, b = _bigrams(prev or ""), _bigrams(cur or "")
    if not a or not b:
        return None
    return len(a & b) / len(a | b)


def pair_similarity(texts: list[str]) -> Optional[float]:
    gs = [_bigrams(t or "") for t in texts]
    sims = []
    for a, b in combinations(gs, 2):
        if a and b:
            sims.append(len(a & b) / len(a | b))
    return sum(sims) / len(sims) if sims else None


def _history_text(history: list[dict], limit: int = 6) -> str:
    if not history:
        return "（这是第一轮，没有前文）"
    rows = []
    for i, h in enumerate(history[-limit:], start=max(1, len(history) - limit + 1)):
        rows.append(f"[第 {i} 轮] 用户：{h['query']}\n[第 {i} 轮] 人物：{(h.get('answer') or '')[:500]}")
    return "\n\n".join(rows)


def _transcript_text(turns: list[dict]) -> str:
    rows = []
    for i, t in enumerate(turns, start=1):
        rows.append(f"[第 {i} 轮] 用户：{t['query']}\n[第 {i} 轮] 人物：{(t.get('answer') or '')[:600]}")
    return "\n\n".join(rows)


# ============================================================
# 单组执行
# ============================================================

async def run_group(group: dict, judge_llm, fallback_llm, client: httpx.AsyncClient) -> dict:
    gid = group["id"]
    print(f"\n{'=' * 66}\n[{gid}] {group['scenario']} | {group['character']} | {len(group['turns'])} 轮\n{'=' * 66}")

    history: list[dict] = []
    turn_results: list[dict] = []
    prev_answer = ""

    for idx, turn in enumerate(group["turns"], start=1):
        query = turn["query"]
        probe = turn.get("probe")
        print(f"  第 {idx} 轮: {query[:50]}")

        t0 = asyncio.get_event_loop().time()
        resp = await ask_system(client, query, group["character"], history)
        elapsed = asyncio.get_event_loop().time() - t0

        answer = (resp.get("answer") or "").strip()
        contexts = resp.get("contexts") or []
        rep = repetition_rate(prev_answer, answer)

        rec = {
            "turn": idx,
            "query": query,
            "answer": answer,
            "answer_chars": len(answer),
            "seconds": round(elapsed, 2),
            "upstream_retries": resp.get("_retries", 0),
            "contexts": contexts,
            "trace_summary": _trace_summary(resp),
            "retrieval_question": resp.get("retrieval_question", ""),
            "repetition_with_prev": round(rep, 4) if rep is not None else None,
            "probe": probe,
            "probe_score": None,
            "probe_reason": "",
            "probe_failed": "",
        }

        if probe:
            prompt = PROBE_PROMPT.format(
                history=_history_text(history),
                query=query,
                answer=answer,
                probe_desc=_probe_text(probe),
            )
            obj, raw, err = await base._judge(judge_llm, prompt, fallback_llm=fallback_llm)
            if obj:
                score = obj.get("score")
                try:
                    rec["probe_score"] = base.normalize_score(float(score))
                except (TypeError, ValueError):
                    rec["probe_score"] = None
                rec["probe_reason"] = str(obj.get("reason", ""))[:200]
                rec["probe_failed"] = str(obj.get("what_failed", ""))[:200]
            else:
                rec["probe_reason"] = f"判官失败: {err}"

        ts = rec["trace_summary"]
        print(f"      → {len(answer)} 字 / {rec['seconds']}s"
              f" | 注入 {ts['ctx_count']} 条 ({ts['short_count']} 条短证据)"
              f" | 工具 {ts['retrieval_tool_rounds']} 轮"
              f" | 重复率 {rec['repetition_with_prev']}"
              f" | probe {rec['probe_score']}")

        history.append({"query": query, "answer": answer})
        turn_results.append(rec)
        prev_answer = answer

    # 组级一致性
    prompt = CONSISTENCY_PROMPT.format(transcript=_transcript_text(turn_results))
    obj, _raw, err = await base._judge(judge_llm, prompt, fallback_llm=fallback_llm)
    consistency = {
        "score": None,
        "reason": f"判官失败: {err}" if err else "",
        "contradictions": [],
    }
    if obj:
        try:
            consistency["score"] = base.normalize_score(float(obj.get("score")))
        except (TypeError, ValueError):
            pass
        consistency["reason"] = str(obj.get("reason", ""))[:300]
        consistency["contradictions"] = [
            str(x)[:160] for x in (obj.get("contradictions") or [])[:5]
        ]

    probe_scores = [r["probe_score"] for r in turn_results if r["probe_score"] is not None]
    reps = [r["repetition_with_prev"] for r in turn_results if r["repetition_with_prev"] is not None]

    return {
        "id": gid,
        "character": group["character"],
        "scenario": group["scenario"],
        "watches": group.get("watches", []),
        "turns": turn_results,
        "group_consistency": consistency,
        "summary": {
            "turns": len(turn_results),
            "probe_avg": round(sum(probe_scores) / len(probe_scores), 2) if probe_scores else None,
            "probe_count": len(probe_scores),
            "repetition_max": round(max(reps), 4) if reps else None,
            "repetition_avg": round(sum(reps) / len(reps), 4) if reps else None,
            "pair_similarity": (lambda v: round(v, 4) if v is not None else None)(pair_similarity([r["answer"] for r in turn_results])),
            "seconds_total": round(sum(r["seconds"] for r in turn_results), 1),
            "avg_answer_chars": round(sum(r["answer_chars"] for r in turn_results) / len(turn_results), 1),
        },
    }


# ============================================================
# 主流程
# ============================================================

async def main(group_id: Optional[str], pace_sec: float) -> None:
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    groups = data["groups"]
    if group_id:
        groups = [g for g in groups if g["id"] == group_id]
        if not groups:
            print(f"没有 id 为 {group_id} 的组")
            return

    judge_llm = base.get_judge_llm()
    fallback_llm = base.get_judge_fallback_llm()

    # 先确认服务活着：连不上时错误信息要明确，别让人以为是模型挂了
    try:
        async with httpx.AsyncClient(timeout=10.0, trust_env=False) as probe_client:
            r = await probe_client.get(f"{SERVICE_URL}/health")
            print(f"被测服务 {SERVICE_URL}/health -> {r.status_code}")
    except Exception as e:
        print(f"连不上被测服务 {SERVICE_URL}：{type(e).__name__}. 先跑 .venv/Scripts/python.exe main.py")
        raise SystemExit(1)

    results = []
    async with httpx.AsyncClient(timeout=300.0, trust_env=False) as client:
        for g in groups:
            results.append(await run_group(g, judge_llm, fallback_llm, client))
            if pace_sec > 0:
                await asyncio.sleep(pace_sec)

    # 分组重跑时按 id 合并旧结果，不能把没跑的组冲掉——
    # 一组要跑三分钟，冲掉一次就得全文重跑
    merged: list[dict] = []
    if RESULT_PATH.exists():
        try:
            old = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
            by_id = {g["id"]: g for g in old.get("groups", [])}
        except Exception:
            by_id = {}
        for r in results:
            by_id[r["id"]] = r
        merged = [by_id[g["id"]] for g in data["groups"] if g["id"] in by_id]
    else:
        merged = results
    results = merged

    # ---- 汇总 ----
    print(f"\n{'=' * 66}\n汇总（结果文件内共 {len(results)} 组）\n{'=' * 66}")
    print(f"{'组':<22}{'轮':<4}{'probe':<8}{'一致性':<8}{'重复率峰值':<12}{'平均字数'}")
    all_probe, all_rep = [], []
    for r in results:
        s = r["summary"]
        print(f"{r['id']:<22}{s['turns']:<4}{str(s['probe_avg']):<8}"
              f"{str(r['group_consistency']['score']):<8}{str(s['repetition_max']):<12}{s['avg_answer_chars']}")
        if s["probe_avg"] is not None:
            all_probe.append(s["probe_avg"])
        if s["repetition_max"] is not None:
            all_rep.append(s["repetition_max"])

    print(f"\nprobe 均分: {round(sum(all_probe)/len(all_probe), 2) if all_probe else None}"
          f" | 重复率峰值最大: {max(all_rep) if all_rep else None}")

    payload = {
        "score_scale": data.get("score_scale"),
        "judge_model": getattr(judge_llm, "model_name", ""),
        "groups": results,
        "summary": {
            "group_count": len(results),
            "turn_count": sum(r["summary"]["turns"] for r in results),
            "probe_avg": round(sum(all_probe) / len(all_probe), 2) if all_probe else None,
            "consistency_avg": (
                round(sum(r["group_consistency"]["score"] for r in results
                          if r["group_consistency"]["score"] is not None)
                      / max(1, sum(1 for r in results if r["group_consistency"]["score"] is not None)), 2)
            ),
            "repetition_max": max(all_rep) if all_rep else None,
        },
    }
    RESULT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {RESULT_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="长对话（多轮）评测")
    ap.add_argument("--group", help="只跑指定 id 的组")
    ap.add_argument("--pace-sec", type=float, default=0.0, help="组间等待秒数")
    args = ap.parse_args()
    asyncio.run(main(args.group, args.pace_sec))
