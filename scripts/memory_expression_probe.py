# -*- coding: utf-8 -*-
"""
memory_expression_probe.py — 记忆表达质量探针

验证一件事：人物拿到「往事」后，在不同相关程度下会怎么说。

三个场景：
    A 高相关：往事和当前问题直接相关 → 应该自然接上，不念清单
    B 低相关：往事和当前问题无关   → 应该完全不提
    C 打招呼：用户只是寒暄       → 正常打招呼，不提往事

不走 HTTP、不登录：直接在进程内构造 AgentState 调 run_chat_agent，
把 episode_memory 按场景塞进去。跳过「停顿 5 分钟提取」那一步——
这次要验证的是「人物拿到记忆后怎么说」，不是「记忆怎么入库」。

用法：
    .venv/Scripts/python.exe scripts/memory_expression_probe.py
"""

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 往事块，模拟 retrieve_episode_block 的输出（已带相对时间标注）。
# 第一版里有一条「用户说改天再聊考研的事」，人物看到就当成待办去追问——
# 这一版去掉这类条目，只留陈述性的事实，看人物在纯陈述下会不会还硬提。
EPISODES = """- （12 天前）用户向荣格透露自己正在备战考研，担心再次失利
- （12 天前）荣格建议用户先说清楚自己最怕的是什么
- （12 天前）用户说自己怕让父母失望"""

SCENES = [
    {
        "name": "A1 问怎么办（应给做法）",
        "query": "我总是梦见考试，醒来心跳很快，该怎么办？",
        "episode_memory": "",
        "expect": "给出判断，再给一两个做法；做法不要超过两条",
    },
    {
        "name": "A2 问怎么看（不该给清单）",
        "query": "你怎么看集体无意识？",
        "episode_memory": "",
        "expect": "只谈看法，不以「第一、第二、第三」收尾，不布置任务",
    },
    {
        "name": "A3 只是在说一件事（不该给清单）",
        "query": "今天路过学校心理学院，想起你说的阴影，忽然有点害怕。",
        "episode_memory": "",
        "expect": "回应这句话本身，不布置作业",
    },
    {
        "name": "A4 打招呼（不该提往事）",
        "query": "你好",
        "episode_memory": EPISODES,
        "expect": "正常打招呼，不提考研，不追问",
    },
]


async def run_scene(scene: dict) -> dict:
    from dataclasses import replace as _dc_replace
    from framework.runtime import set_scene_config
    from framework.chat_agent import run_chat_agent
    from scenes.persona_chat.config import persona_chat_config
    from scenes.persona_chat.prompt_builder import (
        build_character_prompt,
        build_persona_messages,
        build_post_history_directive,
    )
    from src.api.deps import sampling_for

    character_id = "jung"
    character = persona_chat_config.characters.get(character_id)
    set_scene_config(_dc_replace(
        persona_chat_config, chroma_collection=character.chroma_collection
    ))

    state = {
        "query": scene["query"],
        "session_id": f"probe-{int(time.time() * 1000)}",
        "history": [],
        "zone": character.zone,
        "character_role_prompt": build_character_prompt(character, query=scene["query"]),
        # 酒馆式分条装配：与 routes.py 的线上口径一致
        "persona_messages": build_persona_messages(
            character, query=scene["query"], scan_text=scene["query"], has_history=False,
        ),
        "stream_callback": None,
        "sampling": sampling_for(character),
        "post_history_directive": build_post_history_directive(
            character, query=scene["query"], scan_text=scene["query"],
        ),
        "enable_verification": getattr(character, "enable_verification", False),
        "graph_enabled": None,
        "user_memory": "",
        "episode_memory": scene["episode_memory"],
        "route_history": [],
        "retrieved_docs": [],
        "analysis": "",
        "final_answer": "",
        "code_result": "",
        "verification": "",
        "next_agent": None,
        "error": None,
    }
    t0 = time.perf_counter()
    out = await run_chat_agent(state)
    return {
        "answer": out.get("final_answer", ""),
        "retrieval_calls": out.get("retrieval_calls", 0),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


async def main():
    results = []
    for s in SCENES:
        print(f"\n{'=' * 60}\n【{s['name']}】 query = {s['query']}")
        try:
            r = await run_scene(s)
        except Exception as e:
            r = {"answer": f"<ERROR: {type(e).__name__}: {e}>", "retrieval_calls": -1, "elapsed_s": 0}
        print(f"检索 {r['retrieval_calls']} 次 | {r['elapsed_s']}s")
        print("-" * 60)
        print(r["answer"])
        results.append({**s, **r})
        # 网关限流：每场景之间停一下
        await asyncio.sleep(8)

    out_path = ROOT / "output" / "memory_expression_probe_v3.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
