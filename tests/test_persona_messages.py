"""酒馆式分条装配（build_persona_messages）的契约测试。

一对一与圆桌从此分两套装配：一对一走分条 + 示例消息，圆桌维持单条 system。
这些测试钉住分条装配的顺序契约——顺序错了人设就会漂。
"""

import pytest

from scenes.persona_chat.prompt_builder import (
    build_persona_messages,
    parse_mes_example,
)
from scenes.persona_chat.skill_loader import load_persona


class _FakeChar:
    """模拟内置角色：resolve_persona_sections 只读 id / is_custom。"""

    id = "jung"
    name = "卡尔·荣格"
    zone = "education"
    is_custom = False


EXAMPLES = (
    "{{user}}: 你好\n"
    "{{char}}: 请坐。\n"
    "{{user}}: 我梦到一扇门\n"
    "{{char}}: *他搁下笔* 讲讲它。"
)


def test_parse_mes_example_pairs():
    turns = parse_mes_example(EXAMPLES)
    assert turns == [
        ("user", "你好"),
        ("assistant", "请坐。"),
        ("user", "我梦到一扇门"),
        ("assistant", "*他搁下笔* 讲讲它。"),
    ]


def test_parse_mes_example_multiline_and_empty():
    text = "{{user}}: 一\n 二行\n{{char}}:\n{{user}}: 三"
    turns = parse_mes_example(text)
    # {{char}}: 后面没有正文：该轮被丢弃，不产出空消息
    assert turns == [("user", "一\n二行"), ("user", "三")]
    assert parse_mes_example("") == []
    assert parse_mes_example("没有标记的纯文本") == []


def test_persona_messages_order():
    sections = load_persona("jung")
    assert sections is not None and sections.mes_example, "jung 技能包应有示例对话"

    messages = build_persona_messages(_FakeChar(), query="阴影是什么", has_history=False)
    roles = [r for r, _ in messages]

    # 头两条 system：主任务、身份块（世界书命中"阴影"，中间会插入词条 system）
    assert messages[0][0] == "system" and "荣格" in messages[0][1]
    assert "知识截止" in messages[1][1]
    assert any("核心概念词条" in t for _, t in messages[:3])
    # 示例分隔条是 system，其后示例交替 user/assistant
    divider_idx = next(
        i for i, (_, t) in enumerate(messages) if "平时说话的样子" in t
    )
    pair = messages[divider_idx + 1 : divider_idx + 3]
    assert pair[0][0] == "user" and pair[1][0] == "assistant"

    # has_history=False：没有真实对话分隔条
    assert all("真实的对话记录" not in t for _, t in messages)


def test_persona_messages_history_divider_and_lorebook():
    sections = load_persona("jung")
    scan = "我想理解阴影和自性化"
    messages = build_persona_messages(
        _FakeChar(), query=scan, scan_text=scan, has_history=True
    )
    assert messages[-1][0] == "system" and "真实的对话记录" in messages[-1][1]
    # 世界书命中后应有一条词条 system
    assert any("核心概念词条" in t for r, t in messages if r == "system")


def test_build_direct_messages_with_persona_messages():
    from framework.runtime import build_direct_messages

    persona = [
        ("system", "主任务"),
        ("system", "身份"),
        ("user", "示例问"),
        ("assistant", "示例答"),
    ]
    messages = build_direct_messages(
        "你好",
        history=[("早前问题", "早前回答")],
        character_role_prompt="单条system",
        context="资料",
        post_history_directive="后历史",
        user_memory="记忆",
        episode_memory="往事",
        persona_messages=persona,
    )
    roles = [r for r, _ in messages]
    # persona 在最前，兜底 system 不出现
    assert roles[:4] == ["system", "system", "user", "assistant"]
    assert "单条system" not in [t for _, t in messages]
    # 记忆 → 往事 → 资料 → 历史 → 后历史 → 提问
    # 记忆/往事会被 format_*_directive 包一层头，按内容包含断言
    def _find(sub: str) -> int:
        return next(i for i, (_, t) in enumerate(messages) if sub in t)

    i_mem = _find("记忆")
    i_epi = _find("往事")
    i_ctx = _find("资料")
    i_hist = _find("早前回答")
    i_post = _find("后历史")
    assert i_mem < i_epi < i_ctx < i_hist < i_post
    assert messages[-1] == ("user", "你好")


def test_build_direct_messages_without_persona_keeps_legacy():
    from framework.runtime import build_direct_messages

    messages = build_direct_messages(
        "问题", character_role_prompt="旧装配"
    )
    assert messages[0] == ("system", "旧装配")
    assert messages[-1] == ("user", "问题")


def test_optional_prompt_sections_yield_to_real_history():
    from framework.prompt_budget import PromptBudget
    from framework.runtime import build_direct_prompt
    from scenes.persona_chat.prompt_builder import LOREBOOK_HEADER, PERSONA_EXAMPLE_DIVIDER

    persona = [
        ("system", "主任务"),
        ("system", "身份"),
        ("system", f"{LOREBOOK_HEADER}\n" + "超长词条" * 300),
        ("system", PERSONA_EXAMPLE_DIVIDER),
        ("user", "过长的示例问题"),
        ("assistant", "示例回答" * 300),
        ("user", "短示例问题"),
        ("assistant", "短示例回答"),
    ]
    query = "当前提问"
    history = [(f"以前的问题{i}", f"以前的回答{i}") for i in range(7)]
    prompt = build_direct_prompt(
        query, history=history, persona_messages=persona, user_memory="超长记忆" * 300,
        budget=PromptBudget(context_tokens=1_100, reply_tokens=100),
    )
    sections = dict(prompt.sections)
    assert sections["history"][1:] == [
        message for question, answer in history
        for message in (("user", question), ("assistant", answer))
    ]
    assert sections["examples"] == [persona[3], *persona[-2:]]
    assert not sections["lorebook"] and not sections["user_memory"]
    assert prompt.messages[-1] == ("user", query)


def test_agent_state_has_persona_messages():
    from src.core.state import AgentState

    assert "persona_messages" in AgentState.__annotations__
