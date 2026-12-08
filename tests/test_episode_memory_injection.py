# -*- coding: utf-8 -*-
"""
test_episode_memory_injection.py — 往事记忆的注入位置契约

锁住三条：
1. episode_memory 有值时，在消息序列里出现在「用户记忆之后、资料之前」
2. 没有往事时不注入（不能出现空系统块）
3. 评测端点与线上 routes 的 state 构造字段一致（都带 episode_memory）
"""

from framework.runtime import build_direct_messages
from src.core.state import AgentState


def _sys_texts(messages):
    return [m[1] for m in messages if m[0] == "system"]


def test_episode_block_sits_between_user_memory_and_context():
    msgs = build_direct_messages(
        "上次聊的考研的事怎么样了？",
        history=[],
        character_role_prompt="你是荣格。",
        context="参考资料正文",
        user_memory="- 用户在准备考研",
        episode_memory="- 用户向荣格透露正在备战考研",
    )
    sys = _sys_texts(msgs)
    idx_user = next(i for i, t in enumerate(sys) if t.startswith("【关于这位用户的长期记忆】"))
    idx_ep = next(i for i, t in enumerate(sys) if t.startswith("【你与这位用户的往事】"))
    idx_ctx = next(i for i, t in enumerate(sys) if "参考资料正文" in t)
    assert idx_user < idx_ep < idx_ctx, (idx_user, idx_ep, idx_ctx)


def test_no_episode_block_when_empty():
    msgs = build_direct_messages(
        "你好",
        history=[],
        character_role_prompt="你是荣格。",
        episode_memory="",
    )
    sys = _sys_texts(msgs)
    assert not any(t.startswith("【你与这位用户的往事】") for t in sys)


def test_agent_state_has_episode_memory_field():
    """AgentState 必须带 episode_memory 字段，routes / eval 的 state 构造才不会漏传"""
    keys = AgentState.__annotations__.keys()
    assert "episode_memory" in keys
    assert "user_memory" in keys
