# -*- coding: utf-8 -*-
"""
test_memory_debounce.py — 记忆提取的停顿触发器

锁住四条契约：
1. 连续对话（间隔 < 停顿阈值）不触发提取，只攒轮次
2. 停顿到点后一次性触发，拿到的是全部攒下的轮次
3. 中途再发消息会重置倒计时（从最后一次回答重新计时）
4. 不同 (用户, 人物) 互不干扰
"""

import asyncio

import pytest

from src.core.memory_debounce import MemoryDebouncer


class _Recorder:
    """记录每次提取拿到的参数"""

    def __init__(self):
        self.calls: list[tuple[str, str, str, list]] = []

    async def __call__(self, user_key, character_id, character_name, turns):
        self.calls.append((user_key, character_id, character_name, list(turns)))


async def _wait_seconds(sec: float):
    await asyncio.sleep(sec)


@pytest.fixture
def rec():
    return _Recorder()


def test_consecutive_turns_do_not_fire(rec):
    """3 轮连续对话，间隔 0.05 秒（远小于 0.3 秒阈值）→ 不触发"""
    async def run():
        d = MemoryDebouncer(rec, delay=0.3)
        d.schedule("u:1", "jung", "荣格", "我在考研", "说说看")
        await _wait_seconds(0.05)
        d.schedule("u:1", "jung", "荣格", "该不该考", "先说说你最怕什么")
        await _wait_seconds(0.05)
        d.schedule("u:1", "jung", "荣格", "我怕考不上", "怕是正常的")
        await _wait_seconds(0.1)
        assert rec.calls == [], "连续对话期间不应触发提取"
        assert d.pending_turns("u:1", "jung") == 3

    asyncio.run(run())


def test_pause_fires_once_with_all_turns(rec):
    """停顿到点 → 触发一次，拿到全部 3 轮"""
    async def run():
        d = MemoryDebouncer(rec, delay=0.2)
        d.schedule("u:1", "jung", "荣格", "我在考研", "说说看")
        d.schedule("u:1", "jung", "荣格", "该不该考", "先说说你最怕什么")
        d.schedule("u:1", "jung", "荣格", "我怕考不上", "怕是正常的")
        await _wait_seconds(0.35)
        assert len(rec.calls) == 1
        _uk, _cid, _name, turns = rec.calls[0]
        assert len(turns) == 3
        assert turns[0] == ("我在考研", "说说看")
        assert turns[2] == ("我怕考不上", "怕是正常的")
        # 触发后缓冲区清空
        assert d.pending_turns("u:1", "jung") == 0

    asyncio.run(run())


def test_new_message_resets_timer(rec):
    """0.25 秒时又发一条 → 倒计时重置，0.3 秒的旧倒计时作废"""
    async def run():
        d = MemoryDebouncer(rec, delay=0.3)
        d.schedule("u:1", "jung", "荣格", "第一轮", "答一")
        await _wait_seconds(0.25)
        d.schedule("u:1", "jung", "荣格", "第二轮", "答二")
        # 此时距第一轮 0.25 秒，距第二轮 0 秒。若倒计时没重置，
        # 0.05 秒后（距第一轮 0.3 秒）就会触发；重置后要等到 0.55 秒。
        await _wait_seconds(0.1)
        assert rec.calls == [], "新消息应重置倒计时，此时不应触发"
        await _wait_seconds(0.3)
        assert len(rec.calls) == 1
        assert len(rec.calls[0][3]) == 2

    asyncio.run(run())


def test_different_user_character_pairs_are_independent(rec):
    """两个 (用户, 人物) 组合各自计时，互不干扰"""
    async def run():
        d = MemoryDebouncer(rec, delay=0.2)
        d.schedule("u:1", "jung", "荣格", "问题A", "答A")
        d.schedule("u:1", "adler", "阿德勒", "问题B", "答B")
        await _wait_seconds(0.35)
        assert len(rec.calls) == 2
        keys = {(c[0], c[1]) for c in rec.calls}
        assert keys == {("u:1", "jung"), ("u:1", "adler")}

    asyncio.run(run())


def test_flush_bypasses_timer(rec):
    """flush 立刻触发，不等倒计时"""
    async def run():
        d = MemoryDebouncer(rec, delay=10.0)
        d.schedule("u:1", "jung", "荣格", "问题", "答")
        d.flush("u:1", "jung")
        await _wait_seconds(0.05)
        assert len(rec.calls) == 1

    asyncio.run(run())
