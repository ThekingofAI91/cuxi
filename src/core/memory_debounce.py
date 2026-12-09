"""
memory_debounce.py — 记忆提取的停顿触发器

为什么不是「每轮回答后立刻提取」：
    2026-12-05 之前，routes 在每轮回答落库后立刻起两个后台任务（用户背景 +
    往来事件）。聊 10 轮 = 20 次额外 LLM 调用，网关每分钟只承受得住 3~6 次，
    这是最容易被忽略的压力来源。

现在的做法：
    每轮回答后只做两件事——把这轮对话攒进缓冲区、把倒计时重置为 5 分钟。
    用户继续聊 → 倒计时被反复重置，提取一直不触发。
    用户停下 5 分钟 → 倒计时到点，把这 5 分钟前攒下的所有轮次一次性交给提取。
    聊 10 轮 = 2 次调用（停顿后一次）。

代价与边界（老大 2026-12-05 确认接受）：
    停顿前聊的几轮不进记忆库，但它们在对话历史里，同一会话内的人物看得到——
    对话历史本身就是短期记忆。唯一漏掉的场景是「5 分钟内开两个会话，
    一个说自己考研、另一个问该不该考」，概率极低。
    服务重启会丢掉未触发的倒计时，暂不处理（重启是低频事件，叠加概率极小）。
"""

from __future__ import annotations

import asyncio
import time
from contextvars import ContextVar
from typing import Awaitable, Callable, Optional

# 停顿多久算「这次聊完了」。5 分钟：用户去倒杯水、想一下再回来，都不会触发；
# 真正结束对话的人，一般不会在 5 分钟内回来。
DEBOUNCE_SECONDS = 300.0
_generation = ContextVar("memory_generation", default=None)

# 提取函数签名：(user_key, character_id, character_name, turns) -> None
# turns 是 [(query, answer), ...]，按时间顺序
ExtractFn = Callable[[str, str, str, list[tuple[str, str]]], Awaitable[None]]


class _Pending:
    """一个 (用户, 人物) 维度上等待提取的对话"""

    __slots__ = ("turns", "character_name", "timer", "generation")

    def __init__(self, character_name: str):
        self.turns: list[tuple[str, str]] = []
        self.character_name = character_name
        self.timer: Optional[asyncio.Task] = None
        self.generation: int | None = None


class MemoryDebouncer:
    """按 (user_key, character_id) 管理停顿倒计时。

    线程模型：所有方法只应在事件循环线程调用（routes 的 async 路径满足）。
    """

    def __init__(self, extract_fn: ExtractFn, delay: float = DEBOUNCE_SECONDS):
        self._extract_fn = extract_fn
        self._delay = delay
        self._pending: dict[tuple[str, str], _Pending] = {}
        self._tasks: dict[asyncio.Task, str] = {}

    def cancel_user(self, user_key: str) -> None:
        for key in list(self._pending):
            if key[0] == user_key:
                pending = self._pending.pop(key)
                if pending.timer:
                    pending.timer.cancel()
        for task, owner in list(self._tasks.items()):
            if owner == user_key:
                task.cancel()

    def schedule(
        self,
        user_key: str,
        character_id: str,
        character_name: str,
        query: str,
        answer: str,
        *, generation: int | None = None,
    ) -> None:
        """一轮回答落库后调用：攒轮次、重置倒计时。"""
        if not user_key or not character_id:
            return
        key = (user_key, character_id)
        p = self._pending.get(key)
        if p is not None and p.generation != generation:
            if p.timer:
                p.timer.cancel()
            p = None
        if p is None:
            p = _Pending(character_name)
            p.generation = generation
            self._pending[key] = p
        p.character_name = character_name or p.character_name
        p.turns.append((query, answer))
        if p.timer is not None and not p.timer.done():
            p.timer.cancel()
        p.timer = asyncio.create_task(self._countdown(key))

    def flush(self, user_key: str, character_id: str) -> None:
        """立刻触发提取（不走倒计时）。测试或需要立即落库时用。"""
        key = (user_key, character_id)
        p = self._pending.get(key)
        if p is not None and p.timer is not None and not p.timer.done():
            p.timer.cancel()
        self._fire(key)

    def pending_turns(self, user_key: str, character_id: str) -> int:
        """当前攒着几轮还没提取（测试 / 诊断用）"""
        p = self._pending.get((user_key, character_id))
        return len(p.turns) if p else 0

    async def _countdown(self, key: tuple[str, str]) -> None:
        try:
            await asyncio.sleep(self._delay)
        except asyncio.CancelledError:
            return
        self._fire(key)

    def _fire(self, key: tuple[str, str]) -> None:
        p = self._pending.pop(key, None)
        if p is None or not p.turns:
            return
        turns = list(p.turns)
        user_key, character_id = key
        name = p.character_name
        token = _generation.set(p.generation)
        try:
            t = asyncio.create_task(self._safe_extract(user_key, character_id, name, turns))
        finally:
            _generation.reset(token)
        self._tasks[t] = user_key
        t.add_done_callback(self._tasks.pop)

    async def _safe_extract(
        self, user_key: str, character_id: str, character_name: str,
        turns: list[tuple[str, str]],
    ) -> None:
        try:
            await self._extract_fn(user_key, character_id, character_name, turns)
        except Exception as e:
            print(f"[MemoryDebounce] 停顿提取失败（忽略）: {e}")


# ============================================================
# 全局单例 + 真实的提取函数
# ============================================================

_debouncer: Optional[MemoryDebouncer] = None


def get_debouncer() -> MemoryDebouncer:
    global _debouncer
    if _debouncer is None:
        _debouncer = MemoryDebouncer(_extract_batch)
    return _debouncer


async def _extract_batch(
    user_key: str, character_id: str, character_name: str,
    turns: list[tuple[str, str]],
) -> None:
    """把攒下的多轮一次性交给两套提取。

    用户背景提取和往来事件提取共用同一批对话。两份提示词各自只盯一件事，
    所以仍然分两次调用（合并成一次会漏掉其中一类，实测过）。
    turns 直接传给提取函数，由它们按「第N轮 / 用户：… / 人物：…」拼成对话记录。
    """
    from src.core.memory import extract_and_store, extract_and_store_episode

    generation = _generation.get()
    await extract_and_store(user_key, "", "", turns=turns, generation=generation)
    await extract_and_store_episode(
        user_key, character_id, character_name, "", "", turns=turns, generation=generation
    )
