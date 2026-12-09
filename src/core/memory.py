"""
memory.py — 跨会话记忆模块（两张表，两种记的东西）

第一张 memories（2026-11 加）：记住"这个人"——背景（备考/职业/所在阶段）、
偏好（喜欢简洁还是深入）、持续关注的主题。它跟人物无关，跟谁聊都带在身上。

第二张 episodes（2026-11-30 加）：记住"你和他之间发生过什么"——用户向这位人物
说过自己的什么事、人物给过什么判断或承诺、两人聊过什么没聊完。它必须按人物隔离：
用户跟荣格聊过的私事，不该被峰哥说出来。所以这张表多一个 character_id 字段，
写入与召回都强制按（用户, 人物）过滤。

两张表共用的规则：
- 仅对登录用户启用（user_key = "u:<账号id>"）；匿名用户无跨会话身份，不建记忆。
- 只存提炼后的事实条目（≤60 字/条），绝不存对话原文。
- 账号注销时全量删除（routes.auth_delete_account 调 delete_user，两张表一起清）。
- 提取在回答返回后异步执行（与摘要压缩同一模式），不占用户等待时间。
- 去重靠 embedding 近似（同用户同人物下余弦 ≥ 0.85 视为同一件事 → 更新而非新增）。

存储：同步 sqlite3 + WAL + 全局锁（与 session_store 同风格，demo 规模足够）。
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.core.config import settings

_EXTRACT_PROMPT = """你在为一名人对话应用维护「用户长期记忆」。根据这轮对话，判断是否出现了值得长期记住的**用户侧信息**。

规则：
- 只记用户本人的信息：背景（备考/职业/所处阶段）、目标、偏好（喜欢简洁还是深入、怎么称呼）、持续关注的主题
- 忽略：寒暄、知识概念本身（那是知识库的事）、回答的内容、一次性上下文（"刚才那个词"）
- 每条 ≤ 40 字，一句一个事实；不确定的不记，不要过度推断
- kind 取值：profile = 稳定背景/偏好（长期适用）；topic = 用户正在关注的主题
- 已有记忆里已经有的不要重复输出；如果情况变化了（如"考研"改成"二战"），输出新表述
- 没有值得记的就返回空列表

已有记忆：
{existing}

对话记录：
{dialogue}

输出严格 JSON（不要输出 JSON 以外的任何文字）：
{{"memories": [{{"kind": "profile", "text": "……"}}]}}"""

# 往来事件提取：只记「用户和这位人物之间发生过的事」，不记知识内容。
# 和上面的用户背景提取分开跑：两份提示词各自只盯一件事，比一份提示词
# 同时要两类输出稳得多（实测单提示词多目标时模型会漏掉第二类）。
_EPISODE_PROMPT = """你在为一名人对话应用维护「用户与这位人物之间的往来记忆」。根据这轮对话，判断是否发生了值得长期记住的**两人之间的事**。

只记这几类：
- 用户向这位人物透露的自己的事（处境、困扰、正在经历什么、做过的决定）
- 这位人物给过的判断、建议、承诺、约定（"下次你再来我们接着聊""我建议你先……"）
- 两人聊到一半没聊完、用户说改天再谈的话题
- 用户对这位人物态度的变化（从不信到认同、从敬畏到亲近）

不记：
- 寒暄、附和、道谢
- 知识内容本身（概念解释、著作内容——那是资料库的事，不是两人之间的事）
- 回答里对用户的称呼、语气
- 一次性上下文（"刚才那个词"）

要求：
- 每条 ≤ 60 字，一句话说清「谁对谁做了什么」，主语用"用户"或"{character}"
- 不确定的、需要推断才能成立的，不记
- 已有记忆里已经有的不要重复输出；事情有进展（如"备考"变成"已考完"），输出新表述
- 没有值得记的就返回空列表

已有往来记忆：
{existing}

对话记录：
{dialogue}

输出严格 JSON（不要输出 JSON 以外的任何文字）：
{{"episodes": [{{"text": "……"}}]}}"""

_PROFILE_CAP = 8     # profile 条数上限（超出淘汰最旧的）
_TOPIC_CAP = 40      # topic 条数上限
_TOPICAL_TOP_K = 3   # 每次注入的主题记忆条数上限
_TOPICAL_MIN_SIM = 0.55
_EPISODE_CAP = 60    # 每位用户对每位人物的往来事件条数上限
_EPISODE_TOP_K = 3   # 每次注入的往来事件条数上限
_EPISODE_MIN_SIM = 0.55
_REPLACE_SIM = 0.85  # 同 kind 近似视为同一条 → 更新

# 提取任务引用集：防止后台任务被 GC（事件循环只持弱引用）
_bg_extract_tasks: set = set()


def _embed_texts(texts: list[str]) -> np.ndarray:
    """向量化（独立小函数便于测试替换）"""
    from src.retrieval.embedder import get_embedder
    vecs = get_embedder().embed_documents(texts)
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _get_extract_llm():
    """记忆提取用 LLM（独立小函数便于测试替换，避免测试打到真实 API）"""
    from src.core.llm import get_chat_llm
    return get_chat_llm(temperature=0.1, max_tokens=400)


class MemoryStore:
    """用户长期记忆存储（同步 sqlite3 + WAL + 全局锁）"""

    def __init__(self, db_path: str):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_key TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    vec BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_key)")
            # 往来事件表：比 memories 多一个 character_id，写入与召回都按（用户, 人物）过滤
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_key TEXT NOT NULL,
                    character_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    vec BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ep_user_char ON episodes(user_key, character_id)"
            )
            self._conn.execute("""CREATE TABLE IF NOT EXISTS memory_preferences (
                user_key TEXT PRIMARY KEY, enabled INTEGER NOT NULL, generation INTEGER NOT NULL
            )""")
            self._conn.commit()

    def preference(self, user_key: str) -> tuple[bool, int]:
        with self._lock:
            row = self._conn.execute(
                "SELECT enabled, generation FROM memory_preferences WHERE user_key=?", (user_key,),
            ).fetchone()
        return (bool(row["enabled"]), row["generation"]) if row else (False, 0)

    def set_preference(self, user_key: str, enabled: bool, *, erase: bool = False) -> None:
        with self._lock, self._conn:
            self._conn.execute("""
                INSERT INTO memory_preferences VALUES (?, ?, 1)
                ON CONFLICT(user_key) DO UPDATE SET enabled=excluded.enabled, generation=generation+1
            """, (user_key, enabled))
            if erase:
                self._conn.execute("DELETE FROM memories WHERE user_key=?", (user_key,))
                self._conn.execute("DELETE FROM episodes WHERE user_key=?", (user_key,))

    def visible_items(self, user_key: str) -> dict:
        with self._lock:
            memories = self._conn.execute(
                "SELECT id, kind, text, updated_at FROM memories WHERE user_key=? ORDER BY updated_at DESC", (user_key,),
            ).fetchall()
            episodes = self._conn.execute(
                "SELECT id, character_id, text, updated_at FROM episodes WHERE user_key=? ORDER BY updated_at DESC", (user_key,),
            ).fetchall()
        return {"memories": [dict(row) for row in memories], "episodes": [dict(row) for row in episodes]}

    def all_for_user(self, user_key: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, kind, text, vec, updated_at FROM memories WHERE user_key = ?",
                (user_key,),
            ).fetchall()
        return [
            {
                "id": r["id"], "kind": r["kind"], "text": r["text"],
                "vec": np.frombuffer(r["vec"], dtype=np.float32),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def insert(self, user_key: str, kind: str, text: str, vec: np.ndarray) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO memories (user_key, kind, text, vec, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_key, kind, text, vec.astype(np.float32).tobytes(), now, now),
            )
            self._conn.commit()

    def update_text(self, mem_id: int, text: str, vec: np.ndarray) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE memories SET text = ?, vec = ?, updated_at = ? WHERE id = ?",
                (text, vec.astype(np.float32).tobytes(), time.time(), mem_id),
            )
            self._conn.commit()

    def delete(self, mem_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
            self._conn.commit()

    def trim(self, user_key: str, kind: str, cap: int) -> None:
        """按 kind 限条数，超出淘汰最旧的"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM memories WHERE user_key = ? AND kind = ? "
                "ORDER BY updated_at DESC, id DESC LIMIT -1 OFFSET ?",
                (user_key, kind, cap),
            ).fetchall()
            for r in rows:
                self._conn.execute("DELETE FROM memories WHERE id = ?", (r["id"],))
            self._conn.commit()

    def delete_user(self, user_key: str) -> int:
        with self._lock:
            n_mem = self._conn.execute(
                "DELETE FROM memories WHERE user_key = ?", (user_key,)
            ).rowcount
            n_ep = self._conn.execute(
                "DELETE FROM episodes WHERE user_key = ?", (user_key,)
            ).rowcount
            self._conn.commit()
            return n_mem + n_ep

    # ---- 往来事件（用户 × 人物）----

    def all_episodes(self, user_key: str, character_id: str) -> list[dict]:
        """取某用户对某人物的全部往来事件"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text, vec, updated_at FROM episodes "
                "WHERE user_key = ? AND character_id = ?",
                (user_key, character_id),
            ).fetchall()
        return [
            {
                "id": r["id"], "text": r["text"],
                "vec": np.frombuffer(r["vec"], dtype=np.float32),
                "updated_at": r["updated_at"],
            }
            for r in rows
        ]

    def insert_episode(
        self, user_key: str, character_id: str, text: str, vec: np.ndarray
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO episodes (user_key, character_id, text, vec, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_key, character_id, text, vec.astype(np.float32).tobytes(), now, now),
            )
            self._conn.commit()

    def update_episode(self, ep_id: int, text: str, vec: np.ndarray) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE episodes SET text = ?, vec = ?, updated_at = ? WHERE id = ?",
                (text, vec.astype(np.float32).tobytes(), time.time(), ep_id),
            )
            self._conn.commit()

    def trim_episodes(self, user_key: str, character_id: str, cap: int) -> None:
        """按（用户, 人物）限条数，超出淘汰最旧的"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM episodes WHERE user_key = ? AND character_id = ? "
                "ORDER BY updated_at DESC, id DESC LIMIT -1 OFFSET ?",
                (user_key, character_id, cap),
            ).fetchall()
            for r in rows:
                self._conn.execute("DELETE FROM episodes WHERE id = ?", (r["id"],))
            self._conn.commit()


_store: Optional[MemoryStore] = None
_store_lock = threading.Lock()


def get_memory_store() -> MemoryStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = MemoryStore(settings.memory_db_path)
    return _store


# ============================================================
# 提取（回答返回后异步执行）
# ============================================================

def _extract_sync_parse(content: str) -> list[dict]:
    """解析判官…不对，解析提取结果；失败返回空列表"""
    from src.core.llm_json import extract_json
    try:
        obj = extract_json(content)
        items = obj.get("memories") if isinstance(obj, dict) else None
        if not isinstance(items, list):
            return []
        out = []
        for it in items:
            if not isinstance(it, dict):
                continue
            text = str(it.get("text", "")).strip()
            kind = str(it.get("kind", "topic")).strip()
            if text and kind in ("profile", "topic") and len(text) <= 60:
                out.append({"kind": kind, "text": text})
        return out
    except Exception:
        return []


def _format_dialogue(
    character_name: str,
    turns: list[tuple[str, str]] | None,
    query: str,
    answer: str,
) -> str:
    """把单轮或多轮对话拼成提取模型看的「对话记录」。

    单轮（turns 为空）：沿用旧的「用户：… / 回答：…」两行格式。
    多轮：每轮带序号，让模型看清轮次边界——10 轮塞进一个字段不标序号，
    模型分不清哪句是用户说的、哪句是人物说的。
    """
    if not turns:
        return f"用户：{query}\n回答：{answer or ''}"
    return "\n\n".join(
        f"第{i}轮\n用户：{q}\n{character_name}：{a}" for i, (q, a) in enumerate(turns, 1)
    )


async def extract_and_store(
    user_key: str, query: str, answer: str,
    turns: list[tuple[str, str]] | None = None, *, generation: int | None = None,
) -> None:
    """从一轮或多轮对话中提取用户侧事实并合并进记忆库（不抛异常，后台任务）"""
    if not getattr(settings, "memory_enabled", True) or not user_key:
        return
    try:
        store = get_memory_store()
        if generation is not None and store.preference(user_key) != (True, generation):
            return
        existing = store.all_for_user(user_key)
        existing_text = "\n".join(
            f"{i}. [{m['kind']}] {m['text']}" for i, m in enumerate(existing, 1)
        ) or "（暂无）"

        dialogue = _format_dialogue("", turns, query, answer)
        from src.core.llm import ainvoke_nonempty
        resp = await ainvoke_nonempty(_get_extract_llm(), [("user", _EXTRACT_PROMPT.format(
            existing=existing_text,
            dialogue=dialogue[:3000],
        ))])
        items = _extract_sync_parse(getattr(resp, "content", "") or "")
        if not items or (generation is not None and store.preference(user_key) != (True, generation)):
            return

        # 合并：与已有同 kind 条目近似（余弦 ≥ 0.85）→ 更新该条；否则新增
        merge_items(existing, items, store, user_key)
    except Exception as e:
        print(f"[Memory] 记忆提取失败（忽略）: {e}")


def merge_items(existing: list[dict], items: list[dict], store: MemoryStore, user_key: str) -> None:
    """新条目合并进库：近似去重（更新）或新增；随后按 kind 限条数"""
    new_texts = [it["text"] for it in items]
    new_vecs = _embed_texts(new_texts)
    for it, vec in zip(items, new_vecs):
        pool = [m for m in existing if m["kind"] == it["kind"]]
        best, best_sim = None, 0.0
        for m in pool:
            sim = float(np.dot(vec, m["vec"]))
            if sim > best_sim:
                best, best_sim = m, sim
        if best is not None and best_sim >= _REPLACE_SIM:
            if best["text"] != it["text"]:
                store.update_text(best["id"], it["text"], vec)
                best["text"], best["vec"], best["updated_at"] = it["text"], vec, time.time()
        else:
            store.insert(user_key, it["kind"], it["text"], vec)
            existing.append({"id": None, "kind": it["kind"], "text": it["text"],
                             "vec": vec, "updated_at": time.time()})
    store.trim(user_key, "profile", _PROFILE_CAP)
    store.trim(user_key, "topic", _TOPIC_CAP)


# ============================================================
# 检索与注入
# ============================================================

async def retrieve_memory_block(user_key: str, query: str) -> str:
    """取回与当前问题相关的记忆并渲染成提示词块；无记忆返回空串"""
    if not getattr(settings, "memory_enabled", True) or not user_key:
        return ""
    try:
        store = get_memory_store()
        all_items = await asyncio.to_thread(store.all_for_user, user_key)
        if not all_items:
            return ""
        qvec = _embed_texts([query])[0]

        profiles = sorted(
            (m for m in all_items if m["kind"] == "profile"),
            key=lambda m: m["updated_at"], reverse=True,
        )[:5]
        topics = [m for m in all_items if m["kind"] == "topic"]
        scored = sorted(
            ((float(np.dot(qvec, m["vec"])), m) for m in topics),
            key=lambda t: t[0], reverse=True,
        )
        topical = [m for sim, m in scored[:_TOPICAL_TOP_K] if sim >= _TOPICAL_MIN_SIM]

        seen, lines = set(), []
        for m in (profiles + topical):
            if m["text"] in seen:
                continue
            seen.add(m["text"])
            lines.append(f"- {m['text']}")
        return "\n".join(lines)
    except Exception as e:
        print(f"[Memory] 记忆检索失败（忽略）: {e}")
        return ""


def format_memory_directive(block: str) -> str:
    """渲染为系统提示词块"""
    return (
        "【关于这位用户的长期记忆】回答可以自然贴合这些背景（如对方所处的阶段、偏好），"
        "但绝不要罗列条目、也不要说「我记得你说过」——把记忆当成你自己对这位朋友的了解，"
        "自然带出即可。与当前问题无关就忽略。\n" + block
    )


# ============================================================
# 往来事件（用户 × 人物）：提取 / 合并 / 召回 / 注入
# ============================================================

def _parse_episodes(content: str) -> list[str]:
    """解析往来事件提取结果；失败返回空列表"""
    from src.core.llm_json import extract_json
    try:
        obj = extract_json(content)
        items = obj.get("episodes") if isinstance(obj, dict) else None
        if not isinstance(items, list):
            return []
        out = []
        for it in items:
            text = ""
            if isinstance(it, dict):
                text = str(it.get("text", "")).strip()
            elif isinstance(it, str):
                text = it.strip()
            if text and len(text) <= 80:
                out.append(text)
        return out
    except Exception:
        return []


async def extract_and_store_episode(
    user_key: str, character_id: str, character_name: str, query: str, answer: str,
    turns: list[tuple[str, str]] | None = None, *, generation: int | None = None,
) -> None:
    """从一轮或多轮对话中提取「两人之间发生的事」并合并进往来记忆（不抛异常，后台任务）"""
    if not getattr(settings, "memory_enabled", True) or not user_key or not character_id:
        return
    try:
        store = get_memory_store()
        if generation is not None and store.preference(user_key) != (True, generation):
            return
        existing = store.all_episodes(user_key, character_id)
        existing_text = "\n".join(
            f"{i}. {m['text']}" for i, m in enumerate(existing, 1)
        ) or "（暂无）"

        dialogue = _format_dialogue(character_name or "这位人物", turns, query, answer)
        from src.core.llm import ainvoke_nonempty
        resp = await ainvoke_nonempty(_get_extract_llm(), [("user", _EPISODE_PROMPT.format(
            character=character_name or "这位人物",
            existing=existing_text,
            dialogue=dialogue[:3000],
        ))])
        items = _parse_episodes(getattr(resp, "content", "") or "")
        if not items or (generation is not None and store.preference(user_key) != (True, generation)):
            return
        merge_episodes(existing, items, store, user_key, character_id)
    except Exception as e:
        print(f"[Memory] 往来记忆提取失败（忽略）: {e}")


def merge_episodes(
    existing: list[dict],
    items: list[str],
    store: MemoryStore,
    user_key: str,
    character_id: str,
) -> None:
    """新事件合并进库：近似去重（更新）或新增；随后按（用户, 人物）限条数"""
    if not items:
        return
    vecs = _embed_texts(items)
    for text, vec in zip(items, vecs):
        best, best_sim = None, 0.0
        for m in existing:
            sim = float(np.dot(vec, m["vec"]))
            if sim > best_sim:
                best, best_sim = m, sim
        if best is not None and best_sim >= _REPLACE_SIM:
            if best["text"] != text:
                store.update_episode(best["id"], text, vec)
                best["text"], best["vec"], best["updated_at"] = text, vec, time.time()
        else:
            store.insert_episode(user_key, character_id, text, vec)
            existing.append({"id": None, "text": text, "vec": vec, "updated_at": time.time()})
    store.trim_episodes(user_key, character_id, _EPISODE_CAP)


def _relative_days(then_ts: float, now_ts: float | None = None) -> str:
    """把一条往事的时间戳换算成「今天 / 昨天 / N 天前 / N 个月前」。

    这是 B 案的核心：日期由代码算，模型只负责判断「这事过了没」。
    「用户下周要考试」存成文本后永远是「下周」，三个月后再召回，
    模型若照着问「你下周不是要考试吗」比不记得更糟。
    挂上「12 天前说的」，模型自己就能推出考试已经结束。
    """
    now_ts = time.time() if now_ts is None else now_ts
    days = int((now_ts - then_ts) // 86400)
    if days <= 0:
        return "今天"
    if days == 1:
        return "昨天"
    if days < 30:
        return f"{days} 天前"
    months = days // 30
    if months < 12:
        return f"{months} 个月前"
    return f"{days // 365} 年前"


async def retrieve_episode_block(
    user_key: str, character_id: str, query: str, now_ts: float | None = None
) -> str:
    """取回与当前问题相关的往来事件并渲染成提示词块；无记忆返回空串。

    每条往事前面挂上相对时间（「12 天前」），模型据此判断事情是否已经过去。
    now_ts 只为测试可复现而暴露，生产路径不传。
    """
    if not getattr(settings, "memory_enabled", True) or not user_key or not character_id:
        return ""
    try:
        store = get_memory_store()
        all_items = await asyncio.to_thread(store.all_episodes, user_key, character_id)
        if not all_items:
            return ""
        qvec = _embed_texts([query])[0]
        scored = sorted(
            ((float(np.dot(qvec, m["vec"])), m) for m in all_items),
            key=lambda t: t[0], reverse=True,
        )
        hits = [m for sim, m in scored[:_EPISODE_TOP_K] if sim >= _EPISODE_MIN_SIM]

        seen, lines = set(), []
        for m in hits:
            if m["text"] in seen:
                continue
            seen.add(m["text"])
            when = _relative_days(float(m.get("updated_at") or 0), now_ts)
            lines.append(f"- （{when}）{m['text']}")
        return "\n".join(lines)
    except Exception as e:
        print(f"[Memory] 往来记忆检索失败（忽略）: {e}")
        return ""


def format_episode_directive(block: str) -> str:
    """渲染为系统提示词块。

    这段措辞的分量在「限制」而不是「鼓励」。2026-12-06 探针实测：
    写着「可以追问进展」时，用户说一句「你好」，人物回的是
    「上次你说考研的事改天再谈……你心里最怕的事想清楚了吗」——
    用户没说过改天再谈，人物替他编了一句，再按着这句话追问。
    这不是记得，是审问。所以下面把「什么时候能提、什么时候不能提」写成硬规则，
    并把那段真实坏回答钉成反例。
    """
    today = time.strftime("%Y-%m-%d", time.localtime())
    return (
        "【你与这位用户的往事】下面是你和这位用户之间发生过的事。每条前面标着这件事是多久以前说的，"
        f"今天是 {today}。文本里的「下周」「最近」都是当时的说法，要按标注的时间来算。"
        "这些事你记得，但记得不等于要说。\n\n"
        "什么时候能提：用户这句话本身就是在聊往事里的事。这时自然接上，像老朋友，"
        "不要说「我记得你说过」「上次你提到」。\n\n"
        "什么时候不能提：用户在聊别的话题，或者只是打了个招呼。"
        "这时候一个字都不要提往事。用户没问你，你就不要说；他要是想聊，自己会开口。\n\n"
        "下面是一段错误的回答，用户只说了「你好」，人物却这样回：\n"
        "「上次你走的时候说，考研的事改天再谈。这几天过去了，我不催你，但既然人来了，"
        "我还是要问一句：你心里那件最怕的事，想清楚了吗？」\n"
        "错在三处：用户没说过「改天再谈」，是人物替他编的；「不催你」就是在催；"
        "对方只打了招呼，人物就开始追问内心最怕的事。这是审问，不是记得。\n\n"
        "也不要为了把话题引回往事，在回答别的问题时硬拐一句「至于你那件事」。"
        "与当前这句话无关的往事，就当它不存在。\n\n"
        + block
    )
