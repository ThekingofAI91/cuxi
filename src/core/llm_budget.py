"""单实例模型调用准入和 SQLite 每日 token 账本。"""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import threading
import time

from langchain_openai import ChatOpenAI

from src.core.config import settings
from src.core.logger import get_request_id


class LLMBudgetExceeded(RuntimeError):
    status_code = 429


_lock = threading.Lock()
_active = 0


@contextmanager
def _database():
    path = Path(settings.monitor_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    try:
        with conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS llm_calls (
                id INTEGER PRIMARY KEY, day INTEGER NOT NULL, scope TEXT NOT NULL,
                model TEXT NOT NULL, reserved INTEGER NOT NULL,
                input_tokens INTEGER, output_tokens INTEGER, measured INTEGER NOT NULL DEFAULT 0
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_llm_day ON llm_calls(day)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_llm_scope ON llm_calls(scope)")
            yield conn
    finally:
        conn.close()


def _day():
    return int(time.time() // 86400)


def _charged(conn, day):
    return conn.execute(
        "SELECT COALESCE(SUM(COALESCE(input_tokens + output_tokens, reserved)), 0) FROM llm_calls WHERE day=?",
        (day,),
    ).fetchone()[0]


def summary() -> dict:
    with _database() as conn:
        charged = _charged(conn, _day())
        measured, total = conn.execute(
            "SELECT COALESCE(SUM(measured), 0), COUNT(*) FROM llm_calls WHERE day=?", (_day(),),
        ).fetchone()
    return {"utc_day_tokens": charged, "limit": settings.llm_daily_token_budget,
            "calls": total, "measured_calls": measured}


def usage_for(scope: str) -> tuple[int | None, int | None]:
    if not settings.production_mode:
        return None, None
    with _database() as conn:
        return conn.execute(
            "SELECT SUM(input_tokens), SUM(output_tokens) FROM llm_calls WHERE scope=?", (scope,),
        ).fetchone()


@contextmanager
def _account(model, messages, options):
    from framework.prompt_budget import estimate_text_tokens, message_tokens

    global _active
    with _lock:
        if _active >= settings.llm_max_concurrent:
            raise LLMBudgetExceeded("模型正在忙，请稍后重试")
        _active += 1
    try:
        prompt_tokens = message_tokens(messages)
        if options.get("tools"):
            prompt_tokens += estimate_text_tokens(json.dumps(options["tools"], ensure_ascii=False))
        output_limit = options.get("max_completion_tokens") or options.get("max_tokens") or model.max_tokens
        output_limit = output_limit or settings.llm_max_tokens
        reservation = prompt_tokens + output_limit
        day = _day()
        with _database() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if _charged(conn, day) + reservation > settings.llm_daily_token_budget:
                raise LLMBudgetExceeded("今日模型预算已用完，请明天再试")
            call_id = conn.execute(
                "INSERT INTO llm_calls(day,scope,model,reserved) VALUES(?,?,?,?)",
                (day, get_request_id(), model.model_name, reservation),
            ).lastrowid
        usage = {}
        try:
            yield usage
        finally:
            measured = "input_tokens" in usage and "output_tokens" in usage
            with _database() as conn:
                conn.execute(
                    "UPDATE llm_calls SET input_tokens=?, output_tokens=?, measured=? WHERE id=?",
                    (usage["input_tokens"] if measured else prompt_tokens,
                     usage["output_tokens"] if measured else output_limit,
                     measured, call_id),
                )
    finally:
        with _lock:
            _active -= 1


def _collect_result(usage, result):
    if result.generations:
        usage.update(getattr(result.generations[0].message, "usage_metadata", None) or {})


class MeteredChatOpenAI(ChatOpenAI):
    def _generate(self, messages, *args, **kwargs):
        with _account(self, messages, kwargs) as usage:
            result = super()._generate(messages, *args, **kwargs)
            _collect_result(usage, result)
            return result

    async def _agenerate(self, messages, *args, **kwargs):
        with _account(self, messages, kwargs) as usage:
            result = await super()._agenerate(messages, *args, **kwargs)
            _collect_result(usage, result)
            return result

    def _stream(self, messages, *args, **kwargs):
        with _account(self, messages, kwargs) as usage:
            for chunk in super()._stream(messages, *args, **kwargs):
                usage.update(chunk.message.usage_metadata or {})
                yield chunk

    async def _astream(self, messages, *args, **kwargs):
        with _account(self, messages, kwargs) as usage:
            async for chunk in super()._astream(messages, *args, **kwargs):
                usage.update(chunk.message.usage_metadata or {})
                yield chunk
