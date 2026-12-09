"""回归生产权限、实时过滤和数据恢复。"""

import json
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

from main import app
from src.core.config import settings


def test_production_ops_are_closed_even_on_loopback(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "production_mode", True)
    monkeypatch.setattr(settings, "monitor_token", "operator-test-token")
    monkeypatch.setattr(settings, "monitor_db_path", str(tmp_path / "usage.db"))
    client = TestClient(app, client=("192.0.2.52", 5000))
    for path in ("/setup/llm", "/setup/test", "/persona/eval_query", "/persona/graph/build"):
        assert client.post(path, json={"query": "测试", "character_id": "jung"}).status_code == 403
    assert client.post("/persona/upload", files={"file": ("test.txt", b"demo")}).status_code == 403
    assert client.get("/persona/legends").status_code == 401
    assert client.post("/persona/query", json={"query": "你好"}).status_code == 401
    assert client.get("/persona/roundtable/history").status_code == 401
    assert client.get("/admin/stats", params={"token": "operator-test-token"}).status_code == 403
    assert client.get("/admin/stats", headers={"X-Admin-Token": "operator-test-token"}).status_code == 200


def test_stream_filter_holds_only_possible_prefixes():
    from src.core.content_filter import StreamContentFilter

    content = StreamContentFilter()
    assert content.feed("上一句。洗") == "上一句。"
    assert content.feed("钱。后一段") == ""
    assert content.blocked
    assert content.finish() == ""
    normal = StreamContentFilter()
    assert normal.feed("想洗") == "想"
    assert normal.feed("衣服。") == "洗衣服。"


@pytest.mark.asyncio
async def test_memory_revoked_during_generation_cannot_reappear(tmp_path, monkeypatch):
    from src.core import memory

    monkeypatch.setattr(settings, "memory_enabled", True)
    store = memory.MemoryStore(str(tmp_path / "memory.db"))
    user = "u:example"
    store.set_preference(user, True)
    _, generation = store.preference(user)
    monkeypatch.setattr(memory, "get_memory_store", lambda: store)
    monkeypatch.setattr(memory, "_get_extract_llm", lambda: None)

    async def delete_while_extracting(*args, **kwargs):
        from types import SimpleNamespace
        store.set_preference(user, False, erase=True)
        store.set_preference(user, True)
        return SimpleNamespace(content='{"memories":[{"kind":"profile","text":"旧记忆"}]}')

    monkeypatch.setattr("src.core.llm.ainvoke_nonempty", delete_while_extracting)
    monkeypatch.setattr(memory, "_extract_sync_parse", lambda _: [{"kind": "profile", "text": "旧记忆"}])
    monkeypatch.setattr(memory, "merge_items", lambda *args: pytest.fail("已撤回的记忆不能重新写入"))
    await memory.extract_and_store(user, "问题", "回答", generation=generation)
    assert store.visible_items(user) == {"memories": [], "episodes": []}
