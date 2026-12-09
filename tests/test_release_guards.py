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


@pytest.mark.asyncio
async def test_meter_records_real_stream_usage_and_rejects_exhausted_budget(tmp_path, monkeypatch):
    from src.core.llm_budget import LLMBudgetExceeded, MeteredChatOpenAI, summary, usage_for
    from src.core.logger import set_request_id

    monkeypatch.setattr(settings, "production_mode", True)
    monkeypatch.setattr(settings, "monitor_db_path", str(tmp_path / "usage.db"))
    monkeypatch.setattr(settings, "llm_daily_token_budget", 400)
    set_request_id("fake-http")
    seen = []

    async def vendor(request):
        seen.append(json.loads(request.content))
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "回答"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18}},
        ]
        content = "".join("data: " + json.dumps({"model": "mock", **chunk}) + "\n\n" for chunk in chunks)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=content + "data: [DONE]\n\n")

    async with httpx.AsyncClient(transport=httpx.MockTransport(vendor)) as http:
        llm = MeteredChatOpenAI(model="mock", api_key="synthetic-key", base_url="https://mock.invalid/v1",
                                max_tokens=100, http_async_client=http, stream_usage=True)
        assert [chunk async for chunk in llm.astream([("user", "测试")])]
        assert seen[0]["stream_options"]["include_usage"] is True
        assert usage_for("fake-http") == (13, 5)
        assert summary()["measured_calls"] == 1
        monkeypatch.setattr(settings, "llm_daily_token_budget", 30)
        with pytest.raises(LLMBudgetExceeded):
            async for _ in llm.astream([("user", "第二次")]):
                pass
        assert len(seen) == 1


def test_backup_restores_sqlite_wal_and_index_files(tmp_path):
    from scripts.release_backup import backup, restore

    source = tmp_path / "source"
    (source / "data").mkdir(parents=True)
    (source / "chroma_db").mkdir()
    (source / "chroma_db" / "segment.bin").write_bytes(b"synthetic vector index")
    conn = sqlite3.connect(source / "data" / "test.db")
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE messages(body TEXT)")
        conn.execute("INSERT INTO messages VALUES ('saved')")
        conn.commit()
        archive, destination = tmp_path / "backup", tmp_path / "restored"
        backup(source, archive, "image:test")
        restore(archive, destination, "image:test")
        with sqlite3.connect(destination / "data" / "test.db") as restored:
            assert restored.execute("SELECT body FROM messages").fetchone() == ("saved",)
        assert (destination / "chroma_db" / "segment.bin").read_bytes() == b"synthetic vector index"
        (archive / "chroma_db" / "segment.bin").write_bytes(b"changed")
        with pytest.raises(ValueError, match="校验"):
            restore(archive, tmp_path / "bad", "image:test")
    finally:
        conn.close()


def test_ready_and_restore_query_real_chroma(tmp_path, monkeypatch):
    import chromadb
    from types import SimpleNamespace
    from scripts.release_backup import backup, restore
    from src.api import readiness

    name = "persona_test_preflight"
    source = tmp_path / "live"
    (source / "data").mkdir(parents=True)
    live = chromadb.PersistentClient(path=str(source / "chroma_db"))
    collection = live.create_collection(name, embedding_function=None)
    monkeypatch.setattr("framework.runtime.get_chroma_client", lambda: live)
    monkeypatch.setattr("src.retrieval.embedder.get_embedder", lambda: SimpleNamespace(embed_query=lambda _: [1.0, 0.0]))
    assert readiness._probe((name,)) == {"ready": False, "checks": {name: "empty"}}
    collection.add(ids=["reference"], embeddings=[[1.0, 0.0]], documents=["synthetic corpus"])
    assert readiness._probe((name,))["ready"] is True
    archive, destination = tmp_path / "backup", tmp_path / "restored"
    backup(source, archive, "image:test")
    restore(archive, destination, "image:test")
    restored = chromadb.PersistentClient(path=str(destination / "chroma_db"))
    monkeypatch.setattr("framework.runtime.get_chroma_client", lambda: restored)
    assert readiness._probe((name,))["ready"] is True
    matches = restored.get_collection(name, embedding_function=None).query(query_embeddings=[[1.0, 0.0]], n_results=1)
    assert matches["ids"] == [["reference"]]


@pytest.mark.asyncio
async def test_retention_removes_legacy_checkpoint_and_expired_run(tmp_path, monkeypatch):
    import time
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from framework import roundtable, roundtable_sessions
    from src.core import session_store

    checkpoint = str(tmp_path / "checkpoint.db")
    archive = session_store.SessionStore(str(tmp_path / "sessions.db"))
    monkeypatch.setattr(settings, "roundtable_checkpoint_db_path", checkpoint)
    monkeypatch.setattr(session_store, "get_store", lambda: archive)
    await roundtable_sessions.adopt_checkpoint(checkpoint, "expired-run", run_id="run", status="waiting",
                                               decision_id="choice", payload={})
    archive.save_roundtable("expired-run", "过期记录", [], 1, [])
    serializer = JsonPlusSerializer()
    kind, payload = serializer.dumps_typed({"ts": "2000-01-01T00:00:00+00:00"})
    async with roundtable.AsyncSqliteSaver.from_conn_string(checkpoint) as saver:
        await saver.setup()
        await saver.conn.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint) VALUES (?,?,?,?,?)",
            ("legacy", "", "old-id", kind, payload),
        )
        await saver.conn.execute(
            "UPDATE roundtable_runs SET updated_at=? WHERE session_id='expired-run'", (time.time() - 8 * 86400,),
        )
        await saver.conn.commit()
    assert await roundtable.purge_expired_roundtables(7) == 2
    assert archive.get_roundtable("expired-run") is None
    async with roundtable.AsyncSqliteSaver.from_conn_string(checkpoint) as saver:
        async with saver.conn.execute("SELECT COUNT(*) FROM checkpoints") as cursor:
            assert (await cursor.fetchone())[0] == 0
