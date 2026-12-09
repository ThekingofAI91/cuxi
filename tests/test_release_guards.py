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
