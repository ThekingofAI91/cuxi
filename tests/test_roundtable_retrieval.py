"""
圆桌发言者的检索契约。

一句话契约：**首查由代码在发言前强制触发，固定走全管线强检索（strong=True），
只查这位发言者自己的语料库**；之后模型可以自己决定要不要补查（search_own_corpus），
补查同样只查自己的库。

本文件钉两件事：`_retrieve_for_speaker` 必须以 strong=True + 本发言者的 collection
去调统一检索；补查工具也必须落到同一个 collection。不打桩图、不碰 ChromaDB。
"""

import asyncio
from types import SimpleNamespace

import pytest

from framework import roundtable as rt


class _Doc:
    """最小 Document 替身：拼接只用到 page_content。"""

    def __init__(self, text: str):
        self.page_content = text


@pytest.mark.asyncio
async def test_retrieval_is_forced_strong_on_own_collection(monkeypatch):
    """必须以 strong=True 且带上本发言者的 collection 调用统一检索"""
    captured: dict = {}

    async def _spy(query, history=None, strong=True, collection_name=None):
        captured.update(query=query, strong=strong, collection_name=collection_name)
        return [], False, ""

    monkeypatch.setattr(rt, "retrieve_documents", _spy)

    out = await rt._retrieve_for_speaker("persona_jung", "什么是集体潜意识")

    assert captured["strong"] is True
    assert captured["collection_name"] == "persona_jung"
    assert captured["query"] == "什么是集体潜意识"
    assert out == ""


@pytest.mark.asyncio
async def test_retrieval_joins_and_dedups_page_content(monkeypatch):
    """命中片段按顺序拼接、重复内容去重"""

    async def _spy(query, history=None, strong=True, collection_name=None):
        return [_Doc("甲段"), _Doc("乙段"), _Doc("甲段")], False, ""

    monkeypatch.setattr(rt, "retrieve_documents", _spy)

    assert await rt._retrieve_for_speaker("col", "q") == "甲段\n\n乙段"


@pytest.mark.asyncio
async def test_retrieval_empty_when_no_hits(monkeypatch):
    """无命中（含检索出错）时返回空串，不向上抛"""

    async def _spy(query, history=None, strong=True, collection_name=None):
        return [], False, "检索失败占位"

    monkeypatch.setattr(rt, "retrieve_documents", _spy)

    assert await rt._retrieve_for_speaker("col", "q") == ""


def test_speaker_tool_searches_own_collection(monkeypatch):
    """补查工具只能查这位角色自己的库，且把命中拼成文本返回。"""
    captured: dict = {}

    async def _spy(query, history=None, strong=True, collection_name=None):
        captured.update(query=query, strong=strong, collection_name=collection_name)
        return [_Doc("甲段"), _Doc("乙段")], False, ""

    monkeypatch.setattr(rt, "retrieve_documents", _spy)
    tool = rt.build_speaker_tool(SimpleNamespace(chroma_collection="persona_jung"))
    out = asyncio.run(tool.ainvoke({"query": "我如何看待阴影的整合"}))

    assert captured["collection_name"] == "persona_jung"
    assert captured["strong"] is True
    assert captured["query"] == "我如何看待阴影的整合"
    assert out == "甲段\n\n乙段"


def test_speaker_tool_says_so_when_nothing_found(monkeypatch):
    """补查没命中时给一句明确回话，别把空字符串丢给模型。"""

    async def _spy(query, history=None, strong=True, collection_name=None):
        return [], False, ""

    monkeypatch.setattr(rt, "retrieve_documents", _spy)
    tool = rt.build_speaker_tool(SimpleNamespace(chroma_collection="persona_jung"))

    assert "没有检索到新的资料" in asyncio.run(tool.ainvoke({"query": "随便问问"}))
