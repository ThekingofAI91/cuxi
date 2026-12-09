# -*- coding: utf-8 -*-
"""
test_citation_grading.py — 引用分级的行为契约

背景：旧实现把「检索到的原文块」和「图谱推断证据」混编成一个 1..33 的序列，
模型看到 `[31] 来源: 荣格自传` 就当成原著引用了，读者也无从分辨哪句是原话、
哪句是三元组归纳出来的关系。

现在两套编号并存：
  正文块   → [1]..[N]，头标「原文｜来源: …」
  图谱证据 → [G1]..[Gn]，头标「推断｜非原文，依据: …」

这份测试锁住四件事：
1. 两套编号各自从 1 开始，互不占用对方的号码；
2. 前端 doc_map 的编号与 _build_context 的编号逐条对齐（错位就会指错出处）；
3. 推断块必须带「非原文」字样，正文块保留来源/章节；
4. 正文块仍按 1000 字截断（注入口径不变）。
"""

from langchain_core.documents import Document

from framework.analysis_agent import _build_context
from src.api.routes import _build_doc_map


def _plain(text: str = "正文内容", source: str = "荣格自传.pdf", heading: str = "第二章") -> Document:
    return Document(page_content=text, metadata={"source": source, "heading": heading})


def _infer(relation: str = "原型 —属于→ 集体潜意识") -> Document:
    return Document(
        page_content=f"{relation}。（依据：原型与集体无意识.pdf）",
        metadata={
            "kg_inferred": True,
            "kg_relation": relation,
            "source": "原型与集体无意识.pdf",
            "heading": "第二章 原型",
        },
    )


class TestTwoSetNumbering:
    def test_plain_start_at_one(self):
        ctx = _build_context([_plain(), _plain()])
        assert "[1] 原文" in ctx
        assert "[2] 原文" in ctx
        assert "[G1]" not in ctx

    def test_infer_uses_g_prefix(self):
        ctx = _build_context([_infer()])
        assert "[G1] 推断" in ctx
        assert "[1] 原文" not in ctx

    def test_series_do_not_share_numbers(self):
        """混排时两套编号各自独立：3 条正文 + 2 条推断 → [1][2][3] + [G1][G2]"""
        docs = [_plain("甲"), _infer("甲—乙"), _plain("乙"), _infer("乙—丙"), _plain("丙")]
        ctx = _build_context(docs)
        for tag in ("[1] 原文", "[2] 原文", "[3] 原文", "[G1] 推断", "[G2] 推断"):
            assert tag in ctx
        # 不存在第 4 条正文，也不存在第 3 条推断
        assert "[4] 原文" not in ctx
        assert "[G3]" not in ctx

    def test_infer_order_follows_doc_order(self):
        """推断编号按文档出现顺序给，不按关系名排序"""
        ctx = _build_context([_infer("第一条"), _infer("第二条")])
        assert ctx.index("第一条") < ctx.index("第二条")
        first = ctx.split("\n\n---\n\n")[0]
        assert first.startswith("[G1] 推断")


class TestHeaderContent:
    def test_plain_keeps_source_and_heading(self):
        ctx = _build_context([_plain()])
        assert "来源: 荣格自传.pdf" in ctx
        assert "章节: 第二章" in ctx

    def test_infer_marks_not_original(self):
        ctx = _build_context([_infer()])
        assert "非原文" in ctx
        assert "依据:" in ctx

    def test_plain_kept_whole(self):
        """注入不设长度上限（10-20 删除 inject_doc_chars）：多长的块都整块进"""
        text = "甲" * 800 + "。" + "乙" * 900 + "。" + "丙" * 300
        ctx = _build_context([_plain(text)])
        assert ctx.count("甲") == 800
        assert ctx.count("乙") == 900
        assert ctx.count("丙") == 300
        assert ctx.rstrip().endswith("丙")

    def test_long_block_without_punctuation_kept_whole(self):
        """整段没有句读也不切——切不切由 chunker 决定，注入阶段不再动手"""
        ctx = _build_context([_plain("字" * 3000)])
        assert ctx.count("字") == 3000

    def test_infer_not_truncated(self):
        """推断证据来自 graph_evidence_chars=260 的短句，无需再截"""
        doc = _infer()
        doc.page_content = "甲" * 400
        assert _build_context([doc]).count("甲") == 400

    def test_empty_returns_placeholder(self):
        assert _build_context([]) == "（无参考资料）"

    def test_missing_metadata_tolerated(self):
        ctx = _build_context([Document(page_content="无元数据", metadata={})])
        assert "未知来源" in ctx
        assert "未知章节" in ctx


class TestDocMapParity:
    """doc_map 与 _build_context 的编号必须逐条对齐，否则角标指错出处"""

    def test_numbers_match_context(self):
        docs = [_plain("甲"), _infer("甲—乙"), _plain("乙")]
        ctx = _build_context(docs)
        dm = _build_doc_map(docs)
        assert [d["n"] for d in dm] == ["1", "G1", "2"]
        assert dm[0]["source"] in ctx
        assert dm[1]["kind"] == "infer"
        assert dm[2]["kind"] == "source"

    def test_kind_field(self):
        dm = _build_doc_map([_infer(), _plain()])
        assert [d["kind"] for d in dm] == ["infer", "source"]
        assert [d["n"] for d in dm] == ["G1", "1"]

    def test_source_ext_stripped(self):
        dm = _build_doc_map([_plain(source="荣格自传.pdf")])
        assert dm[0]["source"] == "荣格自传"

    def test_empty(self):
        assert _build_doc_map([]) == []
        assert _build_doc_map(None) == []


class TestMultiBatchNumbering:
    """同一轮里多次强检索：编号必须在证据进入模型时分配一次，之后三处共用。

    旧实现每批各自从 [1] 起编，routes 层再对累计 docs 重编号，第二批的 [1]
    被改成 [7]——正文角标打开的就是另一份资料。
    """

    def _batch1(self):
        return [_plain("甲"), _infer("甲—乙"), _plain("乙")]  # → [1] [G1] [2]

    def _batch2(self):
        return [_plain("丙"), _infer("丙—丁")]  # → 应编 [3] [G2]，而不是 [1] [G1]

    def test_second_batch_continues_numbering_in_context(self):
        """第二批的 ToolMessage 文本从第一批的尾部接着编"""
        ctx1 = _build_context(self._batch1())
        start = (2, 1)  # 第一批已注入 2 条正文 + 1 条推断
        ctx2 = _build_context(self._batch2(), start=start)
        assert "[3] 原文" in ctx2 and "[G2] 推断" in ctx2
        assert "[1] 原文" not in ctx2 and "[G1]" not in ctx2
        # 第一批不受影响
        assert "[1] 原文" in ctx1 and "[2] 原文" in ctx1

    def test_registered_doc_map_matches_tool_message(self):
        """sink 登记的 doc_map 与两批 ToolMessage 文本里的编号逐条对得上"""
        from framework.chat_agent import _count_injected, _register_doc_map

        sink = {}
        b1, b2 = self._batch1(), self._batch2()

        start1 = _count_injected(sink.get("doc_map"))
        _register_doc_map(sink, b1)
        ctx1 = _build_context(b1, start=start1)

        start2 = _count_injected(sink.get("doc_map"))
        _register_doc_map(sink, b2)
        ctx2 = _build_context(b2, start=start2)

        dm = sink["doc_map"]
        assert [d["n"] for d in dm] == ["1", "G1", "2", "3", "G2"]
        # 每条登记的编号都能在对应批次的文本里找到头标
        for d, ctx in zip(dm[:3], [ctx1] * 3):
            assert f"[{d['n']}] " in ctx
        for d in (dm[3], dm[4]):
            assert f"[{d['n']}] " in ctx2

    def test_register_accumulates_across_batches(self):
        from framework.chat_agent import _count_injected, _register_doc_map

        sink = {}
        _register_doc_map(sink, [_plain("a")])
        assert _count_injected(sink["doc_map"]) == (1, 0)
        _register_doc_map(sink, [_infer("x")])
        assert _count_injected(sink["doc_map"]) == (1, 1)
        _register_doc_map(sink, [_plain("b"), _plain("c")])
        assert _count_injected(sink["doc_map"]) == (3, 1)
        assert [d["n"] for d in sink["doc_map"]] == ["1", "G1", "2", "3"]

    def test_flattened_doc_map_equals_registered(self):
        """两批登记出的清单 == 把两批拼起来一次性编的清单（ judges / 前端拿到的都是它）"""
        from framework.chat_agent import _register_doc_map

        sink = {}
        _register_doc_map(sink, self._batch1())
        _register_doc_map(sink, self._batch2())
        assert sink["doc_map"] == _build_doc_map(self._batch1() + self._batch2(), include_text=True)
