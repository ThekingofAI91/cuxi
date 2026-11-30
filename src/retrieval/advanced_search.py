"""
advanced_search.py — 高级检索策略

实现多种检索增强：
1. BM25（关键词检索）：精确命中专有名词（如《红书》、积极想象等）
2. Cross-Encoder 重排序：对 RRF 合并后的候选做深度语义精排

两路召回通过 RRF 合并（每类一票 + 类间权重），再经重排序输出 top-K。

注：查询改写（Multi-Query + HyDE）曾实现过，2026-10-18 删除、10-19 恢复为默认关闭，
2026-10-22 按作者要求彻底删除——实测它既拖慢首字又不涨分。见 docs/engineering-notes.md。
"""

from __future__ import annotations

import asyncio
import hashlib
import pickle
import threading
import time
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

from src.core.config import settings
from src.retrieval.trace import RetrievalTrace


# ============================================================
# 全局缓存（全部文档 + BM25 索引，避免重复加载）
# ============================================================

_bm25_cache: dict[str, tuple[list[Document], Optional[object]]] = {}

# BM25 构建锁：全量拉取 + 分词构建是 CPU/IO 密集操作（数万条文档需数十秒），
# 多个并发请求同时构建会重复拉取/分词并互相抢占 CPU，必须保证进程内只构建一次。
# 其余并发请求在锁内发现缓存已就绪后直接复用（等待时间 ~0），
# 而不是像之前那样各自从头构建一遍导致全体请求一起卡死。
_bm25_build_lock = threading.Lock()


def _bm25_cache_path(name: str) -> Path:
    """BM25 索引磁盘缓存路径（按 collection 名，服务重启后可复用）"""
    return Path(settings.chroma_persist_dir) / "bm25_cache" / f"{name}.pkl"


def _load_bm25_from_disk(name: str, expected_count: Optional[int] = None):
    """
    从磁盘加载 BM25 索引。

    expected_count 为 None 时跳过文档数校验（用于预热/缓存优先路径，
    避免先全量拉取 10 万条文档才能校验）；传入具体数字时校验
    （文档更新后 count 变化会检测到，自动重建）。
    """
    try:
        path = _bm25_cache_path(name)
        if not path.exists():
            return None
        with path.open("rb") as f:
            data = pickle.load(f)
        if expected_count is not None and data.get("count") != expected_count:
            print(f"[Advanced Retrieval] BM25 磁盘缓存过期（{data.get('count')} != {expected_count}），重建")
            return None
        print(f"[Advanced Retrieval] BM25 磁盘缓存命中: {data.get('count')} 条文档")
        return data.get("index")
    except Exception as e:
        print(f"[Advanced Retrieval] BM25 磁盘缓存加载失败: {e}")
        return None


def _save_bm25_to_disk(name: str, count: int, index) -> None:
    """持久化 BM25 索引到磁盘，避免服务重启后重新构建（10 万+ 文档构建需数秒~十几秒）"""
    try:
        path = _bm25_cache_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"count": count, "index": index}, f)
        print(f"[Advanced Retrieval] BM25 索引已持久化: {path}")
    except Exception as e:
        print(f"[Advanced Retrieval] BM25 持久化失败: {e}")


def _ensure_bm25_ready(collection) -> tuple[list[Document], object]:
    """
    线程安全地确保 BM25 索引就绪：返回 (全部文档, BM25 索引)。

    在 asyncio.to_thread 中执行（全量拉取/分词/打分耗 CPU，直接跑在事件循环
    会阻塞所有并发请求）。整体加锁保证并发请求下只执行一次全量拉取 + 构建，
    其余请求在锁内直接复用缓存。

    优化：优先加载磁盘缓存。pkl 内已序列化全部文档（BM25Index._documents），
    命中时直接复用，完全跳过“分页拉取 10 万条文档”这一分钟级操作；
    只有磁盘缓存不存在时才全量拉取 + 构建。
    """
    name = collection.name
    cached = _bm25_cache.get(name)
    if cached is not None and cached[0] and cached[1] is not None:
        return cached

    with _bm25_build_lock:
        # 双重检查：等待锁期间其他线程可能已完成构建
        cached = _bm25_cache.get(name)
        if cached is not None and cached[0] and cached[1] is not None:
            return cached

        # ---- 路径 1：磁盘缓存命中（含全部文档），免全量拉取 ----
        path = _bm25_cache_path(name)
        if path.exists():
            index = _load_bm25_from_disk(name, None)
            all_docs = list(getattr(index, "_documents", []) or []) if index is not None else []
            if all_docs and index is not None:
                _bm25_cache[name] = (all_docs, index)
                print(f"[Advanced Retrieval] BM25 磁盘缓存命中（含全部文档，免全量拉取）: {len(all_docs)} 条")
                return all_docs, index
            print(f"[Advanced Retrieval] BM25 磁盘缓存不完整（缺文档），降级全量拉取重建")

        # ---- 路径 2：全量拉取 + 构建/加载 + 持久化（只执行一次）----
        all_docs = _load_all_documents(collection)
        index = _load_bm25_from_disk(name, len(all_docs))
        if index is None:
            from src.retrieval.hybrid_search import BM25Index
            index = BM25Index()
            index.fit(all_docs)
            _save_bm25_to_disk(name, len(all_docs), index)

        _bm25_cache[name] = (all_docs, index)
        return all_docs, index


def invalidate_bm25_cache(name: str):
    """上传文档后使 BM25 缓存失效（内存 + 磁盘），下次检索自动重建，
    避免检索结果不包含新上传的文档。"""
    _bm25_cache.pop(name, None)
    try:
        path = _bm25_cache_path(name)
        if path.exists():
            path.unlink()
            print(f"[Advanced Retrieval] BM25 缓存已失效: {path}")
    except Exception as e:
        print(f"[Advanced Retrieval] BM25 缓存失效失败: {e}")


def _load_all_documents(collection) -> list[Document]:
    """
    加载 collection 全部文档（带缓存，分页拉取）

    用于构建 BM25 关键词索引。文档量级为数千条 chunk，
    内存占用可接受，且只加载一次。

    注意：必须分页（limit/offset），否则 ChromaDB 内部
    用 `WHERE id IN (...)` 一次查询全部 ID，会触发
    SQLite "too many SQL variables" 错误（SQLITE_MAX_VARIABLE_NUMBER）。
    """
    name = collection.name
    if name in _bm25_cache:
        return _bm25_cache[name][0]

    docs: list[Document] = []
    offset = 0
    page_size = 500  # 10 万条文档时 200/页 需 550 次 SQLite 查询，500/页 减到 220 次
    while True:
        raw = collection.get(
            include=["documents", "metadatas"],
            limit=page_size,
            offset=offset,
        )
        if raw is None:
            print("[Advanced Retrieval] collection.get() 返回 None，终止全量拉取")
            break
        ids = raw.get("ids") or []
        if not ids:
            break
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []
        for text, meta in zip(documents, metadatas):
            docs.append(Document(page_content=text or "", metadata=meta or {}))
        offset += page_size
        if len(ids) < page_size:
            break

    _bm25_cache[name] = (docs, None)
    print(f"[Advanced Retrieval] 加载全部文档: {len(docs)} 条 (collection={name})")
    return docs


def _get_doc_id(text: str) -> str:
    """用内容哈希作为 doc_id（与向量路保持一致，保证去重/合并正确）"""
    return hashlib.md5(text[:200].encode("utf-8")).hexdigest()




# ============================================================
# 高级检索引擎
# ============================================================

def fuse_by_class(
    class_boards: list[tuple[str, list[str]]],
    doc_metadata: dict[str, dict],
    class_weights: dict[str, float],
    rrf_k: int = 60,
    use_source_weight: bool = True,
    detail: Optional[dict] = None,
) -> dict[str, float]:
    """RRF 融合：每类一票 + 类间权重。

    「一类」= 一种召回通道（vector / bm25）。同一通道下允许存在多条榜，它们只是同一
    通道的多次取样，不该各记一票——否则多条榜会把该通道的票数凭空放大。这个错误在
    查询改写还在时真实发生过：旧实现把榜拍平累加，改写生效时向量榜 1→4、BM25 榜 1→3，
    向量:BM25 的票数比从 1:1 变成 4:3，语义路被凭空放大 33%。改写现已删除，但类内合票
    的规则保留——它是融合层正确性的前提，不依赖有没有改写。

    本函数分两步：
      1) 类内合票：同一 doc 在一类里出现多次，只保留它在该类里的最好名次；
      2) 类间加权：每类这一票乘类权重，再按 RRF 公式累加。

    只吃名次、不吃原始分数：余弦距离与 BM25 分数不同量纲，直接相加没有意义。

    Args:
        class_boards: [(类名, 该榜的 ranked doc_ids)]，类名 ∈ {"vector", "bm25"}
        doc_metadata: doc_id -> metadata（用于取 source 做来源加权）
        class_weights: 类名 -> 类权重
        rrf_k: RRF 平滑常数
        use_source_weight: 是否按语料来源类型加权
        detail: 可选的结果明细容器（评测归因用）。传了就填两张表：
            detail["best_rank"][doc_id][类名] = 该类里的最好名次
            detail["contrib"][doc_id][类名] = 该类实际贡献的分数（已含类权重与来源权重）
            两者相加即该 doc 的最终得分，用于回答「这条是向量捞的还是 BM25 捞的」

    Returns:
        doc_id -> RRF 分数（未排序）
    """
    from src.retrieval.source_profile import get_source_weight

    # 类内合票：class -> {doc_id: 该类内最好名次}
    best_rank_by_class: dict[str, dict[str, int]] = {}
    for class_name, ranked_ids in class_boards:
        ranks = best_rank_by_class.setdefault(class_name, {})
        for rank, doc_id in enumerate(ranked_ids):
            prev = ranks.get(doc_id)
            if prev is None or rank < prev:
                ranks[doc_id] = rank

    # 类间加权
    scores: dict[str, float] = {}
    for class_name, ranks in best_rank_by_class.items():
        class_weight = class_weights.get(class_name, 1.0)
        for doc_id, rank in ranks.items():
            weight = class_weight
            if use_source_weight:
                source = (doc_metadata.get(doc_id) or {}).get("source", "")
                weight *= get_source_weight(source)
            contribution = weight / (rrf_k + rank + 1)
            scores[doc_id] = scores.get(doc_id, 0.0) + contribution
            if detail is not None:
                detail.setdefault("best_rank", {}).setdefault(doc_id, {})[class_name] = rank
                detail.setdefault("contrib", {}).setdefault(doc_id, {})[class_name] = contribution
    return scores


async def advanced_retrieval(
    question: str,
    collection,
    top_k: int = 15,
    use_bm25: bool = True,
    use_rerank: bool = True,
    use_source_weight: bool = True,
    anchor_k: int = 0,
    trace_out: Optional[RetrievalTrace] = None,
    keyword_query: Optional[str] = None,
) -> tuple[list[Document], list[str]]:
    """
    高级检索：向量 + BM25 + Cross-Encoder 重排序

    流程：
    1. 对原始查询做向量检索与 BM25 关键词检索（精确命中专有名词）
    2. 两路结果按「每类一票 + 类间权重」做 RRF 合并，取 rerank_pool_size 条进候选池
    3. 候选池切成两段：前 anchor_k 条按 RRF 名次直通（不精排），其余交给 Cross-Encoder，
       两段拼起来按 top_k 截断。anchor_k=0 时退化为旧行为（整池精排）

    Args:
        question: 原始问题。**向量路只吃这个**——embedding 模型是在自然句子上训练的，
            关键词串在语义空间里会漂（2026-11-30 实测：同一题用关键词串走向量，召回的块
            按原问题打分的均分从 0.90 掉到 0.21）
        keyword_query: BM25 路专用的检索式。缺省回退 question。
            BM25 只认字面，喂关键词串比喂完整问句命中更准（实测另有两题反过来是关键词版赢）
        collection: ChromaDB collection
        top_k: 最终返回数量
        use_bm25: 是否使用 BM25 关键词检索
        use_rerank: 是否使用 Cross-Encoder 重排序
        use_source_weight: 是否按语料来源类型加权（original/oral/anchor 优先，
            secondary 二手解读强降权，避免第三者评价冒充名人原话）
        anchor_k: RRF 名次前多少条免精排、直接进注入。0 = 旧行为（整池精排）。
            与 top_k 的关系：top_k 是总注入条数，anchor_k 是其中「信 RRF」的那部分，
            剩下 top_k - anchor_k 条从「池子里 anchor 之后的尾部」由精排选出。
        trace_out: 可选的轨迹容器（评测专用）。传了就往里写每一路召回的名次，
            不传则完全无采集开销

    Returns:
        (retrieved_docs, all_contexts) 元组
    """
    from src.retrieval.embedder import EmbeddingError, get_embedder

    embedder = get_embedder()

    # 候选池：精排要真正参与「选人」，池子就必须大于最终返回条数。
    # 轻量档（use_rerank=False）不精排，池子就等于 top_k，行为与旧版一致。
    pool_size = max(top_k, settings.rerank_pool_size) if use_rerank else top_k
    # 直通条数：只在精排开启时有意义，且不能超过总注入条数（否则直通段自己就超编了）
    anchor_n = min(max(0, anchor_k), top_k) if use_rerank else 0
    select_n = max(0, top_k - anchor_n)
    fetch_k = max(top_k, pool_size) * 2  # 每路多取一些用于融合

    async def _vector_pass(queries: list[str]) -> list[list[str]]:
        """批量向量检索：一次批量 embed + 一次 ChromaDB 批量查询，返回每路 ranked doc_ids。"""
        if not queries:
            return []
        embeddings = await asyncio.to_thread(embedder.embed_documents, queries)
        query_result = await asyncio.to_thread(
            collection.query,
            query_embeddings=embeddings,
            n_results=min(fetch_k, 50),
            include=["documents", "metadatas", "distances"],
        )
        ranked_groups: list[list[str]] = []
        if query_result and query_result["documents"]:
            for group_idx in range(len(query_result["documents"])):
                ranked_ids: list[str] = []
                group_texts = query_result["documents"][group_idx] or []
                group_metas = query_result["metadatas"][group_idx] if query_result["metadatas"] else None
                group_dists = query_result["distances"][group_idx] if query_result["distances"] else None
                for i, text in enumerate(group_texts):
                    if text is None:
                        continue
                    metadata = (group_metas or [{}] * len(group_texts))[i] if group_metas else {}
                    distance = (group_dists or [0.0] * len(group_texts))[i] if group_dists else 0
                    doc_id = _get_doc_id(text)
                    if doc_id not in doc_candidates:
                        doc_candidates[doc_id] = {
                            "text": text,
                            "metadata": metadata or {},
                            "distance": distance,
                        }
                    ranked_ids.append(doc_id)
                ranked_groups.append(ranked_ids)
        return ranked_groups

    async def _bm25_pass(queries: list[str], bm25_index) -> list[list[str]]:
        """BM25 关键词检索（多路并行放线程池），返回每路 ranked doc_ids。"""
        ranked_groups: list[list[str]] = []
        # 与向量路同深度（fetch_k）：RRF 的「双票」只能落在两路都召回的那段交集里，
        # 两路深度不等就等于把双票窗口压到短的那一路上（2026-10-22 前这里是内联的
        # `top_k * 2`，池子放到 10 那次只改了 fetch_k，这行被漏掉，深度一直停在 12）。
        tasks = [asyncio.to_thread(bm25_index.search, bq, fetch_k) for bq in queries]
        for _bq, bm25_results in zip(queries, await asyncio.gather(*tasks)):
            if not bm25_results:
                continue
            ranked_ids = []
            for doc, _score in bm25_results:
                doc_id = _get_doc_id(doc.page_content)
                if doc_id not in doc_candidates:
                    doc_candidates[doc_id] = {
                        "text": doc.page_content,
                        "metadata": doc.metadata,
                        "distance": 0.0,
                    }
                ranked_ids.append(doc_id)
            ranked_groups.append(ranked_ids)
        return ranked_groups

    doc_candidates: dict[str, dict] = {}   # doc_id -> {text, metadata, distance}
    # 每路一条榜：(所属召回类, 该榜的 ranked doc_ids)。类只有 vector / bm25 两种，
    # 同一类下允许有多条榜（当前只有 original）——融合时类内取最好名次合成一票。
    class_boards: list[tuple[str, list[str]]] = []

    if trace_out is not None and not trace_out.question:
        trace_out.question = question

    def _add_boards(class_name: str, routes: list[str], groups: list[list[str]]) -> None:
        """登记一榜：同时进融合用的 class_boards 与轨迹用的 trace.boards。

        route 说明这一榜由哪条查询产出（当前恒为 original）。保留这个字段是为了让
        轨迹能分辨「同类下有几条榜、各自来自哪条查询」，融合与轨迹的名次来源不分叉。
        """
        for i, ids in enumerate(groups):
            route = routes[i] if i < len(routes) else f"query{i}"
            class_boards.append((class_name, ids))
            if trace_out is not None:
                trace_out.boards.append({
                    "class": class_name,
                    "route": route,
                    "hits": len(ids),
                    "ids": list(ids),
                })

    # 阶段耗时埋点（延迟瀑布；无请求上下文时 stage_mark 自动忽略）
    from src.core.logger import stage_mark

    _retrieval_t0 = time.perf_counter()

    # ---- 第一轮：原始查询的向量 + BM25（两者相互独立，并行执行）----
    # 向量路只吃自然问句，BM25 路优先吃关键词串——两路各用自己最擅长的输入，
    # 但榜仍然各出一条、在 fuse_by_class 里按「每类一票」融合，
    # 不是两次独立检索拼结果（那样排名不在同一坐标系，RRF 就失效了）。
    # 并发写 doc_candidates 的代码段内无 await，事件循环单线程语义下天然互斥，无需加锁。
    bm25_query = (keyword_query or "").strip() or question
    vec_task = asyncio.create_task(_vector_pass([question]))

    async def _bm25_first_pass():
        bm25_ready = await asyncio.to_thread(_ensure_bm25_ready, collection)
        print(f"[Advanced Retrieval] BM25 索引就绪: {bm25_ready[1].document_count} 条文档")
        return bm25_ready[1], await _bm25_pass([bm25_query], bm25_ready[1])

    bm25_task = asyncio.create_task(_bm25_first_pass()) if use_bm25 else None
    bm25_index = None
    embedding_error = None

    try:
        _add_boards("vector", ["original"], await vec_task)
    except EmbeddingError as e:
        if bm25_task is None:
            raise
        embedding_error = e
        from src.core.logger import get_logger
        get_logger("retrieval").warning(
            "embedding_unavailable collection=%s fallback=bm25_only error=%s",
            collection.name, e,
        )
        if trace_out is not None:
            trace_out.degradation = {"strategy": "bm25_only", "reason": "embedding_unavailable"}
    except BaseException:
        # 取消或其他向量库异常仍向上传递，同时收走并行任务的异常。
        if bm25_task is not None:
            bm25_task.cancel()
            await asyncio.gather(bm25_task, return_exceptions=True)
        raise

    if bm25_task is not None:
        try:
            bm25_index, first_groups = await bm25_task
            _add_boards("bm25", ["original"], first_groups)
        except Exception as e:
            if embedding_error is not None:
                raise EmbeddingError("嵌入模型不可用，BM25 检索也失败") from e
            print(f"[Advanced Retrieval] BM25 检索失败，跳过: {e}")

    stage_mark("retrieval_ms", (time.perf_counter() - _retrieval_t0) * 1000)

    # ---- Step 3: RRF 合并（每类一票 + 类间权重）----
    rrf_k = 60
    class_weights = {
        "vector": settings.rrf_vector_weight,
        "bm25": settings.rrf_bm25_weight,
    }
    # 来源加权：oral（口述/讲座/回忆录）优先召回学说话方式，
    # original（原著）支撑观点，anchor（core_ideas）锚定关键事实，
    # secondary（二手解读）强降权防止第三者评价冒充名人原话。
    fusion_detail: dict = {}
    doc_rrf_scores = fuse_by_class(
        class_boards,
        {doc_id: cand.get("metadata") or {} for doc_id, cand in doc_candidates.items()},
        class_weights,
        rrf_k=rrf_k,
        use_source_weight=use_source_weight,
        detail=fusion_detail if trace_out is not None else None,
    )

    # 按 RRF 分数排序
    sorted_doc_ids = sorted(
        doc_rrf_scores.keys(),
        key=lambda x: doc_rrf_scores[x],
        reverse=True,
    )

    # ---- Step 4: 构建候选池（要比最终返回条数多，精排才有「选人」的余地）----
    candidate_docs: list[Document] = []
    candidate_limit = pool_size

    from src.retrieval.source_profile import classify_source

    for doc_id in sorted_doc_ids[:candidate_limit]:
        candidate = doc_candidates[doc_id]
        metadata = dict(candidate["metadata"])
        metadata["rrf_score"] = round(doc_rrf_scores[doc_id], 6)
        if embedding_error is not None:
            metadata["retrieval_mode"] = "bm25_only"
        # 附加语料来源类型（original/oral/secondary/...），便于溯源与下游提示
        if "source_type" not in metadata:
            metadata["source_type"] = classify_source(metadata.get("source", ""))

        candidate_docs.append(
            Document(
                page_content=candidate["text"],
                metadata=metadata,
            )
        )

    # ---- 轨迹：候选池里每条是怎么进来的（哪类捞的、各贡献多少分）----
    # 只记进池的 candidate_limit 条：没进池的不会影响回答，记了只是噪音。
    # contrib 之和 == score，所以「这条靠向量还是靠 BM25」可以逐条对账。
    if trace_out is not None:
        for rrf_rank, doc_id in enumerate(sorted_doc_ids[:candidate_limit]):
            meta = doc_candidates[doc_id]["metadata"] or {}
            src = meta.get("source", "")
            trace_out.fused[doc_id] = {
                "rrf_rank": rrf_rank,
                "score": round(doc_rrf_scores[doc_id], 6),
                "best_rank": fusion_detail.get("best_rank", {}).get(doc_id, {}),
                "contrib": {
                    cls: round(v, 6)
                    for cls, v in fusion_detail.get("contrib", {}).get(doc_id, {}).items()
                },
                "source": src,
                "source_type": meta.get("source_type") or classify_source(src),
            }

    # ---- Step 5: 池子切两段 —— 头部直通、尾部精排，再拼起来按 top_k 截断 ----
    # 池子（rerank_pool_size，默认 10）> 注入条数（top_k，默认 6）是本步的前提：
    # 只有池子更大，精排的排序才会实际决定「哪几条被留下」。若池子 == 注入条数，
    # 精排就退化成纯排序器，改它等于白改（2026-10-18 的视野实验已证）。
    # 代价：尾部 7 对 × 500 字 × 512 token ≈ 1.3s（int8，CPU 4 并发）。
    #
    # 为什么要留 anchor（2026-10-20）：实测 15 题，RRF 前五与精排后前五的交集只有 2.80/5，
    # 精排换人换得很凶；而它换掉的常常是 RRF 第 1 名——那种在向量榜和 BM25 榜同时靠前的块，
    # 恰恰最可能是原文出处。Cross-Encoder 只读「问题 + 这一段」，看不到跨榜一致性，
    # 单段读起来偏题的原文段落会被它压下去。所以头部信 RRF、尾部信精排：
    # 前 anchor_n 条按 RRF 名次直通，剩余 select_n 条从尾部精排里选。
    # 精排前的 RRF 名次（精排会把 candidate_docs 整个重排，不先记下来就没法算「换了谁」）
    rrf_order = [_get_doc_id(d.page_content) for d in candidate_docs]
    rrf_rank_by_id = {doc_id: i for i, doc_id in enumerate(rrf_order)}
    reranked = False
    anchor_docs = candidate_docs[:anchor_n]
    tail_docs = candidate_docs[anchor_n:]
    selected_from_tail: list[str] = []

    if use_rerank and len(tail_docs) > 1 and select_n > 0:
        try:
            from src.retrieval.reranker import rerank_documents
            # CPU 推理同步调用会阻塞事件循环，放线程池
            _rerank_t0 = time.perf_counter()
            tail_docs = await asyncio.to_thread(
                rerank_documents, question, tail_docs, top_k=len(tail_docs),
            )
            reranked = True
            stage_mark("rerank_ms", (time.perf_counter() - _rerank_t0) * 1000)
            selected_from_tail = [
                _get_doc_id(d.page_content) for d in tail_docs[:select_n]
            ]
            print(
                f"[Advanced Retrieval] Cross-Encoder 精排尾部 {len(tail_docs)} 条"
                f"（池 {candidate_limit}，直通 {len(anchor_docs)} + 精排选 {select_n}"
                f" = 注入 {len(anchor_docs) + len(tail_docs[:select_n])}）"
            )
        except Exception as e:
            print(f"[Advanced Retrieval] 重排序失败，保持 RRF 顺序: {e}")

    candidate_docs = anchor_docs + tail_docs

    # ---- 轨迹：精排到底换掉了谁 ----
    # topk_overlap 现在天然 >= anchor_n（直通段按定义不动），所以更有用的是
    # selected_from_tail：尾部那 7 条里，谁被精排选进来了。空列表 = 精排没选中任何人。
    if trace_out is not None:
        final_ids = [_get_doc_id(d.page_content) for d in candidate_docs]
        anchor_ids = {_get_doc_id(d.page_content) for d in anchor_docs}
        trace_out.rerank = {
            "enabled": reranked,
            "pool_size": len(final_ids),
            "top_k": top_k,
            "anchor_k": anchor_n,
            "select_k": select_n,
            "tail_size": len(tail_docs),
            "topk_overlap": len(set(rrf_order[:top_k]) & set(final_ids[:top_k])),
            "selected_from_tail": selected_from_tail,
            "docs": {
                doc_id: {
                    "rrf_rank": rrf_rank_by_id.get(doc_id),
                    "rerank_rank": final_rank,
                    "rerank_score": round(
                        float(candidate_docs[final_rank].metadata.get("rerank_score") or 0.0), 6
                    ),
                    "kept": final_rank < top_k,
                    "role": "anchor" if doc_id in anchor_ids else "reranked",
                }
                for final_rank, doc_id in enumerate(final_ids)
            },
        }

    retrieved_docs = candidate_docs[:top_k]
    contexts = [doc.page_content for doc in retrieved_docs]

    # 打印最终结果的来源类型分布（便于验证来源加权效果）
    type_counts: dict[str, int] = {}
    for doc in retrieved_docs:
        st = doc.metadata.get("source_type", "unknown")
        type_counts[st] = type_counts.get(st, 0) + 1
    print(f"[Advanced Retrieval] 最终返回 {len(retrieved_docs)} 条文档 | 来源分布: {type_counts}")

    return retrieved_docs, contexts
