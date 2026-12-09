"""评测专用端点：一次调用返回「回答 + 注入上下文 + 检索轨迹」。

为什么要单独一个端点，而不是复用 `/persona/query`：
- `/persona/query` 是 SSE 流，逐 token 推事件；评测要的是定稿后的完整文本，
  走流会把 TestClient 缓冲、判分端解析都搞复杂。
- 评测必须能拿到 judge 可见的 contexts（含块尾续接、含图谱证据），而生产 SSE
  不把这些推给前端。
- 检索参数必须与主链路同口径（top_k=6、anchor_k、strong 档位），否则测的是
  生产根本不跑的配置——这个坑 2026-10 踩过。

回答直接取 analysis_agent 的产物，不二次生成：二次生成会引入新的幻觉，
且会掩盖检索层的问题。
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from framework.runtime import get_chroma_client, set_scene_config
from scenes.persona_chat.config import persona_chat_config
from scenes.persona_chat.prompt_builder import build_character_prompt
from src.api.deps import character_for, data_owner, require_operations
from src.core.config import settings

router = APIRouter()


class EvalQueryRequest(BaseModel):
    """评估查询请求（返回检索上下文）"""
    query: str
    character_id: Optional[str] = "jung"
    # 检索模式，仅评测用：
    #   once        = 固定单次检索（向量 + BM25 → RRF → 两段式精排 + 图谱按需），
    #                 代码只调一次 advanced_retrieval，不问模型查不查。
    #                 旧名 full，仍作别名接受——它容易被读成「完整链路」，实际是「只查一次」。
    #   vector_only = 基线：只用向量取 top-6，不做 BM25 / 融合 / 精排 / 图谱
    #   no_graph    = 关掉图谱，其余与 once 完全一致（也作用于 agent 档的工具检索）
    #   agent       = 走线上真实链路（模型自决检索，可 0 次 / 1 次 / 2 次）
    # 用来回答「这套管线比朴素 RAG 强多少」「图谱到底赚不赚分」，README 评测一节记着这是缺口。
    retrieval_mode: str = "once"
    # 多轮评测：此前已完成的对话轮次，按时间正序，[{"query": "...", "answer": "..."}, ...]。
    # 单轮题不传（默认 None），此时行为与加这个字段之前完全一致——166 题基线不受影响。
    history: Optional[list[dict]] = None


@router.post("/persona/eval_query")
async def persona_eval_endpoint(http_request: Request, request: EvalQueryRequest):
    """
    评估专用端点：返回回答 + 检索到的上下文
    用于 RAG 评估时同时获取回答和检索上下文

    直接用 ChromaDB 向量查询检索相关文档（避免加载全部文档导致 SQLite 溢出）。
    """
    if settings.production_mode:
        require_operations(http_request)
    character_id = request.character_id or "jung"
    character = character_for(character_id, data_owner(http_request, allow_guest=True))
    if not character:
        raise HTTPException(status_code=400, detail=f"角色 '{character_id}' 不存在")

    # 切换到 persona 场景（contextvar 按请求隔离，不影响其他用户）
    from dataclasses import replace as _dc_replace
    set_scene_config(_dc_replace(persona_chat_config, chroma_collection=character.chroma_collection))

    # 多轮评测：把 [{query, answer}] 摊成 runtime 认的 [(q, a)] 元组列表。
    # answer 可能为空（上一轮生成失败），仍保留该轮——只带问不答，比丢掉整轮更接近线上。
    eval_history: list[tuple[str, str]] = []
    for h in (request.history or []):
        q = (h.get("query") or "").strip()
        if q:
            eval_history.append((q, (h.get("answer") or "").strip()))

    # 模式名归一化：once 是正式名，full 是旧名。老脚本、老命令里写着 full 的还能跑，
    # 但下面三处判断统一用 mode，避免新旧名字各判一遍、以后漏改一处就分叉。
    mode = "once" if request.retrieval_mode == "full" else request.retrieval_mode

    # no_graph 对 agent / 非 agent 两档都要生效，否则测出来的是「另一个配置」
    no_graph = mode == "no_graph"

    try:
        # ---- 模式 agent：走线上真实链路（模型经 Tool Calling 自决检索 + 多轮）----
        # 为什么需要这一档：once / vector_only 是「代码强制检索 + analysis_agent 一次生成」，
        # 属于隔离变量的实验链路，能测「检索改进有没有用」，但**测不到线上真实行为**——
        # 模型自决查不查、寒暄直出、多轮追加检索，这些在隔离链路里根本不会发生。
        # 2026-10-31 实测：历史 166 题的 contexts 无一为空，即模型从未获得"决定不查"的机会。
        if mode == "agent":
            from framework.chat_agent import run_chat_agent
            from src.api.deps import sampling_for as _sampling_for
            from src.retrieval.stitch import with_continuation as _stitch_agent
            from scenes.persona_chat.prompt_builder import (
                build_post_history_directive as _build_post_history_directive,
                build_persona_messages as _build_persona_messages,
                compose_lorebook_scan_text as _compose_lorebook_scan_text,
            )

            agent_state = {
                "query": request.query,
                "session_id": "eval",
                "history": eval_history,
                "zone": getattr(character, "zone", "education"),
                "character_role_prompt": build_character_prompt(character, query=request.query),
                # 酒馆式分条装配，与线上 routes.py 同口径
                "persona_messages": _build_persona_messages(
                    character, query=request.query,
                    scan_text=_compose_lorebook_scan_text(request.query, eval_history),
                    has_history=bool(eval_history),
                ),
                "stream_callback": None,
                # 以下三项与线上 routes.py:1236-1259 同口径，否则生成分布与线上不同：
                # sampling 是按角色配的采样覆盖（温度等），空 dict 会退回全局默认
                "sampling": _sampling_for(character),
                # 后历史指令：线上在历史之后重钉一次角色防漂移；评测无历史，scan_text 传空历史
                "post_history_directive": _build_post_history_directive(
                    character, query=request.query,
                    scan_text=_compose_lorebook_scan_text(request.query, []),
                ),
                "enable_verification": getattr(character, "enable_verification", False),
                # agent 档也能关图谱：no_graph 走的是非 agent 分支（为了和 full 同口径对比），
                # 这里留着是为了以后能测「线上链路关掉图谱」长什么样
                "graph_enabled": False if no_graph else None,
                # 单轮题 eval_history 为空 → 与线上「首轮无历史」一致；
                # 多轮题带上前几轮 → 走线上同一套 build_history_aware_query + 历史注入
                "user_memory": "",
                "episode_memory": "",
                "route_history": [],
                "retrieved_docs": [],
                "analysis": "",
                "final_answer": "",
                "code_result": "",
                "verification": "",
                "next_agent": None,
                "error": None,
                "retrieval_trace": None,
                "info_gap_questions": None,
            }
            result = await run_chat_agent(agent_state)
            docs = result.get("retrieved_docs") or []
            ctxs = [
                _stitch_agent(d.page_content or "", d.metadata or {})[0]
                for d in docs
            ]
            routes = result.get("route_history") or []
            print(f"[Eval Query][agent] 检索 {len(docs)} 段 | route 记录 {len(routes)} 条")
            return {
                "answer": result.get("final_answer", "") or result.get("analysis", ""),
                "contexts": ctxs,
                "doc_map": result.get("doc_map") or [],
                "analysis": (result.get("analysis") or "")[:500],
                "retrieval_trace": result.get("retrieval_trace") or {},
                "route_history": routes,
                "retrieved": len(docs),
                # 这次请求调了几次检索工具：1 次 = 只查了一轮，>1 = 又追加查了
                "retrieval_calls": result.get("retrieval_calls", 0),
                # 每次工具调用的检索式（模型自己拟的）与新增条数，诊断「为什么再查一次」
                "retrieval_queries": result.get("retrieval_queries") or [],
            }

        from langchain_core.documents import Document
        from src.retrieval.embedder import get_embedder
        from src.retrieval.advanced_search import advanced_retrieval
        from src.retrieval.trace import RetrievalTrace

        # ---- 1. 高级检索：向量 + BM25，RRF 融合后两段式选人 ----
        embedder = get_embedder()

        client = get_chroma_client()

        collection_name = character.chroma_collection  # e.g. "persona_jung"
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # ---- 历史感知检索 ----
        # advanced_retrieval 只认一个 question 字符串，不知道历史——补指代是
        # retrieve_documents 的职责，这里直接调它就把那一层绕过了。
        # 后果很具体：多轮题里「它和因果律什么关系」这种问句，检索器拿不到「它」指谁，
        # 只能靠字面去撞，向量和 BM25 都会捡回一堆噪声。
        # 所以多轮时必须先补全再检索，与线上 chat_agent 走同一份 build_history_aware_query。
        question = request.query
        if eval_history and getattr(persona_chat_config, "history_aware_retrieval", False):
            from framework.chat_agent import build_history_aware_query
            question = await build_history_aware_query(request.query, eval_history[-2:])
            print(f"[Eval Query] 历史感知检索：{len(eval_history)} 轮历史 → {len(question)} 字符检索式")

        # 执行高级检索（条数与主链路 retrieve_documents 保持一致：
        # RRF 前 3 直通 + 尾部 7 精排选 3 = 注入 6 条完整段落）
        # trace 只在评测端点启用：把每一路召回名次带出来，供离线脚本做
        # 「这个配置为什么没赚分」的归因；生产路径不传，采集分支全部跳过。
        trace = RetrievalTrace(question=question, character=character_id)
        # 基线模式：关掉 BM25、融合与精排，只用向量取前 6 条。
        # anchor_k 只在精排开启时有意义，这里一并归零，避免留下「直通 3 条」的痕迹。
        vector_only = mode == "vector_only"
        retrieved_docs, contexts = await advanced_retrieval(
            question=question,
            collection=collection,
            top_k=6,
            use_bm25=not vector_only,
            use_rerank=not vector_only,
            anchor_k=0 if vector_only else settings.rerank_anchor_k,
            trace_out=trace,
        )

        # 与 _build_context 同口径：断句的块在注入时会被补上续接句，判官看到的
        # contexts 必须是同一份文本，否则「上下文精确度」量的是模型没见过的版本。
        from src.retrieval.stitch import with_continuation as _stitch
        contexts = [
            _stitch(d.page_content or "", d.metadata)[0]
            for d in retrieved_docs
        ]

        # ---- 1.5 知识图谱增强（与主链路 retrieve_documents 同口径）----
        # 此前评估端点直接调 advanced_retrieval，完全绕过主链路的图谱门——
        # 荣格图谱建成后的首轮"图谱增强版评测"跑了几题才发现测的还是无图谱基线。
        # 这里复刻 chat_agent 的三信号触发 + 证据文档并入（评估无轻量通道，省略 not light_retrieval）
        graph_used = False
        # 图谱侧轨迹：即便没触发也要留结构（triggered=False + 原因），
        # 「为什么这题没走图谱」和「走了图谱但没命中」是两种完全不同的失败。
        graph_trace = {
            "triggered": False, "reason": "", "available": False,
            "matched": 0, "seeds": [], "edges": 0, "evidence": 0, "added": 0,
        }
        # graph_exists 必须在条件里就用，所以提到 if 之前导入。
        # 此前它只在 if 内部 import，图谱开关为真时直接 NameError，
        # 整条端点挂掉、answer 变成 "ERROR: name 'graph_exists' is not defined"。
        from src.retrieval.knowledge_graph import graph_exists as _graph_exists

        if settings.graph_rag_enabled and _graph_exists(collection.name) and not vector_only and not no_graph:
            try:
                from src.retrieval.knowledge_graph import (
                    retrieve_graph_context,
                    should_trigger_graph_retrieval,
                )
                from src.retrieval.advanced_search import _get_doc_id

                trigger, reason = should_trigger_graph_retrieval(
                    request.query, retrieved_docs, collection.name,
                )
                graph_trace["triggered"] = trigger
                graph_trace["reason"] = reason
                if trigger:
                    graph_used = True
                    g_ctx, g_docs = await retrieve_graph_context(
                        request.query, collection,
                        trace_out=graph_trace,
                    )
                    if g_docs:
                        existing = {_get_doc_id(d.page_content) for d in retrieved_docs}
                        added_docs = []
                        for d in g_docs:
                            did = _get_doc_id(d.page_content)
                            if did not in existing:
                                retrieved_docs.append(d)
                                existing.add(did)
                                added_docs.append(d)
                        if added_docs:
                            # 证据文档与主链路一样进生成上下文，也要进 judge 可见的 contexts
                            contexts.extend(d.page_content for d in added_docs)
                            graph_trace["added"] = len(added_docs)
                            print(f"[Eval Query] 触发知识图谱增强（{reason}），并入 {len(added_docs)} 条证据")
                    else:
                        print(f"[Eval Query] 图谱已触发（{reason}）但无命中")
                else:
                    print(f"[Eval Query] 文本检索质量达标，跳过知识图谱（{reason}）")
            except Exception as ge:
                print(f"[Eval Query] 知识图谱检索失败，跳过: {ge}")

        trace.graph = graph_trace

        print(f"[Eval Query] 高级检索到 {len(retrieved_docs)} 条相关文档（图谱{'已用' if graph_used else '未用'}）")

        # ---- 2. 分析 ----
        from framework.analysis_agent import analysis_agent
        from src.core.state import AgentState

        state: AgentState = {
            "query": request.query,
            "session_id": "eval",
            "retrieved_docs": retrieved_docs,
            "retrieval_trace": trace,
            "analysis": "",
            "code_result": "",
            "verification": "",
            "final_answer": "",
            "history": eval_history,
            "route_history": [],
            "next_agent": None,
            "error": None,
            # 评估要测的是线上真实行为，故同样走酒馆式装配（人设+性格+场景+世界书+示例）
            "character_role_prompt": build_character_prompt(character, query=request.query),
            "stream_callback": None,
            "info_gap_questions": None,
        }

        analysis_result = await analysis_agent(state)
        analysis = analysis_result.get("analysis", "")

        # ---- 3. 直接用分析结果作为回答（避免二次生成引入幻觉）----
        # analysis_agent 已有严格 prompt 要求基于参考资料，无需再调 _generate_direct_response
        answer = analysis

        return {
            "answer": answer,
            "contexts": contexts,  # 返回全部上下文，确保 judge 能完整评估
            "analysis": analysis[:500],
            # 多轮时实际用于检索的补全式查询（单轮为空），归因「是指代没补对还是召回没做好」
            "retrieval_question": question if question != request.query else "",
            # 过程记录：判官看不到，只给离线归因脚本吃
            "retrieval_trace": trace.to_dict(),
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"answer": f"ERROR: {str(e)}", "contexts": [], "analysis": "", "retrieval_trace": {}}
