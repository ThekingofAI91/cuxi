"""
Chat Agent —— 一对一对话的唯一执行体。

命名（2026-11-17 由 supervisor_agent 改名）：
    它不是 supervisor。supervisor 的语义是"调度多个 worker"，而这里从进门到出门
    只有一个执行体：模型自己持有检索工具，自己决定这轮查不查，最后自己把回答写完，
    全程没有任何 agent 被它路由。叫 supervisor 会被追问"你底下管着几个人"，
    而答案是零个人——所以按"它到底在做什么"叫 chat_agent。

架构定性（2026-09-30，取代 tool_agent 两段式）：
    chat_agent 不再只是"纯规则路由 + 把检索外包给 tool_agent"，
    而是本项目唯一的真 agent：**检索工具由它自己持有**，
    "这轮要不要查、查多深"由模型在生成过程中决定，代码只负责执行并回填原文。
    判据来自 Anthropic《Building Effective Agents》——
    Workflow = 路径由代码预定义；Agent = LLM 运行时决定流程与工具调用。

分档不再按分区走两条路，而是由工具的 strong 参数承担：
    strong=True  → 强检索：向量/BM25 混合召回 + RRF 头部直通 + 尾部精排 +
                   知识图谱增强，6 条完整段落（RRF 前 3 直通 + 尾部精排选 3，
                   每条 ~1000 字不截断），带来源与章节，正文标 [n] 供前端渲染出处。
    strong=False → 轻量检索：只做向量+BM25 召回 top-3，作为"模糊印象"，
                   不带来源标注——说出"根据《xxx》第三章"正是娱乐区要压掉的 AI 味。
    模型按请求性质自己选；工具描述里带本区的倾向提示（教育区偏 true，娱乐区偏 false），
    所以合并路由不会把娱乐区拖进全管线。

成本边界（面试要能报数）：
    模型直答 = 1 次 LLM 往返；模型请求检索 = 2 次（1 次决策带生成 + 1 次依资料作答）。
    开启历史感知且有可用背景预算时，检索前额外调用 1 次 LLM 提炼相关历史。
    轮数上限 = tool_max_rounds + 1，最后一轮不带工具，逼出答案而不是继续要资料。

进度事件：
    on_stage 收到的名字是 chat_agent / retrieval_agent，
    前端 AGENT_STEP_LABELS（frontend/assets/js/chat.js）有对应中文文案；
    旧值 supervisor 保留同名映射，历史会话的 route_history 才不会显示空白。

文件内容：
    本文件同时容纳执行体与它调用的检索实现（retrieve_documents，原
    framework/retrieval_agent.py，2026-10-02 并入）——检索只被 search_library
    一个调用方使用，拆文件反而让"工具 → 实现"这条线断在两个文件里。
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Awaitable, Callable, Optional

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field
from openai import APITimeoutError

from framework.prompt_budget import PromptBudget, PromptBudgetError, message_tokens
from src.core.config import settings
from src.core.llm import LLMEmptyResponseError, ainvoke_nonempty, get_chat_llm
from src.core.llm_budget import LLMBudgetExceeded
from src.core.logger import stage_mark
from src.core.state import AgentState
from src.retrieval.knowledge_graph import graph_exists


SEARCH_TOOL_NAME = "search_library"

StageCallback = Optional[Callable[[str], Awaitable[None]]]

# 工具描述是这套设计的真正载体——模型对工具的理解完全来自这段文字。
# 所以"什么时候用 / 什么时候不用 / strong 怎么填"必须写具体、给正反例、给判据，
# 只写"检索资料库"这种功能描述，模型会把它当成万能工具（连"你好"都去查一次）。
SEARCH_TOOL_DESCRIPTION = """查询这位人物相关的原著与背景资料库，返回可引用的原文片段。

两个检索式要分别填，分工不同：

query（自然问句）——只喂语义检索。用完整问句写清你要查什么、从哪个角度问。
  好例子：「王阳明为什么反对只在静坐上求定？」
  坏例子：「王阳明 静坐 事上磨 关系」——这是把关键词塞进问句框，语义检索读不下去。
  语义检索认的是句子，问得越像人话，越容易捞到意思相近但用词不同的段落。

keywords（空格分词）——只喂字面检索。挑人名、书名、原文里的独特词、年份、专有名词。
  好例子：「王阳明 静坐 事上磨 传习录」
  用在：要精确命中某句原话、某个年份、某个只有这个人会用的词。
  可留空——留空时两路都用 query。

为什么要分开：同一件事，问句版和关键词版捞到的段落往往不一样（问句能捞到意思相近但
用词不同的，关键词能捞到字面精确的），两路融合才不容易漏。

strong 怎么填：
- true（强检索）：走完整检索管线，返回 6 条带来源与章节的完整段落（每条 ~1000 字），回答需要在句末标 [n]。
  用在：得落到原话、具体事实、数字、年份、书名、人名上才站得住的问题。
- false（轻量检索）：只做一轮向量+关键词召回 top-3，作为模糊印象返回，不标来源。
  用在：只是聊到某个话题、想要一点背景底色，不需要逐句可溯源。

应该用它：
- 用户询问他的思想、主张、观点、著作内容、生平经历、他说过的话
- 回答需要真实凭据：原文原话、具体事实、数字、年份、人名、书名、地名
- 用户在追问某个概念（"你怎么看""你为什么这么讲"），需要落到本人原话上才站得住
- 用户提到"你写过""你书里说过"这类需要核对原文的说法

不该用它：
- 寒暄、问候、道谢、告别、安慰、情绪回应（"你好""谢谢""我最近很难过"）
- 纯粹的语气回应、附和、玩笑、复述（"哈哈""原来如此""是吗""有道理"）
- 只是想继续聊天、拉家常，或是问你现在的心境、感受
- 上一轮刚查过资料，这一轮只是接着刚才的话头往下说

判断标准：这句话要答得可信，是不是非有"凭据"不可？是，就查；只是"说句话"，就别查。
查到资料就用里面的原文与说法支撑回答；没查到就直说想不起来了，不要编造出处。"""

# 检索强度只按问题本身判断，不按分区。分区只影响资料怎么呈现（带不带来源），
# 不决定「该不该查、查到多深」，也不决定能写多长。
_SEARCH_HINT = """

【什么时候用哪种强度】只看问题本身，不看角色属于哪个区：
- 事实类问题（他的经历、言论、观点、作品，或某个说法是什么意思）：strong=true，走完整管线。
- 只想补一点背景、不需要逐句可溯源：strong=false。
- 纯寒暄、附和、玩笑：不调本工具。"""

# 检索纪律：挂在 system 的最后一条（人设、历史、后历史指令之后、用户提问之前），
# 专治「我以为我知道」。2026-12-01 全量评测里 9 道 0 检索题全是峰哥 / 张雪峰，
# 模型凭记忆直接答、语料一次没碰：忠实度 2.0、上下文精确度 1.0，五维合计只有 13.25。
# 光在工具描述里写「应该用它」不够——工具描述是"可选菜单"，system 末尾才是"规矩"。
_AGENT_SEARCH_DISCIPLINE = """【检索纪律】
动笔之前先查一次资料库，这是硬性要求，不是建议。
- 问题涉及这位人物的经历、言论、观点、作品，或问某个说法是什么意思，先调用 search_library。
- 用户带着情绪或困境来问怎么办、该不该、是不是：也要先查。这类问题最容易滑向通用建议，
  而用户要的是这个人的判断——论据必须落在他的原话上，不是你自己的心理学常识。
- 不要用你记忆里的印象代替语料。这些人的话在网上有大量转述与误传，你记住的版本很可能是错的；
  越是当代人物，越容易把段子和二次解读当成原话。
- 就算你确信自己知道答案，也要先查——查完发现与印象一致，再照常回答。
- 只有纯寒暄（打招呼、道谢、告别）可以不查。"""

# 回答长度上限：全角色统一。分区只决定资料怎么呈现（带不带来源），不决定能写多长。
_MAX_ANSWER_TOKENS = 3200


# ============================================================
# 检索实现（原 framework/retrieval_agent.py，2026-10-02 并入）
# ============================================================
# 与 HTTP 层（/persona/eval_query）共用 src.retrieval.advanced_search.advanced_retrieval，
# 避免两套检索逻辑不一致。
#
# 修复记录（优化十八，搬迁时保留）：
# - 旧实现 collection.get() 全量拉取文档，触发 ChromaDB 内部 SQLite
#   "too many SQL variables" 错误（SQLITE_MAX_VARIABLE_NUMBER），检索链路一直失败；
# - 旧 vector_search 会对全部文档重新 embedding（本地模型推理，几万条极慢）；
# - advanced_search 内部已分页拉取文档，并使用 ChromaDB 原生向量查询（入库时已存向量）。

# 检索查询总预算包含相关背景、分隔标签和当前问题。先给当前问题预留空间，
# 剩余空间交给 LLM 摘要最近两轮，不再拼接历史原文或截取助手回答开头。
_QUERY_CHAR_BUDGET = 450


def _bounded_query(query: str) -> str:
    """摘要不可用时保留当前问题；超长问题同时保留开头与末尾提问。"""
    if len(query) <= _QUERY_CHAR_BUDGET:
        return query
    separator = "\n…\n"
    head_chars = (_QUERY_CHAR_BUDGET - len(separator)) // 2
    tail_chars = _QUERY_CHAR_BUDGET - len(separator) - head_chars
    return query[:head_chars] + separator + query[-tail_chars:]


async def build_history_aware_query(query: str, recent: list[tuple[str, str]]) -> str:
    """LLM 提炼与当前问题有关的背景再拼接，总长度硬限制为 450 字符。

    当前问题在预算内时原文保留。问题本身超长时由 LLM 压成检索问题，
    仅改变检索输入，回答用的用户问题仍由 build_direct_messages 完整注入。
    """
    recent = recent[-2:]
    prefix, separator = "相关背景：", "\n当前问题："
    summary_budget = _QUERY_CHAR_BUDGET - len(prefix) - len(separator) - len(query)
    compact_query = len(query) > _QUERY_CHAR_BUDGET
    if not compact_query and (not recent or summary_budget <= 0):
        return query

    if compact_query:
        output_budget = _QUERY_CHAR_BUDGET
        instruction = f"""结合最近对话理解当前问题，把当前问题压缩成一个可独立检索的问题。
只保留当前问题的核心意图、限定条件，以及消解指代所需的背景。
必须保留关键概念、人名、书名、数字和日期，不得编造事实，不要回答问题。
只输出检索问题，不要解释，严格控制在 {output_budget} 字符以内。"""
    else:
        output_budget = summary_budget
        instruction = f"""为知识库检索提炼最近对话中与当前问题直接有关的背景。
识别当前问题里的“它”“那个”“这”等指代，保留对应的具体概念和必要关系。
忽略寒暄、无关话题和重复讨论；不要复述当前问题，也不要回答问题。
必须原样保留必要的人名、书名、数字和日期，不得编造事实。
只输出背景摘要，不要标签或解释，严格控制在 {output_budget} 字符以内。
若没有相关背景，输出空字符串。"""

    context = json.dumps({
        "最近对话": [{"用户": q, "助手": a} for q, a in recent],
        "当前问题": query,
    }, ensure_ascii=False)
    try:
        llm = get_chat_llm(
            temperature=0.1,
            max_tokens=max(64, output_budget * 2),
            request_timeout=settings.history_query_summary_timeout,
            max_retries=0,
        )
        response = await asyncio.wait_for(
            ainvoke_nonempty(llm, [("system", instruction), ("user", context)], attempts=0),
            timeout=settings.history_query_summary_timeout,
        )
        summary = (response.content or "").strip()
        if not summary or summary == '""':
            return _bounded_query(query)
        # 字符数由代码兜底；正常问题只截摘要，不截当前问题。
        summary = summary[:output_budget]
        if compact_query:
            return summary
        return prefix + summary + separator + query
    except Exception as e:
        print(f"[Retrieval] 相关历史摘要不可用，回退当前问题: {e}")
        return _bounded_query(query)


async def retrieve_documents(
    query: str,
    history: list[tuple[str, str]] | None = None,
    strong: bool = True,
    collection_name: str | None = None,
    graph: bool | None = None,
    keywords: str | None = None,
) -> tuple[list, bool, str]:
    """执行高级混合检索，返回 (检索到的文档, 是否并入了知识图谱证据, 错误信息)。

    检索力度就一个字：strong。True → 全管线；False → 轻量 top-3。
    "这轮不检索"不由本函数的参数表达——那正是"调用方根本不调 search_library
    这个工具"本身（省掉一整次 LLM 往返，比传开关进来再返回空更划算）。

    collection_name 缺省时取当前场景的语料库（一对一、HTTP 评测路径即如此）；
    圆桌的发言者各有自己的语料库，由代码强制传入——两者共用同一条强检索管线，
    差别只在"查哪个库、由谁决定触发"（一对一由模型决定，圆桌由代码决定）。

    keywords：BM25 路专用的关键词串（模型自己给的空格分词）。缺省时两路都用 query。
    给关键词串不是"多查一次"，而是让两路各拿自己最擅长的输入——向量吃自然句，
    BM25 吃字面词，融合照旧在同一个坐标系里做。

    异常一律在内部消化（返回空结果 + 错误串），不向上抛：
    检索失败不该炸掉整条回答链路，调用方按"没查到"继续走即可。
    """
    history = history or []
    light_retrieval = not strong

    try:
        # ---- 1. 定位语料库：优先用调用方指定的，否则取当前场景 ----
        from framework.runtime import get_scene_config, get_chroma_client
        config = get_scene_config()
        if not collection_name:
            collection_name = getattr(config, 'chroma_collection', 'persona_jung') if config else 'persona_jung'

        client = get_chroma_client()
        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        count = collection.count()
        if count == 0:
            print("[Retrieval] 文档库为空，请先上传文档")
            return [], False, ""

        # ---- 2. 高级检索（向量 + BM25 + 重排序）----
        from src.retrieval.advanced_search import advanced_retrieval

        # 注入条数与每条长度是一对：6 条 × ~1100 字完整段落 ≈ 6.6K 字。
        # 2026-10-20 起不再是「整池精排后取 5」，而是「RRF 前 3 条直通 + 尾部 7 条精排选 3」
        # （anchor_k），理由见 config.rerank_anchor_k 与 advanced_search.py Step 5。
        # 条数与每条长度都要跟 HTTP 层 /persona/eval_query 以及
        # SEARCH_TOOL_DESCRIPTION 的文案保持一致。
        top_k = 6

        # 轻量检索（工具 strong=false）：跳过 Cross-Encoder 重排、跳过知识图谱，
        # 用检索问题做向量+BM25 召回 top-3 作为软背景（不引用）。
        if light_retrieval:
            top_k = 3
            print(f"[Retrieval] 轻量召回（strong=false）：跳过重排/图谱，top_k={top_k}")

        # ---- 历史感知检索 ----
        # 场景开启 history_aware_retrieval 时，先摘要最近两轮的相关背景，
        # 再拼当前问题。补出来的这份只给向量路和精排用（它们要吃完整语义）；
        # BM25 路优先用模型自己给的关键词串——历史背景拼进去只会稀释字面命中。
        question = query
        if config and getattr(config, 'history_aware_retrieval', False):
            question = await build_history_aware_query(query, history[-2:])
            print(f"[Retrieval] 历史感知检索（相关背景摘要 + 当前问题，{len(question)} 字符）")
        if keywords:
            print(f"[Retrieval] BM25 分路输入: {keywords[:60]}")

        retrieved_docs, _contexts = await advanced_retrieval(
            question=question,
            collection=collection,
            top_k=top_k,
            # rerank_enabled=False 是部署级降配（低内存机器）：强检索也跳过精排，
            # 但 top_k 仍是 6、anchor_k 归零——只有「排序」降级，「注入多少」不变。
            use_rerank=not light_retrieval and settings.rerank_enabled,
            anchor_k=0 if (light_retrieval or not settings.rerank_enabled) else settings.rerank_anchor_k,
            keyword_query=keywords,
        )
        print(f"[Retrieval] 高级检索召回 {len(retrieved_docs)} 条")

        # ---- 3. 知识图谱 RAG 增强（GraphRAG）----
        # 触发判据只有一条，而且是语义的：查询命中的图谱实体没有被文本结果覆盖，
        # 也就是文本检索漏掉了概念关联。历史两条阈值（top rrf < 0.03、召回条数 < 3）
        # 都已删除——前者切的是来源类型不是相关性，后者在注入 5 条时永远走不到。
        # 实测教育区提问几乎都命中已知实体，所以图谱实际上接近常开（85/98 = 86.7%）；
        # 子图扩展耗时约 75ms（中位 19ms），相对 2.3s 的文本检索可忽略。
        # 图谱未构建或总开关关闭 → 静默降级，不影响原混合检索。
        # graph=False 是评测用的强制关闭（no_graph 档做 A/B），None 表示跟总开关走。
        graph_used = False
        graph_on = settings.graph_rag_enabled if graph is None else bool(graph)
        if graph_on and graph_exists(collection.name) and not light_retrieval:
            try:
                from src.retrieval.knowledge_graph import (
                    retrieve_graph_context,
                    should_trigger_graph_retrieval,
                )
                from src.retrieval.advanced_search import _get_doc_id

                trigger, reason = should_trigger_graph_retrieval(
                    question, retrieved_docs, collection.name,
                )
                if trigger:
                    graph_used = True
                    g_ctx, g_docs = await retrieve_graph_context(
                        question, collection,
                    )
                    if g_docs:
                        existing = {_get_doc_id(d.page_content) for d in retrieved_docs}
                        added = 0
                        for d in g_docs:
                            did = _get_doc_id(d.page_content)
                            if did not in existing:
                                retrieved_docs.append(d)
                                existing.add(did)
                                added += 1
                        if added:
                            print(f"[Retrieval] 触发知识图谱增强（{reason}），并入 {added} 条证据")
                    else:
                        print(f"[Retrieval] 图谱已触发（{reason}）但无命中")
                else:
                    print(f"[Retrieval] 跳过知识图谱（{reason}）")
            except Exception as ge:
                print(f"[Retrieval] 知识图谱检索失败，跳过: {ge}")

        await _log_retrieved(retrieved_docs)
        return retrieved_docs, graph_used, ""

    except Exception as e:
        print(f"[Retrieval] 检索过程中出错: {e}")
        return [], False, str(e)


async def _log_retrieved(docs: list) -> None:
    """打印检索结果摘要（调试用，检索力度的分档由调用方的 strong 参数决定）"""
    for i, doc in enumerate(docs):
        score = doc.metadata.get("rrf_score", 0.0)
        heading = doc.metadata.get("heading", "未知章节")
        source = doc.metadata.get("source", "未知来源")
        stype = doc.metadata.get("source_type", "unknown")
        print(f"  [{i+1}] rrf={score} | [{stype}] {source} | {heading}")


class SearchQuery(BaseModel):
    """search_library 的入参"""

    query: str = Field(
        description="自然问句：写清要查什么、从哪个角度问。只喂语义检索，"
        "不要把关键词堆进来。例：王阳明为什么反对只在静坐上求定？"
    )
    keywords: str = Field(
        default="",
        description="空格分词的关键词串，只喂字面检索（BM25）。挑人名、书名、原文里的独特词、年份。"
        "例：王阳明 静坐 事上磨 传习录。可留空，留空时两路都用 query。",
    )
    strong: bool = Field(
        default=True,
        description="检索力度。true=强检索（全管线 6 条完整段落、带来源，正文需标 [n]）；"
        "false=轻量检索（top-3 模糊印象、不标来源）。判断标准见工具说明。",
    )


def build_search_tool(
    sink: dict,
    history: list | None = None,
    on_retrieval: StageCallback = None,
    graph: bool | None = None,
    result_fits: Callable[[str, bool], bool] | None = None,
) -> StructuredTool:
    """构造 search_library 工具。

    工具是一层闭包，需要感知本轮请求的上下文（对话历史用于指代消解），
    所以按请求现场构造，不做全局单例。

    Args:
        sink: 结果收集容器，检索到的文档写进 sink["docs"]、sink["graph_used"]。
            不把 Document 对象塞进 ToolMessage（那会变成一大坨字符串再被模型复述），
            而是留在进程内交回调用方，模型只看渲染后的文本。
        on_retrieval: 进度回调——检索真正要跑之前触发一次，前端据此显示"翻查原著"。
    """

    description = SEARCH_TOOL_DESCRIPTION + _SEARCH_HINT

    async def _search(query: str, keywords: str = "", strong: bool = True) -> str:
        if on_retrieval is not None:
            await on_retrieval("retrieval_agent")

        docs, graph_used, error = await retrieve_documents(
            query,
            history=history or [],
            strong=strong,
            graph=graph,
            keywords=(keywords or "").strip() or None,
        )

        # 逐次记录：模型这一轮自己拟的检索式长什么样、查回来多少条、其中多少是新的。
        # 实测两次检索只有 9.2% 的块重复，到底是「换了角度问」还是「换了措辞问」，
        # 只有把 query 和新增条数一起留下才答得出来。
        _prev = list(sink.get("docs") or [])
        _prev_keys = {(d.page_content or "")[:200] for d in _prev}
        _new_n = sum(1 for d in docs if (d.page_content or "")[:200] not in _prev_keys)
        sink.setdefault("queries", []).append({
            "query": query,
            "keywords": keywords or "",
            "strong": bool(strong),
            "returned": len(docs),
            "new": _new_n,
        })

        # ★编号在证据进入模型时分配一次，之后谁都不许再重编：
        # 模型看到的 ToolMessage、前端 doc_map、判官清单共用 sink["doc_map"] 这一份。
        # 旧实现每批检索各自从 [1] 起编（_build_context 每次从零数），而 routes 层
        # 又对累计 docs 重新编号，第二批的 [1] 被改成 [7]，正文角标就打开了另一份资料。
        _start = _count_injected(sink.get("doc_map"))

        if error:
            print(f"[Chat Agent] search_library 检索出错: {error}")
            return "资料库暂时查不到内容。请凭你自己的记忆与判断回答，不要编造具体出处。"
        if not docs:
            print("[Chat Agent] search_library 无命中")
            return "资料库里没有查到相关内容。请凭你自己的记忆与判断回答，不要编造具体出处。"

        def render(selected):
            return render_docs_for_tool(selected, strong=strong, start=_start)

        if result_fits is not None:
            docs, result = _fit_evidence(docs, render, result_fits)
        else:
            result = render(docs)
        if not result:
            return "本轮没有可装入上下文的检索资料，请勿编造出处。"

        sink["docs"] = _prev + docs
        sink["graph_used"] = bool(sink.get("graph_used")) or (
            graph_used and any((d.metadata or {}).get("kg_inferred") for d in docs)
        )
        if strong:
            _register_doc_map(sink, docs)
        print(f"[Chat Agent] search_library 注入 {len(docs)} 条（strong={strong}）")
        return result

    return StructuredTool.from_function(
        coroutine=_search,
        name=SEARCH_TOOL_NAME,
        description=description,
        args_schema=SearchQuery,
    )


def _fit_evidence(docs: list, render, fits) -> tuple[list, str]:
    """按检索顺序装完整证据块。空间紧张时允许证据借用最近一轮历史的额度。"""
    selected, result = [], ""
    for doc in docs:
        candidate = render([*selected, doc])
        if candidate and fits(candidate, True):
            selected.append(doc)
            result = candidate
    if not selected:
        for doc in docs:
            candidate = render([doc])
            if candidate and fits(candidate, False):
                return [doc], candidate
    return selected, result


def _count_injected(doc_map: list | None) -> tuple[int, int]:
    """已登记进清单的（正文块数, 推断块数），作为下一批的起始编号。"""
    plain = sum(1 for d in doc_map or [] if d.get("kind") != "infer")
    infer = len(doc_map or []) - plain
    return plain, infer


def _register_doc_map(sink: dict, docs: list) -> None:
    """把本批证据按顺序登记进 sink["doc_map"]，编号接着已登记的往下排。"""
    from src.api.doc_refs import build_doc_map

    plain, infer = _count_injected(sink.get("doc_map"))
    sink["doc_map"] = list(sink.get("doc_map") or []) + build_doc_map(docs, start=(plain, infer), include_text=True)


def render_docs_for_tool(docs: list, strong: bool = True, start: tuple[int, int] = (0, 0)) -> str:
    """把检索结果渲染成回填给模型的 ToolMessage 文本。

    start：本批之前已经注入的（正文块数, 推断块数），原样转给 _build_context——
    同一轮第二次强检索从 (6, 0) 起，模型看到的就是 [7]..[12]，与第一批的 [1]..[6]
    共用一套序列。编号在证据进入模型时定死，前端 doc_map 与判官清单都按这一份对齐。

    话术跟着**检索力度**走，而不是跟着分区走——力度决定"这批资料有多可信"：
    - 强检索：资料是"参考资料"，必须带【引用标注】规则。这条规则原本挂在
      "参考资料"系统提示里，工具化之后资料是作为工具返回值进来的，
      规则不跟着走模型就不会标 [n]，前端的引用出处折叠区（判据是正文含 [n]）会整块消失。
    - 轻量检索：资料只是"模糊印象"，不能出现来源痕迹——说出"根据《xxx》"
      正是娱乐区要压掉的 AI 味。
    """
    from framework.analysis_agent import _build_context, _build_light_context

    if not strong:
        body = _build_light_context(docs)
        return f"【你记得的事】\n{body}" if body else ""

    body = _build_context(docs, start=start)
    return f"""以下是检索到的资料，两套编号不可混用。

【引用标注】
- `[n]` = 原文片段（[1]..[N]）：关键论断、概念解释、事实与数字，在句末标注所依据的编号（如 [2]）；
  一个论断依据多条可并列（如 [1][3]）；延伸推理部分不标注。
- `[Gk]` = 知识图谱推断（[G1]..[Gk]）：是三元组归纳出的关系，不是人物原话。
  用到它时必须写成「从……的关系可以推断」「由此脉络看」这类语气，禁止写成"某某说""原著写道"，
  也不得用 [n] 的编号去指它。

{body}"""


def _collect_tool_calls(chunk: Any, pending: dict) -> None:
    """把流式 chunk 里的 tool_call 增量拼进 pending（按 index 归并）。

    OpenAI 兼容接口的工具调用是增量下发的：函数名、参数 JSON 会分多个 chunk
    陆续到达，必须按 index 累积拼接，不能只看单个 chunk。
    """
    for tc in getattr(chunk, "tool_call_chunks", None) or []:
        idx = tc.get("index")
        if idx is None:
            idx = 0
        slot = pending.setdefault(idx, {"name": "", "args": "", "id": ""})
        if tc.get("name"):
            slot["name"] += tc["name"]
        if tc.get("args"):
            slot["args"] += tc["args"]
        # id 用覆盖而不是拼接：多数上游在首个 chunk 给全量 id，重复追加会拼坏
        if tc.get("id"):
            slot["id"] = tc["id"]


def _finalize_tool_calls(pending: dict) -> list[dict]:
    """把累积结果整理成 langchain 的 tool_calls 格式"""
    calls = []
    for idx in sorted(pending):
        slot = pending[idx]
        name = (slot.get("name") or "").strip()
        if not name:
            continue
        raw_args = (slot.get("args") or "").strip()
        try:
            args = json.loads(raw_args) if raw_args else {}
        except Exception:
            print(f"[Chat Agent] 工具参数 JSON 解析失败，按空参处理: {raw_args[:80]}")
            args = {}
        calls.append({
            "name": name,
            "args": args,
            "id": slot.get("id") or f"call_{idx}",
            "type": "tool_call",
        })
    return calls


async def _invoke_tool(tool: StructuredTool, call: dict) -> str:
    """执行模型请求的工具调用；任何异常都降级成一句人话回填，不让链路断掉"""
    if call["name"] != SEARCH_TOOL_NAME:
        return f"没有名为 {call['name']} 的工具，请直接回答。"
    try:
        return await tool.ainvoke(call["args"])
    except Exception as e:
        print(f"[Chat Agent] 工具执行失败: {e}")
        return "检索失败，暂时查不到资料。请凭你自己的记忆与判断回答，不要编造具体出处。"


# 空轮重试次数：与 src/core/llm.py 的空响应容错同一套思路。上游存在
# "HTTP 200 但什么都不吐"的空壳（本项目实测发生率随时段波动），
# 不重试这一轮就会交回空 analysis，把用户拖进下一段降级链路。
_EMPTY_ROUND_ATTEMPTS = 2


async def _stream_round(target, messages: list, stream_callback) -> tuple[str, list[dict], str]:
    """跑一轮流式生成，返回 (正文, 模型请求的工具调用, 结束原因)。

    这里不能直接复用 src/core/llm.py 的 astream_nonempty：它把"一个 token 都没产出"
    一律当失败重试，而工具轮天然可能整轮没有正文（模型直接吐一个 tool_call），
    会被误判成空壳，同一轮反复重试到把工具调用丢掉。
    判据因此改成"正文和工具调用都没有"才算空轮；且只在没往用户推过任何 token 时
    才重试——推过就说明上游是活的，重试会让同一段话出现两遍。
    """
    for attempt in range(_EMPTY_ROUND_ATTEMPTS + 1):
        texts: list[str] = []
        pending: dict = {}
        finish_reason = ""
        try:
            async for chunk in target.astream(messages):
                _collect_tool_calls(chunk, pending)
                # 记结束原因：finish_reason == "length" 说明被 max_tokens 截断，
                # 不是模型写完了。上游默认会先吐 reasoning，资料一多就把配额吃干。
                _fr = (getattr(chunk, "response_metadata", None) or {}).get("finish_reason")
                if _fr:
                    finish_reason = _fr
                text = getattr(chunk, "content", None)
                if text:
                    texts.append(text)
                    if stream_callback:
                        await stream_callback(text)
        except Exception as error:
            if texts or getattr(error, "status_code", None) == 429:
                raise  # 已经推给用户了，重来会重复
            if attempt >= _EMPTY_ROUND_ATTEMPTS:
                raise
            print(f"[Chat Agent] 本轮流式异常且无输出（第 {attempt + 1} 次），重试…")
            continue

        calls = _finalize_tool_calls(pending)
        if texts or calls:
            return "".join(texts), calls, finish_reason
        if attempt >= _EMPTY_ROUND_ATTEMPTS:
            return "", [], finish_reason
        print(f"[Chat Agent] 上游返回空轮（第 {attempt + 1} 次），重试…")
    return "", [], ""


async def run_chat_agent(
    state: AgentState,
    on_stage: StageCallback = None,
    *,
    on_prompt=None,
) -> dict[str, Any]:
    """一对一对话的完整编排：chat_agent 自己决定查不查、查多深，并生成回答。

    Args:
        state: 与图时代同构的输入 state（query / history / zone /
            character_role_prompt / stream_callback / sampling / ...）。
        on_stage: 可选的进度回调，参数是阶段名（chat_agent / retrieval_agent）。
            前端据此显示"判断该怎么回应""翻查原著"。不传则静默。

    Returns:
        final_answer / analysis / retrieved_docs / graph_used / route_history

    Raises:
        LLMEmptyResponseError: 上游持续空响应。抛出时保证尚未向用户推送任何 token，
            routes 层会把它转成 type:'error' 事件。
    """
    from framework.runtime import _EMPTY_UPSTREAM_MSG, build_direct_prompt

    query = state["query"]
    history = state.get("history", [])
    character_role_prompt = state.get("character_role_prompt", "")
    zone = state.get("zone", "education")
    stream_callback = state.get("stream_callback")
    session_id = state.get("session_id")
    route_history: list[str] = list(state.get("route_history") or [])

    # ---- 首字瀑布埋点：把原先单一的 first_token_ms 拆成四段 ----
    #   prompt_ms   = 进入编排 → 消息装配完成（本地，毫秒级）
    #   decide_ms   = 第 1 轮 LLM（带工具）耗时——模型在这里判断"要不要查、查多深"，通常无正文
    #   retrieve_ms = 工具实际执行（检索）的累计耗时（本地管线）
    #   prefill_ms  = 真正生成正文那一轮的 LLM 调用 → 首个 token 到达（上游 prefill + reasoning）
    # 四段之和 ≈ routes 层的 first_token_ms；若决策轮自己吐了正文，两段会重叠，
    # 那种情况下以 first_token_ms（从请求起点算的总首字）为准。
    _t_enter = time.perf_counter()
    _round_start = _t_enter            # 当前这一轮 LLM 调用的起点（prefill 的基准）
    _round_tokens: list[float] = []    # 本轮首个 token 的到达时刻
    _retrieve_ms = 0.0

    async def _timed_callback(token: str) -> None:
        """记下本轮首个 token 的到达时刻（供 prefill 计算），再原样转发给 routes 的流式回调。"""
        if not _round_tokens:
            _round_tokens.append(time.perf_counter())
        if stream_callback is not None:
            await stream_callback(token)

    async def _stage(name: str) -> None:
        if on_stage is not None:
            await on_stage(name)

    print(f"\n[Chat Agent] 收到问题（{len(query)} 字）")
    print(f"[Chat Agent] 分区: {zone} | 历史轮次: {len(history)}")

    await _stage("chat_agent")

    sink: dict = {"docs": [], "doc_map": [], "graph_used": False}
    tool_messages = []
    result_slot = None
    evidence_space = fixed_space = 0

    def result_cost(content: str) -> int:
        filled = result_slot.model_copy(update={"content": content})
        return message_tokens([filled]) - message_tokens([result_slot])

    def result_fits(content: str, keep_latest: bool) -> bool:
        return result_cost(content) <= (evidence_space if keep_latest else fixed_space)

    tool = build_search_tool(
        sink, history=history, on_retrieval=_stage,
        graph=state.get("graph_enabled"),
        result_fits=result_fits,
    )

    # with_fallback=False：必须拿裸 ChatOpenAI，with_fallbacks 返回的
    # RunnableWithFallbacks 不提供 bind_tools（见 src/core/llm.py 注释）
    _sampling = state.get("sampling") or {}
    _llm_kwargs: dict[str, Any] = {
        "with_fallback": False,
        "temperature": _sampling.get(
            "temperature", 0.8 if character_role_prompt else 0.6
        ),
        # 上限对所有角色一致，不再按分区限制长度——跟峰哥聊哲学也不该被 300 卡死。
        # 额度按「推理 + 正文」一起算：实测推理占 completion 的 67%（765 里 511），
        # 1600 下正文写到 780 字就撞顶；3200 能装下推理加一千多字正文。
        # max_tokens 只是上限、不是目标长度，模型写完自己会停，不产生额外费用。
        "max_tokens": _MAX_ANSWER_TOKENS,
    }
    for _k in ("top_p", "frequency_penalty", "presence_penalty", "seed"):
        if _sampling.get(_k) is not None:
            _llm_kwargs[_k] = _sampling[_k]

    try:
        # 所有轮次都保留推理：决策轮要想清楚「该不该查、查什么」，
        # 落笔轮要想清楚「这些资料怎么用」。关推理省下的是正文额度，
        # 代价是模型跳过判断直接写（实测同一道题从查 2 次变 0 次）。
        llm = get_chat_llm(**_llm_kwargs)
        llm_with_tools = llm.bind_tools([tool])

        base_budget = PromptBudget(settings.persona_context_tokens, _MAX_ANSWER_TOKENS)
        tool_budget = PromptBudget(
            settings.persona_context_tokens, _MAX_ANSWER_TOKENS, (convert_to_openai_tool(tool),)
        )

        def assemble_messages(use_tools: bool, *, fallback: bool = False):
            return build_direct_prompt(
                query,
                history=history,
                character_role_prompt=character_role_prompt,
                session_id=session_id,
                zone=zone,
                post_history_directive=state.get("post_history_directive"),
                user_memory=state.get("user_memory"),
                episode_memory=state.get("episode_memory"),
                persona_messages=state.get("persona_messages"),
                budget=tool_budget if use_tools else base_budget,
                agent_instruction="" if fallback else _AGENT_SEARCH_DISCIPLINE,
                tool_messages=[] if fallback else tool_messages,
            )

        can_use_tools = True
        try:
            prompt = assemble_messages(True)
        except PromptBudgetError:
            prompt = assemble_messages(False)
            can_use_tools = False
        stage_mark("prompt_ms", (time.perf_counter() - _t_enter) * 1000)

        rounds = max(1, int(getattr(settings, "tool_max_rounds", 2)))
        answer_parts: list[str] = []
        used_tool = False
        # 记录实际工具调用次数，装入的证据条数由每轮剩余预算决定。
        # 评测要按这个数分组（一次 vs 多次），看多检索到底赚不赚分。
        retrieval_calls = 0

        # 多跑一轮不带工具的收尾：轮次用满时资料已经拿到，必须逼出答案而不是继续要资料
        for round_idx in range(rounds + 1):
            use_tools = can_use_tools and round_idx < rounds
            target = llm_with_tools if use_tools else llm
            if on_prompt is not None:
                await on_prompt({"phase": "agent", "round": round_idx + 1, **prompt.preview()})
            _round_start = time.perf_counter()
            _round_tokens.clear()
            text, calls, finish_reason = await _stream_round(target, prompt.messages, _timed_callback)
            answer_parts.append(text)

            if round_idx == 0 and calls:
                # 第一轮就拿到工具调用 = 这一轮是"决策轮"（模型在判断要不要查）
                stage_mark("decide_ms", (time.perf_counter() - _round_start) * 1000)

            if not calls or not use_tools:
                # 这一轮不再要资料 = 就是产出正文的那一轮，此刻才能定性 prefill
                if _round_tokens:
                    stage_mark("prefill_ms", (_round_tokens[0] - _round_start) * 1000)
                if finish_reason == "length":
                    # 被 max_tokens 截断，不是模型写完了。流式下正文已经推给前端，
                    # 重试会让用户看到「半句 + 整段」两遍，所以这里只告警不重来。
                    print(f"[Chat Agent] 回答被 max_tokens 截断（本轮 {len(text)} 字），"
                          f"推理也吃这份额度，检查 _MAX_ANSWER_TOKENS 是否够")
                if not text.strip() and not answer_parts[:-1]:
                    print("[Chat Agent] 本轮重试后仍无任何输出，交给上层兜底")
                break

            next_uses_tools = round_idx + 1 < rounds
            exchange_start = len(tool_messages)
            tool_messages.append(AIMessage(content=text, tool_calls=calls))
            # 先为此批全部调用预留配对的 ToolMessage，再逐条分配实际证据。
            tool_messages.extend(ToolMessage(content="", tool_call_id=call["id"]) for call in calls)
            try:
                try:
                    prompt = assemble_messages(next_uses_tools)
                except PromptBudgetError:
                    next_uses_tools = False
                    prompt = assemble_messages(False)
            except PromptBudgetError:
                # 调用参数本身装不下时放弃这批，带已取得的资料收尾。
                del tool_messages[exchange_start:]
                can_use_tools = False
                prompt = assemble_messages(False)
                continue

            used_tool = True
            can_use_tools = next_uses_tools
            evidence_space = prompt.evidence_space()
            fixed_space = prompt.evidence_space(keep_latest=False)
            print(f"[Chat Agent] 第 {round_idx + 1} 轮：模型请求检索 {len(calls)} 次")
            for index, call in enumerate(calls, start=exchange_start + 1):
                result_slot = tool_messages[index]
                _t_tool = time.perf_counter()
                result = await _invoke_tool(tool, call)
                _retrieve_ms += (time.perf_counter() - _t_tool) * 1000
                retrieval_calls += 1
                cost = result_cost(result)
                if cost <= fixed_space:
                    tool_messages[index] = result_slot.model_copy(update={"content": result})
                    fixed_space -= cost
                    evidence_space -= cost
            prompt = assemble_messages(next_uses_tools)
        if _retrieve_ms:
            stage_mark("retrieve_ms", _retrieve_ms)

        answer = "".join(answer_parts).strip()
        docs = sink.get("docs") or []
        doc_map = sink.get("doc_map") or []
        print(f"[Chat Agent] 完成：检索 {len(docs)} 条，回答 {len(answer)} 字")

        # ---- 兜底：模型空手但资料已查到，别让检索白花钱 ----
        # 用同一份装配逻辑再生成一次（资料带进去），而不是走另一个节点，
        # 保证一对一只有一个生成者、一种人设口径。
        if not answer and docs:
            from framework.analysis_agent import _build_context, _build_light_context
            from framework.runtime import _generate_direct_response, render_direct_context

            # 兜底生成的编号从零开始重编（模型没看过前面的 ToolMessage），
            # 所以这一路的 doc_map 也必须是按同一顺序从零编的清单。
            direct_prompt = assemble_messages(False, fallback=True)
            render = _build_light_context if zone == "entertainment" else _build_context

            def fallback_fits(content, keep_latest):
                wrapped = [("system", render_direct_context(content, zone))]
                return message_tokens(wrapped) <= direct_prompt.evidence_space(keep_latest=keep_latest)

            docs, context = _fit_evidence(docs, render, fallback_fits)
            from src.api.doc_refs import build_doc_map
            doc_map = build_doc_map(docs, include_text=True) if zone != "entertainment" else []
            if context:
                print("[Chat Agent] 模型空手但有资料，带资料重生成一次")
                _round_start = time.perf_counter()
                _round_tokens.clear()
                answer = await _generate_direct_response(
                    query,
                    history,
                    character_role_prompt,
                    _timed_callback,
                    session_id=session_id,
                    context=context,
                    max_tokens=_MAX_ANSWER_TOKENS,
                    zone=zone,
                    post_history_directive=state.get("post_history_directive"),
                    sampling=state.get("sampling"),
                    user_memory=state.get("user_memory"),
                    episode_memory=state.get("episode_memory"),
                    persona_messages=state.get("persona_messages"),
                    on_prompt=on_prompt,
                )
                answer = (answer or "").strip()
                if _round_tokens:
                    stage_mark("prefill_ms", (_round_tokens[0] - _round_start) * 1000)

        if not answer:
            # 上游持续空响应：绝不回退"无资料直答"——那会丢掉本轮全部检索资料，
            # 给出看似有据、实则凭空的回答，比如实报错更糟（凭空回答会被写进会话
            # 历史、污染后续轮次，而报错是干净的：不落库、不写缓存、可重试）。
            # 抛错时 answer 为空 → 必然一个字都没推给用户，是安全的。
            raise LLMEmptyResponseError(
                _EMPTY_UPSTREAM_MSG, docs=sink.get("docs") or []
            )

        route_history.append("chat_agent")
        if used_tool:
            route_history.append("retrieval_agent")

        return {
            "final_answer": answer,
            "analysis": answer,
            "retrieved_docs": docs,
            "graph_used": bool(sink.get("graph_used")),
            # 证据进入模型时定下的编号清单：正文 [n]、前端出处弹窗、判官共用这一份
            "doc_map": doc_map,
            "retrieval_calls": retrieval_calls,
            # 每次工具调用的检索式与新增条数（诊断「为什么要查第二次」用）
            "retrieval_queries": sink.get("queries") or [],
            "route_history": route_history,
        }

    except (LLMEmptyResponseError, PromptBudgetError, LLMBudgetExceeded, APITimeoutError, TimeoutError):
        raise
    except Exception as e:
        if getattr(e, "status_code", None) == 429:
            raise
        # 工具化失败不能拖垮回答：sink 里的资料是这一轮已经花掉的检索成本，
        # 挂到异常上带出去（routes 层会落一条日志），否则 sink 随栈销毁、
        # 这批资料连排查都用不上。用户侧仍只看到 error 事件，不推资料内容。
        print(f"[Chat Agent] 编排失败: {e}")
        route_history.append("chat_agent")
        raise LLMEmptyResponseError(
            _EMPTY_UPSTREAM_MSG, docs=sink.get("docs") or []
        ) from e
