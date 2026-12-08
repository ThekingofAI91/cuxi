"""
state.py — 整个系统的数据契约

一次请求的全部输入输出都装在这个 dict 里，在各能力函数之间传递。
（2026-09-30：一对一已不用 LangGraph，AgentState 不再对应任何状态图的 channel，
只是一个普通 TypedDict；字段名保留历史叫法。）
"""

from __future__ import annotations

from typing import Any, Optional, TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict):
    """请求级状态：编排函数读写它，并逐级传给下游能力函数。"""

    # ---- 输入 ----
    query: str                          # 用户输入
    session_id: str                     # 会话 ID，用于隔离状态

    # ---- 检索结果 ----
    retrieved_docs: list[Document]      # Retrieval Agent 写入

    # ---- Agent 输出 ----
    analysis: str                       # Analysis Agent 写入
    code_result: str                    # Code Agent 写入
    verification: str                   # Verification Agent 写入
    final_answer: str                   # 最终回答

    # ---- 对话管理 ----
    history: list[dict]                 # 对话历史（超限时由图外异步任务压缩为摘要）
    route_history: list[str]            # 路由记录，每个 Agent 执行完追加一条

    # ---- InfoGap 追问 ----
    info_gap_questions: Optional[list[dict]]  # InfoGap Agent 检测到的信息缺口（追问用）

    # ---- 角色人设 ----
    character_role_prompt: Optional[str]  # 角色 role_prompt（persona 场景注入，已含酒馆式构件）
    enable_verification: Optional[bool]    # 是否启用引用核查（沉浸型人设关闭）
    # 后历史指令：插在对话历史之后再钉一次角色（对应 SillyTavern Author's Note）。
    # 模型对越靠后的内容越敏感，历史一长人设就会被稀释，靠这条防长对话漂移。
    post_history_directive: Optional[str]
    # 酒馆式分条装配（prompt_builder.build_persona_messages 的产物）：
    # 多条 system + 示例对话作为真正的 user/assistant 消息。一对一专用；
    # None = 走旧的单条 character_role_prompt（圆桌与兜底路径不受影响）。
    persona_messages: Optional[list]
    # 按角色的采样覆盖：{"temperature":..,"top_p":..,"frequency_penalty":..}；
    # 仅 OpenAI 兼容参数，缺省/None 表示沿用代码默认值，让不同角色有不同的说话手感。
    sampling: Optional[dict]

    # ---- 分区与检索策略 ----
    zone: Optional[str]                   # "education" | "entertainment"
    graph_used: Optional[bool]            # 本轮是否触发了知识图谱增强
    # 强制开关图谱：None = 跟 settings.graph_rag_enabled 走（生产默认）；
    # False = 强制关（评测 no_graph 档做 A/B 用）。工具检索会把它透传到 retrieve_documents。
    graph_enabled: Optional[bool]
    # 检索过程轨迹（RetrievalTrace）：只有评测端点会传，生产请求为 None。
    # analysis_agent 用它记录注入时的截断情况，其余环节不读。
    retrieval_trace: Optional[Any]
    # 检索力度不在这里——它由 search_library 工具的入参 strong 在运行时决定，
    # 全程随工具调用走，不需要在 state 里再存一份。

    # ---- 用户长期记忆 ----
    user_memory: Optional[str]            # 已渲染的记忆条目块（空串/None = 无记忆，不注入）
    episode_memory: Optional[str]         # 用户与这位人物之间的往事块（按人物隔离，空串/None = 不注入）

    # ---- 流式输出 ----
    stream_callback: Optional[Any]      # 流式 token 回调 (async callable, token: str) -> None

    # ---- 内部控制 ----
    next_agent: Optional[str]           # 图时代的路由结果，现架构不再使用
    error: Optional[str]                # 错误信息
