"""
Runtime 能力层 —— 场景上下文 / 会话历史 / 消息装配 / 生成 / 向量库单例

架构变化（2026-10-02：supervisor.py 改名 runtime.py）：
    一对一对话的唯一执行体是 framework/chat_agent.py：它自己持有
    search_library 工具（检索实现也在该文件），"这轮查不查、查多深"由模型
    运行时决定（strong 参数）。本模块是它与其他模块依赖的"能力库"——
    消息装配、直接生成、会话历史、向量库单例、场景上下文。

    原 LangGraph 状态图（supervisor_node / route_after_supervisor /
    build_graph / get_persona_graph）以及随之失效的
    resolve_retrieval_strategy（分区路由判据）、_is_lightweight_turn
    （轻聊规则快速通道）已一并删除：一对一不需要图，圆桌争鸣另行设计。

能力清单：
- 消息装配 build_direct_messages（人设 → 用户记忆 → 资料 → 历史 → 后历史指令）
- 直接生成 _generate_direct_response（空响应重试 + 首 token 超时）
- 会话历史读写与摘要压缩（进程内不持有副本，读写均走 session_store 的 SQLite + 版本号 CAS）
- ChromaDB client 单例（首次构造加锁，见 get_chroma_client）
"""

import contextvars
import json
import re
import asyncio
import threading

from src.core.llm import get_chat_llm, astream_nonempty, ainvoke_nonempty
from src.core.config import settings
from src.core.session_store import get_store as _get_session_store
from framework.prompt_budget import PromptAssembly, PromptBudget, PromptBudgetError, message_tokens
from scenes.persona_chat.prompt_builder import (
    LOREBOOK_HEADER,
    PERSONA_EXAMPLE_DIVIDER,
    PERSONA_HISTORY_DIVIDER,
    iter_example_pairs,
)


# ============================================================
# 场景配置管理器（contextvars 按请求隔离）
# ============================================================
#
# 历史问题：_current_scene_config 是进程级全局单例。persona 请求处理期间
# 会把全局配置切走，另一个用户同时发请求时会拿到错误配置，
# 导致检索库、提示词全部错乱 —— 系统无法两人同时使用。
# 改用 contextvars：每个 asyncio 请求任务拥有独立上下文，set 只影响
# 当前请求，create_task 子任务会复制父上下文，天然做到请求级隔离。

_current_scene_config = contextvars.ContextVar("scene_config", default=None)

# 上游连续空响应（首 token 超时 + 整次流空，重试全部耗尽）时的对外话术。
# 不再回退到「无资料直答」：那会丢掉本轮检索到的全部资料，给出看似有据、
# 实则凭空的回答，比如实报错更糟。routes.event_stream 会把它包成
# type error 事件推给前端（抛出时保证尚未向用户推送过任何 token）
_EMPTY_UPSTREAM_MSG = "模型服务暂时没有返回内容，请稍后重试"

# 会话历史的唯一真相源是 SQLite（src/core/session_store.py）。
# 2026-10-26 之前这里是进程内 dict（_conversation_history_store /
# _conversation_summaries），SQLite 只做写穿镜像 —— 多 worker 部署时请求没有
# 亲和性，同一 session 落到不同进程就读不到上文，落盘时还会用自己那份残缺
# 快照把完整历史截断。现在读也走磁盘，进程内不再持有任何会话副本。
#
# 实测代价（1000 行库、每行 4.7KB、WAL）：一次读 + json 解析 p50 约 15us，
# 一次 UPDATE+commit 约 1ms，相对一次问答（约 13.7s）可忽略。

# 摘要生成锁：多个旧对话压缩任务并发时串行执行，
# 避免后完成的任务基于旧的 existing 覆盖，导致早期轮次内容丢失
_summary_lock = asyncio.Lock()

# 进程内写入串行锁：跨进程的正确性靠 SQLite 的 version（CAS），这把锁只是
# 把同进程内的白重试消掉——同一进程两个请求争同一行时会互相踢版本号。
_history_lock = threading.Lock()

# CAS 冲突后的重试次数。真机上冲突只在「同一用户两个标签页同时回答完成」
# 出现，3 次绰绰有余；用尽后退化为无条件覆盖，优先保证这一轮不丢。
_CAS_RETRY = 3


def set_scene_config(config):
    """设置当前请求的场景配置（contextvar 仅对当前请求任务生效，无需全局恢复）"""
    _current_scene_config.set(config)


def get_scene_config():
    """获取当前请求的场景配置（未设置时返回 None）"""
    return _current_scene_config.get()


# ============================================================
# ChromaDB client 单例（线程安全，可复用）
# ============================================================
# 之前每次请求都新建 PersistentClient，重复打开 sqlite + 加载
# HNSW 索引有明显开销（约 0.5-2 秒/次）；PersistentClient 线程安全，
# 复用单例即可。

_chroma_client = None
# 首次构造必须互斥：ChromaDB 1.5.9 的多线程并发首次构造不是线程安全的。
_chroma_lock = threading.Lock()


def get_chroma_client():
    """获取全局 ChromaDB PersistentClient（单例，双重检查加锁）

    为什么要加锁（2026-09-23 实测复现）：ChromaDB 1.5.9 的
    `PersistentClient(path=...)` 在**多线程并发首次构造**时会分别抛出

        AttributeError: 'RustBindingsAPI' object has no attribute 'bindings'
        KeyError: <持久化路径>
        ValueError: Could not connect to tenant default_tenant

    （6 线程并发构造的探针里 6/6 全失败；同一进程内第二次之后 0/6 失败，
    说明炸的是"首次构造"这个窗口，不是后续使用。）

    本项目的启动预热跑在独立 daemon 线程（main.py 的 _warmup），用户请求跑在
    uvicorn 线程，两边会同时触发首次构造 → 表现为**预热整段失败**
    （`[Warmup] 预热失败: 'RustBindingsAPI' object has no attribute 'bindings'`）
    加上**首个请求的检索静默失败**（调用方 try/except 吞掉异常、返回空上下文，
    用户只看到回答少了资料，不知道为什么）。

    加锁把首次构造串行化即可，构造完成后就是纯粹的读复用，没有性能代价。
    """
    global _chroma_client
    if _chroma_client is None:
        with _chroma_lock:
            if _chroma_client is None:
                import chromadb
                from chromadb.config import Settings as ChromaSettings
                _chroma_client = chromadb.PersistentClient(
                    path=settings.chroma_persist_dir,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
    return _chroma_client


def _load_session(session_id: str) -> tuple[list[tuple[str, str]], int]:
    """从 SQLite 读历史与版本号。会话不存在返回 ([], 0)。"""
    row = _get_session_store().get(session_id)
    if not row:
        return [], 0
    try:
        raw = json.loads(row.get("history") or "[]")
        turns = [(str(q), str(a)) for q, a in raw]
    except Exception as e:
        print(f"[Runtime] 历史反序列化失败，按空历史处理: session={session_id}, {e}")
        turns = []
    return turns, int(row.get("version") or 0)


def get_conversation_history(session_id: str) -> list[tuple[str, str]]:
    """获取指定会话的对话历史（读 SQLite，多 worker 下各进程一致）"""
    return _load_session(session_id)[0]


def get_conversation_summary(session_id: str) -> str:
    """获取指定会话的早期对话摘要（读 SQLite）"""
    row = _get_session_store().get(session_id)
    return (row or {}).get("summary") or ""


def delete_conversation_history(session_id: str) -> bool:
    """
    删除指定会话的全部历史（对话历史 + 摘要）。

    前端删除对话时调用。整行删除，持久化层一并清掉，避免服务重启后
    前端再发来旧历史时"被删对话复活、带旧回答"。
    返回该会话此前是否存在。
    """
    existed = _get_session_store().get(session_id) is not None
    if existed:
        _get_session_store().delete(session_id)
        print(f"[Runtime] 已删除会话历史: session={session_id}")
    return existed


def _persist_append(session_id: str, query: str, answer: str) -> list[tuple[str, str]]:
    """读改写 + CAS 落盘，返回被挤出的旧轮次（交给摘要）。

    持久化失败只打日志不抛：答案已经生成，不能因为落盘失败把回答变成报错。
    """
    max_turns = settings.max_history_turns if hasattr(settings, 'max_history_turns') else 10
    store = _get_session_store()
    overflow: list[tuple[str, str]] = []
    turns: list[tuple[str, str]] = []
    try:
        with _history_lock:
            for _ in range(_CAS_RETRY):
                turns, version = _load_session(session_id)
                turns.append((query, answer))
                overflow = turns[:-max_turns] if len(turns) > max_turns else []
                if overflow:
                    turns = turns[-max_turns:]
                if store.set_history_cas(session_id, turns, version):
                    return overflow
            print(f"[Runtime] 历史 CAS 冲突重试耗尽，改为无条件写入: session={session_id}")
            store.set_history(session_id, turns)
    except Exception as e:
        print(f"[Runtime] 对话历史持久化失败: {e}")
        return []
    return overflow


def append_conversation(session_id: str, query: str, answer: str):
    """追加一轮对话到历史记录，超过阈值时自动压缩旧对话为摘要。

    写入走 CAS（版本号乐观锁）：多 worker 下同一 session 可能被不同进程
    同时「读 → 改 → 写」，没有版本号就会出现后落盘者覆盖先落盘者。
    """
    to_summarize = _persist_append(session_id, query, answer)
    if to_summarize:
        # 异步压缩（不阻塞当前响应）；_summary_lock 保证多个压缩任务串行合并
        asyncio.create_task(_summarize_old_turns(session_id, to_summarize))


def truncate_conversation_history(session_id: str, keep_turns: int) -> int:
    """
    把会话历史截断到 keep_turns 轮（对话页"编辑历史消息"时调用）。

    前端删除被编辑消息及其之后的内容并重新发送时，后端存储同步截断，
    保证两边的上下文一致（否则被编辑轮次之后的旧回答仍留在后端，
    会作为历史注入，让模型以为那些轮次还成立）。

    返回截断后的轮数；会话不存在返回 -1。
    注意：已被压缩进摘要的早期轮次无法找回——摘要仍会注入，
    这是可接受的（摘要本就是"更早之前"的模糊记忆）。
    """
    if keep_turns < 0:
        keep_turns = 0
    store = _get_session_store()
    if store.get(session_id) is None:
        return -1
    try:
        with _history_lock:
            for _ in range(_CAS_RETRY):
                turns, version = _load_session(session_id)
                if keep_turns < len(turns):
                    turns = turns[:keep_turns]
                if store.set_history_cas(session_id, turns, version):
                    return len(turns)
            store.set_history(session_id, turns)
            return len(turns)
    except Exception as e:
        print(f"[Runtime] 截断后历史持久化失败: {e}")
        return -1


def pop_last_turn(session_id: str, expect_query: str | None = None) -> tuple[str, str] | None:
    """
    弹出最后一轮对话（「重新生成」时调用），返回被弹出的 (query, old_answer)。

    旧答案作废：从历史里摘掉最后一轮 (query, old_answer)，重答完成后
    append_conversation 会把新一轮写回。expect_query 用于校验弹掉的
    确实是当前要重答的那轮（防止并发时误删别人的最后一轮）。

    返回被弹出的旧轮次，供重答失败时 restore_turn 写回；没有可弹的返回 None。
    """
    store = _get_session_store()
    try:
        with _history_lock:
            for _ in range(_CAS_RETRY):
                turns, version = _load_session(session_id)
                if not turns:
                    return None
                if expect_query is not None and turns[-1][0] != expect_query:
                    print(f"[Runtime] pop_last_turn 校验失败，最后一轮不是待重答的问题，跳过")
                    return None
                popped = turns.pop()
                if store.set_history_cas(session_id, turns, version):
                    return popped
    except Exception as e:
        print(f"[Runtime] 弹轮后历史持久化失败: {e}")
        return None
    return None


def restore_turn(session_id: str, turn: tuple[str, str]) -> bool:
    """把被弹出的旧轮次写回会话末尾（重答失败时保住原版）。

    只在「弹出后没有新轮次写入」的前提下调用：重答失败时 accept_answer 没被调用，
    末尾仍是弹出前的状态，直接追加即还原。
    """
    if not turn:
        return False
    _persist_append(session_id, turn[0], turn[1])
    return True


async def _summarize_old_turns(session_id: str, turns: list[tuple[str, str]]):
    """将旧对话轮次压缩为摘要，合并到已有摘要中（串行执行，防止并发覆盖）"""
    if not turns:
        return
    async with _summary_lock:
        try:
            # 格式化旧对话：交给摘要模型选择要点，避免只看回答开头而丢掉后文事实。
            parts = []
            for q, a in turns:
                parts.append(f"用户：{q}\n助手：{a}")
            turns_text = "\n\n".join(parts)

            # 已有摘要则拼在前面（读磁盘，多 worker 下拿到的是最新的一份）
            existing = get_conversation_summary(session_id)
            if existing:
                context = f"已有摘要：{existing}\n\n新增对话：\n{turns_text}"
            else:
                context = turns_text

            max_chars = settings.history_summary_max_chars
            llm = get_chat_llm(
                temperature=0.1,  # 降低温度，减少摘要时的数字幻觉
                max_tokens=max_chars * 2,
            )
            instruction = f"""你是一个对话摘要专家。请将已有摘要与新增对话合并为简洁的滚动摘要。

【关键要求】
1. 必须原样保留用户提供的所有具体数字、分数、日期、名称等信息（如"558分"不能改成"561分"）
2. 保留用户背景、偏好、核心问题、关注点和尚未解决的问题
3. 保留已给出的关键回答、结论与约定，不得编造事实
4. 去除重复讨论；用户有更正时以最新信息为准
5. 用中文输出，可分要点，严格控制在 {max_chars} 字符以内"""
            response = await ainvoke_nonempty(llm, [
                ("system", instruction),
                ("user", context),
            ])
            summary = (response.content or "").strip()
            if not summary:
                raise ValueError("摘要为空，保留已有摘要")
            if len(summary) > max_chars:
                # 超限先让模型精简，尽量保留语义；仍超限才按字符上限兜底。
                try:
                    compact = await ainvoke_nonempty(llm, [
                        ("system", instruction),
                        ("user", f"以下摘要超出 {max_chars} 字符，请在保留关键事实的前提下进一步精简：\n{summary}"),
                    ])
                    summary = (compact.content or "").strip() or summary
                except Exception as e:
                    print(f"[Runtime] 摘要二次精简失败，保留本次摘要并限制长度: {e}")
                summary = summary[:max_chars]
            print(f"[Runtime] 旧对话摘要已更新: session={session_id}, 压缩了{len(turns)}轮")
            try:
                _get_session_store().set_summary(session_id, summary)
            except Exception as e:
                print(f"[Runtime] 摘要持久化失败: {e}")
        except Exception as e:
            print(f"[Runtime] 摘要生成失败: {e}")


def format_history_for_prompt(history: list[tuple[str, str]], max_turns: int = None, session_id: str = None) -> str:
    """将对话历史格式化为 prompt 文本，包含摘要（如有）"""
    if max_turns is None:
        # 默认注入轮数与存储容量一致，避免历史被静默丢弃
        max_turns = settings.max_history_turns
    parts = []

    # 先注入摘要（保留的原始话题上下文）
    if session_id:
        _summary = get_conversation_summary(session_id)
        if _summary:
            parts.append(f"【早期对话摘要】\n{_summary}")

    # 再注入最近几轮完整对话
    if history:
        recent = history[-max_turns:]
        for i, (q, a) in enumerate(recent, 1):
            parts.append(f"第{i}轮对话：\n用户：{q}\n助手：{a}")

    return "\n\n".join(parts)


# ============================================================
# 直接回答的消息装配
# ============================================================

_HISTORY_FACTS = "引用对话历史中的信息时，原样保留用户提供的数字、日期、名称和更正。"
_CONVERSATION_FOCUS = (
    "按来访者本轮的意思回复。单纯寒暄时自然简短地回应，来访者换话题时跟进新话题。"
    "以来访者亲口提供或确认的信息为准来判断他的情况和需求。"
    "你自己提过、来访者没接的话题，不要说成双方聊过的事，也不要在无关回复的结尾接着追问。"
)


def render_direct_context(context: str, zone: str) -> str:
    if zone == "entertainment":
        return f"""【你记得的事】下面是你自己的记忆——你经历过的事、你说过的话、你熟悉的场景。
用它们帮你想起细节和语气，但：
- 绝对不要说出"根据资料""据我记载""出自某篇文章""资料显示"这类话
- 不要列来源、不要报章节名、不要标注出处
- 就当是你自己想起来了，用你平时说话的方式正常说出来
- 记忆里没有的，凭你自己的判断说；涉及具体数字、日期、名次这类硬事实，想不起来就说想不起来，别编

{context}"""
    return f"""以下是基于知识库整理的参考资料。

【重要】你必须严格基于以下参考资料来回答，不要添加资料中没有的信息。
如果参考资料不足以完整回答问题，请明确说明哪些部分基于资料、哪些部分无法从资料中得出。
不要编造资料中不存在的事实、数字或概念。
基于资料的延伸推理（如投射、自性化等概念的应用建议）可以用"我会这样看""依我的经验"等角色化口吻带出，
但不要与著作中的原话混为一谈，也不要宣称延伸内容出自某本著作。

【引用标注】两套编号不可混用：
- `[n]` = 原文片段（[1]..[N]），关键论断、概念解释、事实与数字在句末标注所依据的编号（如 [2]）；
  一个论断依据多条可并列（如 [1][3]）；延伸推理部分不标注。
- `[Gk]` = 知识图谱推断（[G1]..[Gk]），是三元组归纳出的关系，不是人物原话。用到时必须写成
  「从……的关系可以推断」「由此脉络看」这类语气，禁止写成"某某说""原著写道"，也不得用 [n] 去指它。

## 参考资料
{context}"""


def build_direct_prompt(
    query: str,
    history: list[tuple[str, str]] = None,
    character_role_prompt: str = "",
    session_id: str = None,
    context: str = None,
    zone: str = "education",
    post_history_directive: str = None,
    user_memory: str = None,
    episode_memory: str = None,
    persona_messages: list = None,
    *,
    budget: PromptBudget = None,
    agent_instruction: str = "",
    tool_messages: list = None,
) -> PromptAssembly:
    """先给本轮问题、证据和连续完整的近期问答分配额度。"""
    config = get_scene_config()
    if budget is None:
        budget = PromptBudget(settings.persona_context_tokens, settings.llm_max_tokens)
    default_system = config.direct_response_system_prompt if config else "你是一个友好的AI助手。"
    persona = persona_messages or [("system", character_role_prompt or default_system)]
    identity, lore_candidates, example_candidates = [], [], []
    for index, (role, content) in enumerate(persona):
        if not content or (role == "system" and content in (PERSONA_HISTORY_DIVIDER, PERSONA_EXAMPLE_DIVIDER)):
            continue
        message = (role, content)
        if role != "system":
            example_candidates.append(message)
        elif index >= 2 and content.startswith(LOREBOOK_HEADER + "\n"):
            lore_candidates.append(message)
        else:
            identity.append(message)

    instructions = [("system", "\n".join(filter(None, (post_history_directive, _CONVERSATION_FOCUS))))]
    discipline = [("system", agent_instruction)] if agent_instruction else []
    question = [("user", query)]
    tool_messages = list(tool_messages or [])
    required_tokens = budget.overhead_tokens + message_tokens(
        identity + instructions + discipline + question + tool_messages
    )
    remaining = budget.input_tokens - required_tokens
    if remaining < 0:
        raise PromptBudgetError("本轮必需消息超出上下文预算，请缩短提问或检查模型上下文配置。")

    history_instruction = getattr(config, "history_instruction", "") or PERSONA_HISTORY_DIVIDER
    history_header = [("system", f"{history_instruction.strip()}\n{_HISTORY_FACTS}")]
    history_turns = [(q, a) for q, a in (history or []) if q and a]
    latest_history_tokens = (
        message_tokens(history_header + [("user", history_turns[-1][0]), ("assistant", history_turns[-1][1])])
        if history_turns else 0
    )

    def take(messages: list) -> bool:
        nonlocal remaining
        cost = message_tokens(messages)
        if cost > remaining:
            return False
        remaining -= cost
        return True

    evidence = [("system", render_direct_context(context, zone))] if context else []
    if not take(evidence):
        evidence = []

    recent = []
    for old_question, answer in reversed(history_turns):
        turn = [("user", old_question), ("assistant", answer)]
        if not take(turn if recent else history_header + turn):
            break
        recent.insert(0, turn)

    examples = []
    example_header = [("system", PERSONA_EXAMPLE_DIVIDER)]
    for (_, sample_question), (_, sample_answer) in iter_example_pairs(example_candidates):
        # 示例只供阅读，避免模型把示例来访者的台词接成当事人的上一轮。
        example = ("system", f"【语气示例】\n来访者：{sample_question}\n人物：{sample_answer}")
        if take([example] if examples else [*example_header, example]):
            examples.append(example)

    lorebook = [message for message in lore_candidates if take([message])]
    memory, episode, summary_messages = [], [], []
    if user_memory or episode_memory:
        from src.core.memory import format_episode_directive, format_memory_directive
        if user_memory:
            memory = [("system", format_memory_directive(user_memory))]
            if not take(memory):
                memory = []
        if episode_memory:
            episode = [("system", format_episode_directive(episode_memory))]
            if not take(episode):
                episode = []

    summary = get_conversation_summary(session_id) if session_id else ""
    if summary:
        summary_messages = [("system", f"【早期对话摘要】\n{summary}")]
        if not take(summary_messages):
            summary_messages = []

    return PromptAssembly(
        budget=budget,
        required_tokens=required_tokens,
        latest_history_tokens=latest_history_tokens,
        sections=[
            ("persona", identity), ("lorebook", lorebook),
            ("examples", example_header + examples if examples else []),
            ("user_memory", memory), ("episode_memory", episode),
            ("evidence", evidence), ("summary", summary_messages),
            ("history", history_header + [message for turn in recent for message in turn] if recent else []),
            ("post_history", instructions), ("search_instructions", discipline),
            ("query", question), ("retrieval", tool_messages),
        ],
    )


def build_direct_messages(*args, **kwargs) -> list:
    """返回可直接交给模型的消息列表。"""
    return build_direct_prompt(*args, **kwargs).messages


async def _generate_direct_response(
    query: str,
    history: list[tuple[str, str]] = None,
    character_role_prompt: str = "",
    stream_callback=None,
    session_id: str = None,
    context: str = None,
    max_tokens: int = None,
    zone: str = "education",
    post_history_directive: str = None,
    sampling: dict = None,
    user_memory: str = None,
    episode_memory: str = None,
    persona_messages: list = None,
    *,
    on_prompt=None,
) -> str:
    """
    当不需要调用任何 Agent 时，直接用 LLM 生成对话式回复。
    prompt从场景配置读取，并注入角色人设。
    支持流式输出：当提供 stream_callback 时，逐 token 回调。

    Args:
        context: 可选的参考资料（来自 analysis_agent 或检索结果），
                 提供后 LLM 会优先基于这些资料回答，减少幻觉。
        zone: 分区。娱乐区把资料定位成"角色自己的记忆"而非"参考资料"——
              一旦说出"根据资料""出自某篇"，AI 味立刻回来，故两区用不同的注入话术。
        post_history_directive: 后历史指令，插在对话历史**之后**（对应 SillyTavern 的
              Author's Note）。模型对越靠后的内容越敏感，历史一长人设会被稀释，
              靠这条在最后再钉一次角色。
        sampling: 按角色的采样覆盖（temperature / top_p / frequency_penalty 等
              OpenAI 兼容参数），缺省沿用代码默认值。
        user_memory: 用户长期记忆块（retrieve_memory_block 渲染产物），
              空串/None 不注入。
    """
    # 这三个在 try 之前先占位：except 里的重试要用 llm 和 messages，
    # 而它们是在 try 内部才构造的——不预置就得靠 locals() 去掏，既脏又可能漏
    fallback = "AI助手"
    llm = None
    messages = None
    try:
        config = get_scene_config()
        fallback = config.display_name if config else fallback

        # 名人对话回答通常需要更长篇幅，放宽 token 上限（避免尾部"建议"被截断）
        # 娱乐区由调用方传入更小的 max_tokens（如 300），实现极短回答
        if max_tokens is None:
            max_tokens = 1600 if character_role_prompt else 900

        # 采样参数：角色卡可覆盖；未配置则沿用默认，保证既有手感不变
        _sampling = sampling or {}
        _llm_kwargs = {
            "temperature": _sampling.get(
                "temperature", 0.8 if character_role_prompt else 0.6
            ),
            "max_tokens": max_tokens,
            # 关推理（2026-11-30）。角色扮演不需要长思考，代价却很大：
            # 实测同一段提示默认模式 completion_tokens=765 里 reasoning 占 511（67%），
            # 正文只剩 396 字；关掉后 342 token 写出 570 字。资料一多、问题一复杂，
            # 推理会把 max_tokens 吃干，正文被截断成半句话（实测出现过只剩「*荣格」3 字）。
            # 顺带首 token 也不再等推理跑完。
            "reasoning_effort": "none",
        }
        for _k in ("top_p", "frequency_penalty", "presence_penalty", "seed"):
            if _sampling.get(_k) is not None:
                _llm_kwargs[_k] = _sampling[_k]
        # 注意：不要把 repetition_penalty 等本地推理参数塞进 model_kwargs 透传——
        # DeepSeek / OpenAI 兼容 API 会以 400 拒收未知字段（角色卡该字段已弃用）
        llm = get_chat_llm(**_llm_kwargs)

        # 消息装配统一走 build_direct_messages：工具化检索路径复用同一份，
        # 两条路的消息顺序必须一致，否则人设表现会分叉
        prompt = build_direct_prompt(
            query,
            history=history,
            character_role_prompt=character_role_prompt,
            session_id=session_id,
            context=context,
            zone=zone,
            post_history_directive=post_history_directive,
            user_memory=user_memory,
            episode_memory=episode_memory,
            persona_messages=persona_messages,
            budget=PromptBudget(settings.persona_context_tokens, max_tokens),
        )
        messages = prompt.messages
        if on_prompt is not None:
            await on_prompt({"phase": "direct", **prompt.preview()})

        # 流式输出（空响应容错：上游偶发 200 空壳，未推送任何 token 时安全重试）
        if stream_callback:
            full_text = ""
            async for token in astream_nonempty(llm, messages):
                if token:
                    full_text += token
                    await stream_callback(token)
            return full_text.strip()
        else:
            response = await ainvoke_nonempty(llm, messages)
            return (response.content if hasattr(response, "content") else "").strip()
    except PromptBudgetError:
        raise
    except Exception as e:
        print(f"[Runtime] 直接回复生成失败: {type(e).__name__}: {e}")
        # 非流式路径（评测、接口直取答案）可以安全重试一次：此时还没有任何内容
        # 推给调用方，重试不会造成重复输出。2026-11-25 实测：不重试的话失败会被
        # 伪装成一句寒暄话返回，评测侧看起来"答了"，实际是 0 分假答案。
        if not stream_callback and llm is not None and messages is not None:
            try:
                await asyncio.sleep(1.5)
                _resp = await ainvoke_nonempty(llm, messages)
                _text = (_resp.content if hasattr(_resp, "content") else "").strip()
                if _text:
                    print("[Runtime] 重试成功，返回正文")
                    return _text
            except Exception as e2:
                print(f"[Runtime] 重试仍失败: {type(e2).__name__}: {e2}")
        return f"你好！我是{fallback}，请问有什么可以帮你的？"
