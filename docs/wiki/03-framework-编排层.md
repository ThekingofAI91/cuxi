# 03 · framework/ 编排与能力层

> 目录：[framework/](../../framework/)。本层是对话编排的核心：一对一 chat_agent、圆桌 LangGraph、剧情引擎、分析智能体、台本工序（screenplay）与提示词预算，以及它们共享的 runtime 设施。
> 说明：早期的 `verification_agent.py` 已删除，引用出处由 [src/api/doc_refs.py](../../src/api/doc_refs.py) 从检索元数据直出，不再有独立核查智能体。

## 模块依赖关系

```
chat_agent ──→ runtime ──→ (set_scene_config 注入的) scenes 配置
      │                │
      │                ├──→ src/retrieval/*（advanced_search、reranker…）
      │                └──→ src/core/llm
      ├──→ src/retrieval/advanced_search（retrieve_documents 直接实现检索）
      └──→ src/core/*（config、llm、monitor、memory…）

roundtable ──→ langgraph + AsyncSqliteSaver（唯一上 LangGraph 的模块）
             └──→ roundtable_intents / roundtable_sessions（请缨校验 / 原子占用与租约）· prompt_budget
legend ──→ scenes/persona_chat/legend_store + src/core/llm + data/persona_chat/skills/legend-narrator.md
analysis_agent ──→ src/core/state.AgentState + src/core/llm
screenplay ──→ scenes/persona_chat/skill_loader + src/core/llm（离线视频文案工序，不在在线对话链路）
```

---

## chat_agent.py — 一对一唯一执行体

> 详见 [chat_agent.py](../../framework/chat_agent.py) 模块头注释。chat_agent 自己持有检索工具，运行时决定查不查、查多深。

### 关键函数

| 函数/类 | 行号 | 说明 |
|---------|------|------|
| `_bounded_query(...)` | L153 | 限长查询拼接（历史感知背景 + 本轮问题不超过上限） |
| `build_history_aware_query(...)` | L163 | 历史感知查询构造（把上一轮话题并入本轮 query） |
| `retrieve_documents(...)` | L219 | 检索入口，`strong` 分档：强检索走全管线出 6 条带来源，轻量只出 3 条模糊影像 |
| `SearchQuery` | L366 | 工具参数模型（query + `strong`），决定模型能控制什么 |
| `build_search_tool(...)` | L385 | 构造模型自持的检索工具；工具描述里写清两档各在什么场景用 |
| `_fit_evidence(...)` / `_count_injected(...)` | L472 / L488 | 证据按预算装入 / 统计注入条数 |
| `_register_doc_map(...)` | L495 | 登记本轮 `doc_map`（编号 → 原文片段），供正文 `[n]` 与引用出处清单对齐 |
| `render_docs_for_tool(...)` | L503 | 把检索结果渲染成工具回填文本（带来源与章节） |
| `_invoke_tool(...)` / `_stream_round(...)` | L579 / L596 | 执行工具调用 / 跑一轮流式生成 |
| `run_chat_agent(...)` | L639 | 主循环：模型自己决定查不查、查多深，代码只执行工具并回填原文 |

---

## roundtable.py — 圆桌会议（LangGraph 拓扑）

> 详见 [roundtable.py](../../framework/roundtable.py) 模块头注释（含完整事件流）。项目里**唯一上 LangGraph 的地方**：host 每轮重入（真环）+ 用户主持时 `interrupt()` 跨请求挂起（真挂起）。

### 图结构

```
START → host ──(发起投标)──→ collect_intent × N（Send 并行）──(收齐)──→ host
        │
        ├──(按紧迫度定人)──→ speaker ──→ host
        └──(无人请缨 / 配额耗尽 / 超预算)──→ END
```

三个节点是三种**行为**，不是三个角色：`host` 裁决、`collect_intent` 收一份请缨（被 `Send` 并行实例化 N 次）、`speaker` 执行一次发言。与会者身份随 payload 走，广播信息（上一轮选了谁、为什么）写共享 state。

两种主持模式共用投标：代班主持按规则裁决；「我来主持」挂起并展示本轮全部回执，由用户点将或显式结束。

### 关键函数

| 函数/类 | 行号 | 说明 |
|---------|------|------|
| `RoundtableState(TypedDict)` | L271 | 图状态：topic、transcript（每条带 `turn_id`）、ledger、intents、last_decision、bid_round、decision_id、pending_speaker、llm_calls 等 |
| `_writer()` / `_interrupt(config, value)` | L341 / L353 | 流式 writer 兜底 / `interrupt()` 的 Python 3.10 兼容 shim（把 config 显式注入 contextvar，见下） |
| `rank_bids(...)` | L394 | 请缨排序：urgency↓ → 距上次发言最久↑ → id |
| `_retrieve_for_speaker(...)` | L410 | 发言者的首查强检索：复用 `retrieve_documents(strong=True)` 全管线，只查本人语料库 |
| `build_speaker_tool(...)` / `_SpeakerSearchArgs` | L438 / L434 | 发言者进程内可对同一个库追加补查的工具（最多两轮） |
| `_select_prompt_transcript(...)` | L481 | 按字符预算选取整条发言（优先各人最新立场、相关开场、最近交锋） |
| `build_speaker_messages(...)` | L513 | 发言者消息装配：人设 + 记录节选 + 本轮中标任务 + 保留的原话与发言 ID |
| `ask_intent(...)` | L637 | 问单个角色「此刻有没有非说不可的话」，内部走 `request_validated_intent` 做校验与纠正重试 |
| `collect_intent_node(payload)` | L706 | 单人投标节点（`Send` 并行分发）：记录本分支的调用与用量，失败只记 `intent_errors` |
| `fan_out_bids(state)` | L770 | 路由函数，返回 `list[Send]`；可投标＝有配额且不是上一轮发言者，发出前预留一次发言额度 |
| `build_roundtable_summary(...)` | L1023 | 纪要（分歧地图）：clashes/positions/open，不评胜负；`normalize_summary` L847 做结构规范化 |
| `host_node(state)` | L1069 | 主持人：发起投标 → 收齐后按 urgency→距上次发言最久裁决；用户主持时 `_interrupt()` 挂起并下发全部回执 |
| `speaker_node(state)` | L1264 | 发言节点（所有与会者共用）：消费 `last_decision` 的中标任务，代码强制强检索后逐 token 流式 |
| `route_after_host(state)` | L1392 | 条件路由：`bidding` 阶段返回 `list[Send]`，定了人回 `speaker`，否则 End |
| `build_roundtable_graph(checkpointer)` | L1407 | 组装 StateGraph（含 AsyncSqliteSaver checkpointer） |
| `_drive_graph(...)` | L1458 | 驱动图执行并转发事件；`_tail_events` L1493 收尾补发 |
| `roundtable_snapshot(session_id)` | L1791 | 完整快照：发言正文、台账、当前请缨，供「继续会议」重建页面 |
| `prepare_roundtable_start(...)` | L1960 | 原子占用一次开始，重复请求不重复跑 |
| `prepare_roundtable_choice(...)` | L1966 | 按 `decision_id` 原子占用一次点将，跨轮旧选择被拒 |
| `continue_roundtable(...)` | L1972 | 续会：从持久状态恢复，复用已收的投标，不重新询问角色 |
| `stream_roundtable(...)` | L1976 | 主入口：驱动图执行，产出 SSE 事件流 |
| `resume_roundtable(...)` | L1988 | 点将后恢复挂起的会议 |
| `drop_roundtable_checkpoint(session_id)` | L1755 | 删除 checkpoint（会话清理） |
| `roundtable_pending_choice(session_id)` | L1778 | 查询是否有等待用户点将的挂起会议 |

### 相邻模块（2026-11-14 从本模块拆出）

两者都不依赖模型工厂或图运行时，可单独测试。

| 模块 / 函数 | 行号 | 说明 |
|---|---|---|
| `roundtable_intents.normalize_transcript` | intents L20 | 给每条发言补稳定 `turn_id`；调用方先规范化完整记录再筛子集，追加新发言不改变旧标识 |
| `roundtable_intents.validate_intent` | intents L80 | 严格校验：字段类型、`target.speaker_id` / `turn_id` / `quote` 连续原文核对，拒绝自引、虚构人物、改写或拼接；`urgency` 拒 `4.0` / `True` 这类非整数 |
| `roundtable_intents.request_validated_intent` | intents L158 | 校验失败只向该角色反馈并重试，最多 3 次；最终失败标为失败回执，**不伪装成主动弃权** |
| `roundtable_sessions.claim_start / claim_choice / claim_continue` | sessions L107 / L132 / L154 | SQLite 原子占用：同一次决定只接受一次，重复或跨轮提交被拒 |
| `roundtable_sessions.launch` | sessions L301 | 后台执行 Job：HTTP 订阅断开不取消已接受的决定，租约 60s / 心跳 10s，租约到期可由其他 worker 接管 |
| `roundtable_sessions.subscribe_running` | sessions L210 | 订阅正在跑的会议，供「继续会议」刷新进度 |
| `roundtable_sessions.adopt_checkpoint / invalidate_waiting` | sessions L65 / L80 | 旧 checkpoint 迁入运行记录 / 标记等待中的决定失效 |

### SSE 事件（前端据此渲染）

`start` / `snapshot`（续会全量快照）/ `round`（phase: opening|rebuttal）/ `bidding`（本轮开投）/ `intent`（单人回执，含弃权与失败）/ `choice`（by: bid|user + 中标理由）/ `choice_request`（用户主持挂起点，带 `decision_id`、`can_end`、全部 `intents` 与 `candidates`）/ `speaker_start` / `token` / `speaker_end` / `converged`（reason: host|user|quota|rounds|budget）/ `budget_exhausted` / `end`（权威快照：完整 transcript + 用量统计）/ `summary_*` / `error`

## legend.py — 「传奇」剧情模式游戏引擎

> 详见 [legend.py](../../framework/legend.py) 模块头注释。单模型全包叙事（叙述 + 所有配角），刻意不做多智能体；不上 LangGraph（直线控制流）。

### 关键函数

| 函数/类 | 行号 | 说明 |
|------|------|------|
| `build_messages(save, action)` | L376 | 装配一轮消息：系统 prompt（世界观+状态栏+风格档位）+ 存档内历史 + 玩家行动 |
| `build_system_prompt(save)` / `build_state_block(save)` | L229 / L171 | 系统提示词 / 当前状态栏文本（未定义字段返回空串，向后兼容旧档） |
| `stream_turn(save, action)` | L444 | 一轮对话入口：流式生成叙述，同时用 `StatePatchFilter` 摘掉状态块 |
| `StatePatchFilter` | L479 | 流式过滤器：识别并剥离 `<<<STATE … STATE>>>` 块（玩家不可见），跨 chunk 拼接 |
| `parse_state_patch(text)` | L565 | 解析状态补丁 JSON（白名单字段 + 类型钳制） |
| `extract_state_patch(save, narration)` | L628 | 兜底：正文没带状态块时的极小结构化调用 |
| `legend_model_label()` | L458 | 当前所用模型名（前端展示） |

叙述者的铁律、节奏、三类文面标记外置在 `data/persona_chat/skills/legend-narrator.md`，`build_system_prompt` 按占位符（`{{world}}` `{{state_block}}` 等）注入。

输出格式约定（前端 legend.js 按此渲染）：普通段落=叙述；`（…）`=神情动作；`**名字**：台词`=高亮发言人；`「…」`=台词本体；`> 文字`=系统提示。

---

## legend 相关补充：framework/legend.py 与 scenes 侧分工

- `framework/legend.py`：叙事引擎（prompt、流式过滤、状态抽取）
- `scenes/persona_chat/legend_store.py`：存档模型与持久化（见 [04-场景层](04-scenes-场景层.md)）

---

## 圆桌在 Python 3.10 上的 interrupt 陷阱

线上是 Python 3.10 + langgraph 1.2.9，本地是 Python 3.14，这个差异藏过一个线上 bug：

- `interrupt()` 与 `get_stream_writer()` 内部都走 `get_config()`，依赖 contextvar `var_child_runnable_config`。
- **只有 Python 3.11+ 会自动把 config 传播进 async 节点**；3.10 不传播，于是在 async 节点里调 `interrupt()` 抛 `Called get_config outside of a runnable context`。
- 表现：用户选「你主持」后，开场那段一结束整个执行段崩掉（status=interrupted）；代班主持不走 interrupt，所以正常。
- 修法：`framework/roundtable.py` 的 `_interrupt(config, value)`（L353）先把节点收到的 `config` 显式 `set` 进 contextvar、`finally` 还原；`host_node` 改为接收 `config: Optional[RunnableConfig]` 并调 `_interrupt`。
- 另一个坑：文件有 `from __future__ import annotations`，注解会被字符串化，LangGraph 认不出 `RunnableConfig` 就不会注入 config —— 必须在模块末尾把 `host_node.__annotations__['config'] = Optional[RunnableConfig]` 换成真实类型对象，否则修了等于没修。
- 流式 writer 的同类问题被 `_writer()`（L341）的 try/except 兜成 noop，外部无感。

---

## screenplay.py — 对谈台本（离线视频文案工序）

> 详见 [screenplay.py](../../framework/screenplay.py) 模块头注释。**不属于在线对话链路**，只服务 `scripts/video_pipeline/` 的视频文案。

和圆桌的分工：圆桌产出**发言记录**（一轮 180–320 字的陈述，写给网页读者）；台本是**戏**（一轮一句，写给耳朵，约一分钟走完「怎么定性 → 该怎么办 → 把人看成什么」）。人设仍取同一份技能包，另按台本规格写。

| 函数/类 | 行号 | 说明 |
|--------|------|------|
| `ScreenplaySpec` | L28 | 台本硬指标：14–20 句、单句 ≤32 字、全篇 ≤420 字、短句 ≥3 等 |
| `build_screenplay_messages(...)` | L202 | 按台本规格装配编剧消息（人设取技能包 + 本场素材） |
| `parse_screenplay(raw)` / `normalize_screenplay(obj, ...)` | L262 / L278 | 解析模型输出的 JSON 台本并规范化结构 |
| `lint_screenplay(script, spec, reference=...)` | L334 | 机器判得的硬伤：连句、超长、总字数、短句不够、混进动作/引用/助手腔、抄参考稿；不过就打回重写 |
| `write_screenplay(...)` | L459 | 生成 + 校验 + 打回重写的循环入口 |
| `compose_episode(...)` | L537 | 合成一集台本产物 |

---

## prompt_budget.py — 提示词预算

`framework/prompt_budget.py`（91 行）：`estimate_text_tokens` / `message_tokens` 估算 token，`PromptBudget` / `PromptAssembly` 做预算分配与装配，`PromptBudgetError` 在超限时抛出。一对一的 `PERSONA_CONTEXT_TOKENS`（默认 32,768）分配与圆桌的记录选取都走这套预算口径。
