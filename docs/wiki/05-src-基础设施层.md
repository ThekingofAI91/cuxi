# 05 · src/ 基础设施层

> 目录：[src/](../../src/)。API 路由、核心配置与横切设施、检索组件、文档解析。本层不反向依赖 `framework/` 与 `scenes/`。

## 5.1 src/api/ — 路由与安全

### routes.py（REST + SSE 主路由）

> 大文件（2600+ 行），承载除模型配置外几乎全部接口。请求模型：`PersonaQueryRequest`（query/session_id/character_id/history/regenerate/truncate_to_turns）、`EvalQueryRequest`、`CharacterCreateRequest`、`CardImportRequest`、`RoundtableRequest`、`LegendCreateRequest` 等。

**接口分组**（均在 [routes.py](../../src/api/routes.py)）：

| 分组 | 端点 | 说明 |
|------|------|------|
| 健康检查 | `GET /health`（L763）· `GET /ready`（L769，readiness.py 的磁盘/知识库就绪探针） | |
| 会话管理 | `DELETE /conversation/{sid}`（L777）· `GET /conversation/pending/{sid}`（L815，恢复未接收回答）· `POST /conversation/{sid}/turns/{turn_id}/stop`（L857，停止生成）· `GET /conversation/{sid}/meta`（L872） | |
| 一对一对话 | `POST /persona/query` | **L1390 主入口**：SSE 流式；内部走 `run_chat_agent`；处理 regenerate/truncate/历史恢复 |
| 评估 | `POST /persona/eval_query` | 在 [eval_endpoints.py](../../src/api/eval_endpoints.py)（L49）：评测链路（高级检索 + analysis_agent，返回 answer/contexts/analysis） |
| 角色列表 | `GET /persona/characters` | L963 |
| 自建角色 | `POST /persona/characters/research`（L995，LLM+网搜合成）· `POST /persona/characters/create`（L1047）· `DELETE /persona/characters/{id}`（L1187） | |
| 角色卡 | `GET /persona/characters/{id}/export`（L1223）· `POST /persona/characters/import/preview`（L1277，导入前预览）· `POST /persona/characters/import`（L1298，JSON 卡 + PNG 卡 base64） | |
| 知识图谱 | `POST /persona/graph/build`（graph_admin L96）· `GET /persona/graph/status`（graph_admin L141） | 在 [graph_admin.py](../../src/api/graph_admin.py) |
| 圆桌 | `POST /persona/roundtable`（L1912，SSE）· `POST /persona/roundtable/{sid}/choice`（L2058，点将回填，带 `decision_id`，响应也是 SSE）· `GET /persona/roundtable/{sid}/pending`（L2108）· `GET /persona/roundtable/{sid}/snapshot`（L2122，续会全量快照）· `POST /persona/roundtable/{sid}/continue`（L2132，续会，SSE）· `GET /persona/roundtable/history`（L2153）· `GET /persona/roundtable/{sid}`（L2160）· `DELETE /persona/roundtable/{sid}`（L2170） | |
| 上传 | `POST /persona/upload` | L2196 |
| 剧情 | `POST /persona/legend/create`（L2406）· `POST /persona/legend/{id}/act`（L2479，SSE）· `GET /persona/legends`（L2623）· `GET /persona/legend/{id}`（L2637）· `DELETE /persona/legend/{id}`（L2665） | |
| 账号 | `POST /auth/register`（L529）· `POST /auth/login`（L544）· `POST /auth/logout`（L557）· `GET /auth/me`（L564）· `DELETE /auth/account`（L570，一键注销）· `GET /auth/memory`（L603）· `DELETE /auth/memory`（L626） | |
| 管理 | `GET /admin/stats`（L187，需 MONITOR_TOKEN）· `GET /admin/dashboard`（L264）· `POST /admin/corpus`（L399，语料导出：只检索原著、不生成回答）· `GET /admin`（L485，后台页） | |
| 反馈 | `POST /admin/feedback`（L220，提交）· `GET /admin/feedback`（L243）· `POST /admin/feedback/{fid}/status`（L254，标记处理/回复） | |
| 静态页 | `GET /` · `GET /terms`（L495）· `GET /privacy`（L503） | main.py |

横切辅助：`_check_rate(ip, per_minute, per_day, bucket)`（路由级固定窗口限流，登录后按账号计）、`_restore_history_from_frontend`（前端历史恢复）、`_resolve_collection`、`_run_graph_build`（后台建图）、`_plan_corpus_search`（L351，语料导出的检索规划）。

### doc_refs.py — 引用出处

[doc_refs.py](../../src/api/doc_refs.py)（77 行）把检索元数据变成正文角标和折叠区文本，**不调用模型**：

| 函数 | 行号 | 说明 |
|------|------|------|
| `build_doc_map(...)` | L23 | 由本轮注入的原文片段生成 `doc_map`（编号、来源、章节、原文、`kind`） |
| `citations_from_doc_map(doc_map)` | L57 | 把同一份清单渲染成「引用出处」文本，经 SSE `type:'citations'` 推给前端 |

正文里 `[n]` 指原文片段、`[Gn]` 指知识图谱推断。

### text_clean.py — PDF 碎行清洗

[text_clean.py](../../src/api/text_clean.py) 被 `scripts/export_corpus.py`、`/admin/corpus` 网页语料导出与前端引用渲染共用同一份实现（去孤立页码、去短破折号行、把硬换行断句接回去）。

### readiness.py — 就绪探针

[readiness.py](../../src/api/readiness.py)（49 行）服务 `GET /ready`：检查向量库与必要目录是否就绪，供部署流水线判「可以放流量」。

### setup.py — 模型配置接口

### setup.py — 模型配置接口

> 安全策略：首次配置放行；服务已配置后再改需本机操作或 `MONITOR_TOKEN`。

| 端点 | 说明 |
|------|------|
| `GET /setup/status` | 当前配置状态（脱敏） |
| `POST /setup/llm` | 保存用户配置（落盘 `data/user_config.json`，立即生效无需重启） |
| `POST /setup/test` | 测试连接（`_friendly_llm_error` 转译错误） |

### security.py — 三个纯 ASGI 中间件

> 不读 body、不缓冲，对 SSE 流式透明。挂载顺序（外→内）：安全头 → 大小限制 → 限流 → CORS → 路由（被限流的 429 也带 CORS/安全头）。

| 类 | 行号 | 说明 |
|----|------|------|
| `SecurityHeadersMiddleware` | L47 | CSP / nosniff / X-Frame-Options 等安全响应头（可选 HSTS） |
| `GlobalRateLimitMiddleware` | L104 | 全局 IP 级兜底限流（`global_rate_limit_per_minute=120`，静态资源不计） |
| `RequestSizeLimitMiddleware` | L180 | 请求体大小限制（默认 8MB，超出 413） |

## 5.2 src/core/ — 核心与横切设施

### config.py — 全局配置 Settings

[config.py](../../src/core/config.py) 的 `Settings(BaseSettings)`（L12），pydantic-settings 从 `.env` 读取。主要配置组：

| 组 | 关键项（默认值） |
|----|------|
| LLM | `llm_api_key`（空）/ `llm_base_url`（deepseek）/ `llm_model`（deepseek-chat）/ `llm_fallback_model` / `llm_temperature=0.7` / `llm_max_tokens=2000` / `llm_request_timeout=60` / `llm_max_retries=2` / `llm_ttft_timeout=6.0` / `llm_shared_http_client=True` |
| 视觉转录 | `vision_model`（sensenova-6.8-flash-lite）/ `vision_enabled=False` / `vision_dpi=200` / `vision_max_tokens=16000` / `vision_page_interval_sec=30` / `vision_cache_dir` |
| 检索模型 | `rerank_model`（bge-reranker-base）/ `embedding_model`（bge-small-zh-v1.5，512 维 CPU）/ `torch_num_threads=8` / `rerank_max_concurrent=2` / `embedding_max_concurrent=4` |
| 分块/召回 | `chunk_size=1000` / `chunk_overlap=100` / `retrieval_top_k=50` / `rerank_enabled=True` / `rerank_pool_size=10`（候选池）/ `rerank_anchor_k=3`（直通条数）。注入总数 6 = 直通 3 + 尾部精排 3，**条数写在调用点**（`chat_agent.py` 强查 `top_k=6`、轻查 3；`eval_endpoints.py` 评测端点 6），`rerank_top_k=5` 现在只是 `rerank_documents()` 的默认返回条数，主链路不读它 |

| 工具与编排 | `tool_max_rounds=3` / `entertainment_light_retrieval=True` / `entertainment_context_chars=150` |
| 圆桌 | `roundtable_max_speeches_per_speaker=4`（含开场）/ `roundtable_max_llm_calls=24`（只计讨论阶段应用层调用）/ `roundtable_checkpoint_db_path` |
| 服务 | `api_host=127.0.0.1` / `api_port=8000` / `app_workers=1` / `app_reload=False` / `cors_origins=*` |
| 限流/安全 | `rate_limit_per_minute=10`（每人每分钟提问）/ `rate_limit_per_day=300` / `upload_limit_per_day=20` / `upload_max_mb=10` / `security_headers_enabled=True` / `global_rate_limit_per_minute=120` / `max_request_body_mb=8` |
| 持久化路径 | `session_db_path` / `accounts_db_path` / `monitor_db_path` / `feedback_db_path` / `memory_db_path` / `chroma_persist_dir` / `graph_dir` 等 |
| 账号 | `auth_cookie_name=gkrm_session` / `auth_cookie_secure=False` |
| 图谱 | `graph_rag_enabled=True` / `graph_auto_build=True` / `graph_build_batch=6` / `graph_hops=2` / `graph_max_edges=30`（触发判据只有实体覆盖缺口，两条阈值已删） |
| 注入 | 单条不设字符上限（10-20 删除 `inject_doc_chars` 与 `_clip_at_sentence`），块整块进 prompt |
| 上下文预算 | `persona_context_tokens=32768`（每次模型输入总额，先留输出再装本轮问题、检索证据、近期完整问答、示例/世界书/记忆）/ `max_history_turns=20` |
| 功能开关 | `memory_enabled=False` / `context_compression_enabled=False` / `web_search_enabled=True` / `roundtable_summary_enabled=True` / `light_chat_enabled=False` |

### llm.py — LLM 封装（全项目统一入口）

| 函数/类 | 行号 | 说明 |
|---------|------|------|
| `get_chat_llm(*, with_fallback=True, **kwargs)` | L93 | 统一工厂：注入用户/环境 LLM 配置（经 `runtime_config.resolve`）、超时、重试、fallback 模型与共享 httpx 异步客户端（连接池复用） |
| `ainvoke_nonempty(...)` | L165 | 非流式空响应检测 + 重试（最多 2 次） |
| `astream_nonempty(...)` | L203 | 流式版：空壳响应重试 + 首 token 超时（`llm_ttft_timeout`）；只在未推 token 时重试才安全 |
| `LLMNotConfiguredError` / `LLMEmptyResponseError` | L25/L34 | 未配置 / 空响应重试耗尽 |

### state.py — AgentState

`AgentState(TypedDict)`（L16）：请求级状态——输入、检索结果、各 Agent 输出、对话历史、角色人设、流式回调、错误状态。服务于 analysis 等函数式智能体（chat_agent 主链路不经 state；`verification` 字段仅为兼容保留，已无核查智能体写入）。

### 其他 core 模块

| 模块 | 关键内容 |
|------|---------|
| [session_store.py](../../src/core/session_store.py) | `SessionStore`（L18）+ `get_store()`：会话 SQLite 写穿持久化（load_recent/delete_expired） |
| [accounts.py](../../src/core/accounts.py) | `hash_password`/`verify_password`（pbkdf2）、`create_user`/`authenticate`、`create_session`/`get_user_by_session`、`delete_account`（注销清理）、`purge_expired_sessions` |
| [memory.py](../../src/core/memory.py) | `MemoryStore`（L77）；`extract_and_store`（L197，异步 LLM 抽取用户事实 → 嵌入 → 相似度去重合并）；`retrieve_memory_block`（L251，按 query 相似度取记忆块） |
| [monitor.py](../../src/core/monitor.py) | `UsageMonitor`（L21）+ `get_monitor()`：记录 token/费用/延迟/缓存命中/错误/阶段耗时 → `/admin/stats` 与成本日报 |
| [feedback.py](../../src/core/feedback.py) | `FeedbackStore`（L23）：用户反馈 SQLite 闭环 |
| [runtime_config.py](../../src/core/runtime_config.py) | `load`/`save`/`resolve`/`reset`：浏览器配置页落盘 `data/user_config.json`，优先于 .env |
| [content_filter.py](../../src/core/content_filter.py) | `contains_sensitive` / `sanitize_output` / `refusal_message` |
| [logger.py](../../src/core/logger.py) | `get_logger`（request_id 注入）、`stages_begin`/`stage_mark`/`stages_snapshot`（阶段耗时追踪） |
| [llm_json.py](../../src/core/llm_json.py) | `extract_json(text)`：从 LLM 输出鲁棒抽取 JSON |
| [utils.py](../../src/core/utils.py) | `strip_doc_ext` 等杂项 |

## 5.3 src/retrieval/ — 检索组件

| 模块 | 关键类/函数 | 说明 |
|------|------------|------|
| [embedder.py](../../src/retrieval/embedder.py) | `Embedder`（L26）/ `get_embedder()` | bge-small-zh-v1.5 嵌入（CPU，512 维）；query/document 向量化带缓存与并发信号量（`embedding_max_concurrent`） |
| [chunker.py](../../src/retrieval/chunker.py) | `AdaptiveChunker`（L45）/ `chunk_elements` / `chunk_text` | 自适应分块（按句子边界，`chunk_size=1000` / `overlap=100`） |
| [hybrid_search.py](../../src/retrieval/hybrid_search.py) | `BM25Index`（L17） | rank-bm25 封装（中文分词 + jieba 类分词） |
| [advanced_search.py](../../src/retrieval/advanced_search.py) | `advanced_retrieval`（L262）/ `fuse_by_class`（L198）| **混合检索主管线**：双通道召回 → RRF 融合（每类一票 + 类间权重）→ 重排。融合是纯函数 `fuse_by_class`：类内按最好名次合成一票，类间再乘 `rrf_vector_weight` / `rrf_bm25_weight`，所以开关改写不改变两类票数比。配套：BM25 磁盘缓存（`_ensure_bm25_ready` L84 / `invalidate_bm25_cache` L131 / `_load_all_documents` L144）。Multi-Query + HyDE 已整体删除。 |
| [reranker.py](../../src/retrieval/reranker.py) | `Reranker`（L70）/ `get_reranker()`（L287）/ `rerank_documents`（L295） | bge-reranker Cross-Encoder 精排；只对候选池尾部做精排（`rerank_pool_size=10`、`rerank_anchor_k=3` 直通），每对 500 字符 / 512 token（bge-reranker-base 上限 514）；精排分数 LRU 缓存 2000 条（`_score_cache_get/_put`，含文档内容指纹）；并发上限 `rerank_max_concurrent` |
| [stitch.py](../../src/retrieval/stitch.py) | `is_markdown`（L19）/ `needs_continuation`（L23）/ `with_continuation`（L34） | 块尾续接：按 metadata 的 `cont_tail` 把下一块首句补在断句处；markdown 语料整类不接 |
| [corpus_filter.py](../../src/retrieval/corpus_filter.py) | `clean_chunk`（L134）/ `clean_chunks`（L150）/ `is_front_matter`（L83）/ `body_density`（L104） | 向量化前清洗前置页（版权页、目录、OCR 噪声）；改文本必须重新 embed |
| [trace.py](../../src/retrieval/trace.py) | `RetrievalTrace`（L28） | 检索过程追踪（分阶段条数/耗时），供剖析脚本与日志使用 |
| [source_profile.py](../../src/retrieval/source_profile.py) | `classify_source`（L125）/ `get_source_weight`（L143） | 按文件名分类语料为 original/oral/anchor/artificial/secondary 并给权重（secondary=二手解读 0.25 强降权） |
| [knowledge_graph.py](../../src/retrieval/knowledge_graph.py) | `build_knowledge_graph`（L306）/ `retrieve_graph_context`（L571）/ `should_trigger_graph_retrieval`（L650） | GraphRAG：行式三元组抽取（`实体\|关系\|实体\|证据`，绕开上游结构化输出故障）、批间熔断（连续 5 批 0 三元组中止）+ tmp 断点续建、失败 1 小时退避、空图谱不算已存在（`graph_exists` 要求 entities>0）；查询期：实体匹配 → BFS 子图（`graph_hops=2`）→ 渲染为上下文（`_render_graph_context`） |
| [context_compressor.py](../../src/retrieval/context_compressor.py) | `compress_docs`（L98） | LLM 上下文压缩（带语义缓存）；`context_compression_enabled=False` 默认关 |
| [ingest.py](../../src/retrieval/ingest.py) | `ingest_texts` / `ingest_texts_async` | 文本切块 + 嵌入 + 写入 collection（自建角色背景入库用） |

## 5.4 src/document_processing/ — 文档解析

| 模块 | 说明 |
|------|------|
| [parser.py](../../src/document_processing/parser.py) | PDF（pypdf）/ Markdown / TXT 解析为统一文档结构 |
| [vision_parser.py](../../src/document_processing/vision_parser.py) | 视觉模型转录：扫描版 PDF 逐页渲图 → 多模态 LLM 转录（`vision_model`），带页间限速、重试、缓存（`data/.vision_cache`）；仅 `init_persona_data.py --vision` 启用 |

## 5.5 根下散件

| 模块 | 说明 |
|------|------|
| [src/web_search.py](../../src/web_search.py) | 联网搜索（`web_search_provider=auto`，超时 8s，最多 8 片段）；服务于自建角色 research 链路 |
| [src/corpus_dedup.py](../../src/corpus_dedup.py) | 语料去重（OCR 碎片重组：按原文顺序拼接去重后重新分块，曾将 188,661 块降至 4,965） |
