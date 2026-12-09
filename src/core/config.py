"""
全局配置管理
使用 pydantic-settings 从环境变量和 .env 文件读取配置
"""

from pathlib import Path
from typing import Dict, List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局配置，从 .env 文件和环境变量自动加载"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,# 环境变量不区分大小写
    )

    # ---- LLM 配置 ----
    # 开源版：Key 允许为空——用户可以在浏览器「设置」页里填（落盘 data/user_config.json），
    # 也可以通过 .env 填。两者都为空时服务照常启动，只是调用 LLM 前会给出明确提示，
    # 而不是在 import 阶段抛一个看不懂的 pydantic 校验错误。
    # 优先级：用户填写 > .env > 此处默认值（见 src/core/runtime_config.py）
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    # 备用模型：主模型额度用完/不可用时自动切换（留空则不启用 fallback）
    llm_fallback_model: str = ""
    # 评测判官专用模型：留空则跟随 llm_model（自己评自己）。
    # 填上就与生成模型解耦——「谁的答案」和「谁打分」分开，避免同源自评。
    # 注意不同模型参数支持不同：kimi-k3 只接受 temperature=1（见 tests/eval_rag.py）。
    eval_judge_model: str = ""
    llm_temperature: float = 0.7
    llm_max_tokens: int = 2000
    llm_max_concurrent: int = Field(default=4, ge=1)
    llm_daily_token_budget: int = Field(default=1_000_000, ge=1)
    llm_stream_usage: bool = True
    # 稳定性：单次 LLM 请求超时（秒）+ 失败重试次数（默认重试 2 次）
    llm_request_timeout: float = 60
    llm_max_retries: int = 2
    # 首 token 超时（秒）：流式调用里「等第一个 token」的上限，超了立即放弃当次尝试并重试。
    # 上游中转偶发空壳时要挂到它自身超时才回 200+空内容（实测约 13s），等满就是白等；
    # 卡住这个上限后，空壳场景的代价从 13s/次 降到本值/次（见 llm.astream_nonempty）。
    # 取值依据：正常首 token 实测 1-3s，留 2x 余量取 6s，不会误杀慢生成。
    llm_ttft_timeout: float = 6.0
    # LLM HTTP 连接池跨请求复用（按事件循环隔离的共享 httpx.AsyncClient）。
    # 默认每个 ChatOpenAI 实例各建一个连接池，而本项目每请求都新建实例 →
    # 每次 LLM 调用都要重付 TCP+TLS 握手（走第三方中转实测 0.1-0.5s/次）。
    # 开启后全部异步调用复用同一连接池。单次请求超时仍由 llm_request_timeout
    # 在 openai SDK 层生效，不受此客户端影响。
    llm_shared_http_client: bool = True

    # ---- 多模态 PDF 转录（无文本层扫描件的救回路径）----
    # 场景：部分 PDF（如《传习录注疏》311 页里 310 页无文本层）走不到本地 OCR
    # （有元素就不触发），文本层里只剩版权页残文。这里改为「按页渲成图片 →
    # 交多模态模型转录正文」，不做任何本地 OCR 预处理。
    #
    # 模型名不能照着名字挑，必须实测「图片是否真进了上下文」：
    # 网关（token.sensenova.cn）当前 9 个模型里只有 sensenova-6.8-flash-lite 真支持
    # 视觉（图片贡献约 +300 prompt token，转录准确）。deepseek-v4-flash 是**假支持**——
    # 默认模式 4000 completion 全被 thinking 吃掉、finish_reason=length、正文为空；
    # 关掉思考（reasoning_effort=none）后回「无法识别您提供的图片内容」。
    # 换模型前请用 output/_probe_vision2.py 那套判据复测：
    #   ① usage.prompt_tokens 是否随图片显著上升（不升 = 网关忽略 image_url）
    #   ② finish_reason == "length" 且 completion 撞 max_tokens = 推理模型 thinking 吃光预算
    vision_model: str = "sensenova-6.8-flash-lite"
    vision_enabled: bool = False        # 总开关（init_persona_data.py --vision 才会真的走这条路）
    vision_dpi: int = 200               # 渲图分辨率：dpi=150 失败率 1/4、200 失败率 1/4，
                                       # 但 200 的识别更完整（页均 23-44s vs 13-49s）
    vision_max_tokens: int = 16000      # 单页转录上限。实测阶梯：
                                       #   4000 →《传习录注疏》p157 撞 length 只转 327 字
                                       #   8000 → 同一页完整 691 字、零繁体（单开本够用）
                                       # 但《阳明先生文录》是档案馆双页跨页高清扫描，
                                       # 一张图约 35 行竖排繁体、实测 400-500 字，
                                       # 8000 时 4 页里 3 页撞过 length（成功率 75%）。
                                       # 抬到 16000 给 thinking 留预算，正文不被挤掉。
    vision_temperature: float = 0.1     # 转录是照抄任务，不要创造性发挥
    # 页间节流（秒）：网关可持续 3-6 次/分。实测页均耗时分两类——
    # 单开本 9.3s（口诀）、双页跨页高清 94.7s（阳明先生文录，慢在 thinking），
    # 两者都在可持续区间内，但批量时留出间隔避免 429（实测突发即 429）
    vision_page_interval_sec: float = 30.0
    # 单页失败重试次数（含首次）。失败判据有四条：空 content、
    # finish_reason == "length"（思考/预算吃光，正文不完整）、
    # 模型回「无法识别图片」（网关忽略 image_url）、
    # 400 image resolution exceeds limit（请求非法，重试无用，见 pick_dpi）
    vision_max_retries: int = 2
    # 跨页扫描（一图两书页）是否切半转录。
    # 实测《阳明先生文录》1116 页全是 2592x1728 横版跨页图，每张 400-500 字：
    #   整张转录 → 成功率 75%、单页 126s
    #   切半转录 → 每次只 200-250 字，能一次转完（成功率接近 100%）
    # 竖排古籍右起阅读，所以右半先转。代价是请求数翻倍。
    vision_split_spread: bool = True
    # 单页超时（秒）：实测成功页 9.3-145.2s（跨页高清的最慢），
    # 留 1.5x 余量。定太小会把慢页误判成失败，白白重试一遍。
    vision_page_timeout_sec: float = 240.0
    # 断点续跑缓存：转录过且内容非空的页记在此文件，重跑时跳过。
    # 745 页约 6-8 小时，中途必须能续；缓存是纯文本，不入库。
    vision_cache_dir: str = "./data/.vision_cache"

    # ---- 并发 / 性能 ----
    # 重排总开关（2026-11-27）：False 时全链路不加载、不调用 Cross-Encoder，
    # 检索退化为「向量 + BM25 的 RRF 融合排名」，注入条数不变（仍 6 条），
    # 只是尾部不再精排（anchor_k 自动失效，因为 anchor 本来就只对精排有意义）。
    # 用途：低内存机器部署演示站 —— bge-reranker-base 单独吃 1.1GB，关掉后
    # 常驻内存从 ~1.8GB 降到 ~0.8GB，2G 机器才塞得下。
    # 模型名与精排参数全部保留，升配后把 RERANK_ENABLED 改回 true 即恢复全管线。
    rerank_enabled: bool = True
    # 重排序模型：默认 bge-reranker-base（278M，1.1GB）。
    # 实测（优化七十二，2026-08-30）：24 个真实查询 × 3 个教育区库的检索级 A/B，
    # base 与 v2-m3（2.27GB/560M）进入 prompt 的 top-15 文档集合 24/24 完全一致
    # （head5 集合亦 24/24 一致，仅内部顺序小幅换位 tau=0.908）；
    # 12 题端到端成对评估两者得分持平（忠实度 5.8 vs 5.5，噪声内）。
    # 重排耗时 1400ms → 370ms（~3.9x），模型加载也快一倍。
    # 如需 v2-m3 的极致精度：改 .env 的 RERANK_MODEL=BAAI/bge-reranker-v2-m3 即可。
    rerank_model: str = "BAAI/bge-reranker-base"
    # 重排序与向量化并发上限（CPU 推理有界并行：全串行浪费多核，全放开会互相抢占）
    rerank_max_concurrent: int = 2
    embedding_max_concurrent: int = 4
    # 精排候选池：RRF 之后取多少条交给 Cross-Encoder，精排完再按调用方要的条数截断。
    # 关键语义：这个值必须 **大于** 最终注入条数，精排才真正参与「选人」而不只是「排座」。
    # 旧实现把候选池等同于注入条数（candidate_limit=top_k），精排只能改顺序、改不了集合，
    # 2026-10-18 的视野实验因此完全测不出收益（110 题五维全在噪声层内）。
    # 成本：每条约 190ms（500 字 / 512 token，int8，CPU），10 条 ≈ 1.9s。
    rerank_pool_size: int = 10
    # 免精排直通条数（2026-10-20）：RRF 名次前 N 条不交给 Cross-Encoder，直接进上下文。
    # 动机：RRF 与精排的选人交集实测只有 2.80/5（15 题），说明精排会把 RRF 的头部整体换掉，
    # 而 RRF 第 1 名被换掉的题里，被换掉的往往正是原文出处（精排只看 query-段落对，
    # 不看这段在其他榜上的名次一致性）。折中做法：头部信 RRF，尾部信精排。
    # 调用方在 top_k 里给总注入条数，anchor_k 从里面划出前 N 条，剩下交给精排选。
    # anchor_k=0 等价于旧行为（全池精排），脚本与 A/B 仍可用老口径。
    rerank_anchor_k: int = 3
    # 重排模型 int8 动态量化（只量化 encoder 层 Linear）：
    # 实测（bge-reranker-v2-m3，CPU 8 线程，真实语料）5 对 1925→1223ms（1.57x），
    # 排序一致度 0.8-0.98（翻转集中在分差毫厘之间的近并列对，不影响头部选择）。
    # 转换一次性 ~2.3s，在启动预热线程里完成。torch 2.13 下整模型量化有兼容问题，
    # 必须只量化 encoder 层；量化失败自动回退 fp32。
    rerank_int8_quantize: bool = True
    # torch 推理线程数：建议 = 物理核数 // rerank_max_concurrent（16 核 / 2 并发 = 8），
    # 单请求也够快（8 线程 ≈ 16 线程的 95%），并发时不互相抢占
    torch_num_threads: int = 8

    # ---- Embedding 配置 ----
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dimension: int = 512
    embedding_device: str = "cpu"

    # ---- 检索配置 ----
    chunk_size: int = 1000
    chunk_overlap: int = 100
    retrieval_top_k: int = 50
    # 精排函数的默认返回条数。主链路不依赖它：主链路显式传 top_k（总注入条数），
    # 精排那一段拿的是「池子减掉 anchor 后剩下的尾部」，条数由池子推出来。
    rerank_top_k: int = 5

    # RRF 融合的类间权重：一类 = 一种召回通道（vector / bm25）。
    # 每类内部只留一条榜（原问），所以类权重就是「语义 vs 关键词」的相对话语权；
    # 要调两者的相对权重改这两个值即可。
    rrf_vector_weight: float = 1.0
    rrf_bm25_weight: float = 1.0

    # 【已删除 2026-10-22】检索查询改写（Multi-Query + HyDE）整体移除。
    # 历史：10-18 因三轮剂量实验测不出增益而删除（484 行），10-19 发现那批实验混了
    # 两个变量（旧融合把榜拍平累加，开改写顺带把向量:BM25 从 1:1 变成 4:3）而恢复为
    # 默认关闭；10-22 按作者要求彻底删除。删除前它已是死配置——默认关闭，生产从未启用。
    # 连带清掉的四个配置项：skip_rewrite_max_chars / rewrite_deadline_sec /
    # rewrite_timeout_sec / rewrite_enabled。若 `.env` 仍写着它们，pydantic 会因
    # extra=forbid 启动报错，需要一并删掉。


    # 【已废弃 2026-09-30】娱乐区"是否保留轻量检索"这个分区开关已取消：
    # 现在由模型通过 search_library 的 strong 参数自行选择力度，API 层不再预判分区。
    # 参考数据（仍成立）：娱乐区轻量召回 top-3 实测中位仅 23ms（persona_fengge 102 条
    # 语料，bge-small-zh CPU），而 Cross-Encoder 重排要 10421ms —— 真正贵的是重排与
    # 改写（LLM 往返），不是检索本身。保留字段仅为兼容旧 .env，读写它不再有任何效果。
    entertainment_light_retrieval: bool = True
    # 娱乐区单条上下文字符上限：3 条 × 150 = 450 字，够唤起细节又不撑大 prefill
    entertainment_context_chars: int = 150

    # 【已废弃 2026-09-30】轻聊快速通道（整句白名单 → 跳过检索直答）已删除。
    # 寒暄现在由 chat_agent 的模型自行决定"不检索 / 轻量检索"；
    # 模型不调工具时同样是 1 次 LLM 往返，不比为规则快速通道慢。
    # 保留字段仅为兼容旧 .env，读写它不再有任何效果。
    light_chat_enabled: bool = False

    # 检索力度不再按角色分区走两条路，而是由检索工具 search_library 的 strong
    # 参数在运行时决定（framework/chat_agent.py）：
    #   strong=True  → 强检索：向量/BM25 混合召回 + RRF 前 3 直通 + 尾部精排选 3
    #                  + 知识图谱，6 条带来源
    #   strong=False → 轻量检索：仅向量+BM25 召回 top-3，作为软背景、不带来源
    # 模型按请求性质自选；工具描述里带本区倾向提示，所以合并路由不会把娱乐区
    # 拖进全管线（教育区偏 true，娱乐区偏 false）。已无 parse 期的分区判据函数。
    # 为什么这么分：教育区要凭据、可溯源，值一次额外 LLM 往返（3-8s）换"不该查时
    # 一次都不查"；娱乐区检索是 23ms 的软背景、靠角色卡撑人设，加一次往返得不偿失。
    #
    # 工具轮次上限：模型最多请求几轮检索（下限被夹在 1，见 chat_agent 里的
    # max(1, ...)）。
    #
    # 2026-09-30 由 1 调到 3（编排层改由 chat_agent 承担）：一对一的检索决策权
    # 完全交给模型，给它多轮空间做"多角度追查"（第一轮查原话 → 不够 → 换角度再查），
    # 最多 3 轮检索 + 1 轮收尾作答（收尾轮不带工具，保证拿到资料后能逼出答案）。
    #
    # 代价要知情（旧注释的实测结论仍然成立）：每多一轮 ≈ +3-5s 检索 + 一次 LLM 往返。
    # 模型直答时仍只烧 1 次；只有它自己连续要资料才会走满 3 轮。
    # 如果观察到首字延迟明显恶化，回退方向是把这里调回 1 或 2，不必改代码。
    tool_max_rounds: int = 3

    # ---- 圆桌会议 / 争鸣（LangGraph 主持人拓扑）----
    # 每场会议中，单个角色的发言次数上限（含开场陈述）。作用有两个：防止某位角色
    # 霸占全场；给"自主讨论"一个**可数学收敛的终点**——全员配额耗尽即自然散会，
    # 不必靠提示词劝模型"该收了"。它**不参与任何胜负判定**（圆桌已去掉裁判）。
    roundtable_max_speeches_per_speaker: int = 4
    # 讨论阶段的应用层模型调用预算：开场、投标及校验重试、后续发言均计入。
    # 每轮投标前预留一次发言的额度；用户点将与代班主持共用同一预算。
    # SDK 网络重试、备用模型与纪要旁路不受此计数约束，不等同于物理 HTTP 请求上限。
    roundtable_max_llm_calls: int = 24
    # 是否在会议结束后生成纪要（分歧地图）。关掉则只留发言记录，省一次调用。
    roundtable_summary_enabled: bool = True
    # 会议中途挂起（用户当主持人、等前端回填下一位发言人）时，图状态落在哪个 SQLite。
    # 用 checkpoint 落盘而非内存 Event 的原因：挂起可能跨进程/跨重启——用户完全可以
    # 关掉页面、明天再回来点将。多 worker 部署下也只有落盘方案不会丢选择。
    roundtable_checkpoint_db_path: str = "./data/roundtable_checkpoints.db"

    # 自建角色总量上限（全站）：无账号体系阶段防"脚本批量造角"撑爆磁盘与向量库。
    # 上线账号体系后可按用户单独限额，届时调大或取消全局上限。
    max_custom_characters: int = 200

    # ---- 存储配置 ----
    chroma_persist_dir: str = "./chroma_db"
    log_dir: str = "./logs"

    # ---- Agent 配置 ----
    max_history_turns: int = 20
    # 一对一生成上下文总额，含模型回复额度和工具定义。按部署所用模型窗口设置。
    persona_context_tokens: int = Field(default=32768, ge=1)
    # 超出持久化窗口的轮次合并为滚动摘要；字符上限由代码校验。
    history_summary_max_chars: int = Field(default=1000, ge=1)
    # 检索前的相关历史摘要在请求内执行，超时回退当前问题，避免拖住回答。
    history_query_summary_timeout: float = Field(default=8.0, gt=0)

    # ---- API 配置 ----
    production_mode: bool = False
    readiness_collections: str = "persona_jung,persona_adler,persona_wangyangming"
    readiness_cache_seconds: float = Field(default=30, gt=0)
    warmup_enabled: bool = True
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    # CORS 允许来源，逗号分隔；上线后务必填具体域名（如 https://example.com）
    cors_origins: str = "*"
    # uvicorn worker 数：BM25 检索等纯 Python 计算吃 GIL，单 worker 下并发会串行排队；
    # 多 worker 可线性提升并发吞吐（代价：每个 worker 独立加载模型 ~2.5GB 内存）。
    # 8GB 服务器建议 2，16GB 建议 4；限流/答案缓存为进程内实现，多 worker 时各算各的。
    app_workers: int = 1
    # 开发调试时设置 APP_RELOAD=1 启用热重载；默认关闭，避免文件变动触发服务重启
    app_reload: bool = False

    # ---- 上线安全：限流 / 配额 / 上传限制 / 会话持久化 ----
    rate_limit_per_minute: int = 10      # 每人每分钟最多提问次数
    rate_limit_per_day: int = 300        # 每人每天最多提问次数
    upload_limit_per_day: int = 20       # 每人每天最多上传文档数
    upload_max_mb: int = 10              # 单文件大小上限（MB）
    session_db_path: str = "./data/sessions.db"   # 会话持久化 SQLite 路径
    session_ttl_days: int = 7            # 会话保留天数（过期自动清理）

    # ---- 网络防护（上线前请核对） ----
    security_headers_enabled: bool = True     # 安全响应头（CSP / nosniff / X-Frame-Options 等）
    security_hsts_enabled: bool = False       # HSTS：仅在 HTTPS（nginx 反代 + 证书）下开启
    global_rate_limit_per_minute: int = 120   # 全局兜底限流：单 IP 每分钟请求上限（静态资源不计）
    max_request_body_mb: int = 8              # 单请求体大小上限（MB），超出直接 413

    # ---- 账号系统 ----
    accounts_db_path: str = "./data/accounts.db"  # 用户/登录会话 SQLite 路径
    auth_cookie_name: str = "gkrm_session"        # 登录会话 Cookie 名（HttpOnly）
    auth_cookie_secure: bool = False              # HTTPS 部署时设 True（Cookie 仅经加密连接发送）

    # 上下文智能压缩（实验性）：生成前用 1 次 LLM 调用把检索 chunk 压成面向问题的
    # 摘要（~150 字/条），替代 450 字硬截断——prefill 省 2/3、聚焦问题；代价是
    # 生成前多 2-6s（相似问题命中缓存后为 0）。默认关闭，按 A/B 评估数据决定。
    context_compression_enabled: bool = False

    # ---- 用户长期记忆 ----
    # 跨会话记住登录用户的背景/偏好/关注主题（匿名用户不建记忆，无跨会话身份）。
    # 提取：每轮回答返回后异步 1 次 LLM 调用（≤400 token）；注入：profile 常驻
    # + 主题记忆按查询向量 top-3 命中。账号注销时全量删除（隐私承诺）。
    memory_enabled: bool = False
    memory_db_path: str = "./data/memory.db"

    # ---- 成本 / 监控 ----
    monitor_db_path: str = "./data/usage.db"     # 用量记录 SQLite 路径
    monitor_token: str = ""              # 运维令牌，留空时管理接口关闭
    cost_input_per_1m: float = 1.0       # 元 / 百万输入 token（DeepSeek-chat 约 1 元）
    cost_output_per_1m: float = 2.0      # 元 / 百万输出 token（DeepSeek-chat 约 2 元）

    # ---- 意见反馈 / 管理后台 ----
    # 用户反馈（意见/bug/建议）落盘 SQLite，管理后台 /admin 直接查看与标记处理。
    feedback_db_path: str = "./data/feedback.db"  # 用户反馈 SQLite 路径
    # 访问管理后台（/admin 页面 与 /admin/dashboard、/admin/feedback 读取接口）的令牌，
    # 复用 monitor_token；留空则任何人可看（上线务必设置），提交反馈接口本身不需要 token。

    # ---- 自建角色：网络搜索辅助创建 ----
    # 创建热门人物时，用网络搜索收集公开资料辅助生成人设与背景知识库。
    # 默认开启；若部署环境无外网或希望纯手工录入，设为 false。
    # provider: auto 依次尝试 bing/baidu/ddg；也可指定单一引擎 bing/baidu/ddg
    web_search_enabled: bool = True
    web_search_provider: str = "auto"
    web_search_max_results: int = 8      # 收集多少个搜索结果片段
    web_search_timeout: float = 8.0      # 单次抓取超时（秒）

    # ---- 知识图谱 RAG（GraphRAG 增强层）----
    # 在向量/BM25 检索之外，额外用「实体-关系」知识图谱做结构化检索增强：
    # 构建期：用 LLM 从入库 chunk 批量抽取三元组（实体--关系-->实体 + 证据片段），落盘 JSON；
    # 查询期：对齐查询实体 → k 跳子图扩展 → 把结构化关联 + 原始证据补进检索结果。
    graph_rag_enabled: bool = True       # 总开关；图谱文件不存在时自动降级（不影响原检索）
    graph_auto_build: bool = True        # 角色首次被对话且图谱缺失时，自动后台构建（常驻可用，无需用户点按钮）
    graph_dir: str = "./data/persona_chat/graphs"  # 图谱 JSON 持久化目录（按 collection 名）
    graph_build_batch: int = 6           # 构建时每批送入 LLM 的 chunk 数（太大降质量、太小题太多）
    graph_build_max_chunks: int = 4000  # 单 collection 最多抽取多少 chunk（防爆 token，超大库截断）
    graph_hops: int = 2                  # 查询期子图扩展跳数
    graph_top_entities: int = 6         # 种子实体上限；只数「字面命中」的实体（2026-10-21 删了补位，见 knowledge_graph._literal_seeds）
    # 种子实体的最小字数（2026-10-20）：单字实体（「三」「心」「梦」「水」）在任何含该字
    # 的问题里都拿满分 3.0（_match_query_entities 是纯子串匹配），必然挤进 top-6 种子，
    # 再经 2 跳把邻边全拉出来，30 条上限一次打满。实测 15 题里图谱证据占条目 80.4%、
    # 字符只占 10.1%，中位 28 字，一半是不到 30 字的碎片。
    # 只拦「当种子」，不删实体本身：jung 图谱 77 个单字实体挂着 474 条关系（4.7%），
    # 从别的正当种子经 BFS 走到它们时，那些关系仍然是有用的知识。
    graph_min_seed_len: int = 2
    graph_max_edges: int = 30           # 子图返回的关系条数上限（控制上下文长度）
    # 最终并入上下文的图谱证据条数上限（2026-11-27）。
    # 与 graph_max_edges 的分工：max_edges 管 BFS 搜多宽，max_evidence 管注入多少条。
    # 定 8 的依据：实测一次图谱调用固定打满 30 条，而多轮里模型一轮会调两次检索工具
    # （adler 组第 2 轮 = 6×2 原文 + 30×2 图谱 = 72 条），原文被 60 条推断淹没。
    # 图谱证据中位 28 字，占条目 80.4% 却只占字符 10.1%——条数多、信息密度低，
    # 最该先卡的就是条数，不是字数。
    graph_max_evidence: int = 8
    # 二跳边的支撑度门槛（2026-10-21）：支撑度 = 该边另一端在种子一跳邻域里有几个邻居。
    # 实测 79.7% 的二跳边支撑度只有 1——它们只是从某个跳板伸出去的孤边，会顺着一条偶然
    # 的邻接把整串无关关系拖进来（bad case：题「价值必须建立在社会意义之上」经
    # `约翰 —仇恨→ 社会` 把约翰 47 条罪犯案例整批拉进，30 格里占 20 格）。
    # 设 2 表示「另一端除了跳板，还要被种子邻域里别的节点指到」才算有支撑。
    graph_min_edge_support: int = 2
    # 本体级枢纽：直接写名字，不再从度数比例猜（2026-10-21）。
    # 图谱文件里没有「谁是主角」这个字段。此前用「节点度数 / 全图关系数 >= 15%」猜，实测
    # 能圈中五个人物的本体（张雪峰 74%、王阳明 50%、峰哥 21%、荣格 21%，阿德勒 5% 不命中），
    # 但 15% 是拟合出来的阈值：峰哥在图里是两个节点（「峰哥亡命天涯」61.1%、「峰哥」21.2%），
    # 比例判据只稳稳拦住其中一个，另一个靠的是余量碰巧够。
    # 现在按 collection 名写死本体名（可写多个同指称呼）。名字对不上时该库视为没有枢纽、
    # 闸门自动关闭——宁可不挡，也不误挡。
    # 闸门作用：枢纽节点参与的边，另一端必须在问题命中实体（白名单）里，否则这条边既不收、
    # 也不继续跳。原因：王阳明 101 条本体边、张雪峰 363 条，远超 30 条上限，而 w 全是 1，
    # 取前 30 就等于取关系数组里最早的那 30 条，十道题里有六道拿到的证据逐字相同。
    graph_hub_entities: Dict[str, List[str]] = {
        "persona_wangyangming": ["王阳明"],
        "persona_jung": ["荣格"],
        "persona_adler": ["阿德勒"],
        "persona_fengge": ["峰哥", "峰哥亡命天涯"],
        "persona_zhangxuefeng": ["张雪峰"],
    }
    graph_evidence_chars: int = 260     # 单条证据片段截断字符数
    graph_context_chars: int = 2200     # 图谱上下文总字符上限

    # ---- 知识图谱触发 ----
    # 判据只有一条：查询命中的图谱实体未被文本结果覆盖（概念覆盖缺口）。
    # 历史上的两条阈值信号都已删除：
    #   「top rrf_score < 0.03」—— RRF 分数由来源权重决定（oral 单类约 0.0246、
    #     anchor 约 0.0328），阈值切的是来源类型不是相关性，独立只多触发 1/98 题；
    #   「文本召回条数 < 3」—— 注入固定 5 条，正常路径永远走不到，是死兜底。
    # 实测删除后触发率 85/98（86.7%），100% 来自实体覆盖缺口。

    # 注入长度不设上限（2026-10-20 删除 inject_doc_chars=1500）：
    # 块长度由 chunker 决定（max_size=chunk_size + overlap，短尾合并最多到 max+min-1），
    # 注入时整块进 prompt，不再二次裁剪。此前那道「单条上限」是照旧口径 [:1000] 的
    # 延续，实测全库 5700 个块里只有 5 个超过 1500，限制本身空转，却留下一条
    # 「注入的还不是原文全文」的疑点。

    def get_chroma_path(self) -> Path:
        """返回 ChromaDB 持久化路径"""
        return Path(self.chroma_persist_dir)

    def get_log_path(self) -> Path:
        """返回日志目录路径"""
        path = Path(self.log_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path


# 全局单例
settings = Settings()
