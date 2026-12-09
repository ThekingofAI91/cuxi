"""
llm.py — ChatOpenAI 统一工厂

所有 LLM 调用统一走 get_chat_llm()，保证超时、重试、模型参数一致：
- request_timeout：单次请求超时，防止上游 API 挂起时 SSE 流永久卡住
- max_retries：网络抖动/5xx 自动重试
- 备用模型：配置 llm_fallback_model 后，主模型报错（额度用完/不可用等）
  时自动切换到备用模型（with_fallbacks，对调用方透明）
- 连接池复用：异步调用共享按事件循环隔离的 httpx.AsyncClient，
  省掉每次调用重付 TCP+TLS 握手（见 _shared_async_http_client）
- 具体场景的 temperature / max_tokens 仍由调用方通过 kwargs 覆盖
"""

import asyncio
import threading
from typing import Any

from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from src.core.config import settings
from src.core.runtime_config import resolve as resolve_llm_config


class LLMNotConfiguredError(RuntimeError):
    """尚未配置 LLM API Key。

    开源版把这个 Key 交给使用者自己填（浏览器设置页或 .env）。
    这里抛业务异常而不是让它变成 401/网络错误，是为了让上层能识别出
    「配置缺失」这一种情况并给出人话提示，而不是让用户对着一串 traceback 猜。
    """


class LLMEmptyResponseError(RuntimeError):
    """上游连续返回空响应，重试与首 token 超时都已耗尽。

    这是一种「业务失败」而非「配置错误」：调用方不该再退回任何无资料的兜底
    生成（那会给出看似有据、实则凭空的回答），而应把失败如实透出，
    由 API 层推 error 事件让用户重试。

    抛出时**必然**尚未推送过正文 token——因为判据就是「累积正文为空」，
    正文只要产出过一轮就不会走到这里。（这是推论，不是"必须抢在首个 token
    之前抛"的时序要求：start / thinking 事件早在管线开跑前就发出去了，
    这里说的 token 专指正文。）

    docs：本轮已经花掉的检索结果。随异常带出**只为排查留证，不推给用户**——
    收集它的 sink 是函数内局部变量，不挂在异常上就随栈销毁，
    于是"资料可用于排查"就成了一句空承诺。
    """

    def __init__(self, message: str = "", *, docs: list | None = None):
        super().__init__(message)
        self.docs = list(docs or [])


# ============================================================
# 共享 HTTP 连接池（按事件循环隔离）
# ============================================================
# 默认每个 ChatOpenAI 实例自建一个 httpx.AsyncClient，而本项目每次请求都会
# get_chat_llm() 新建实例 → 每次调用都是全新 TCP+TLS 连接，走第三方中转时
# 每次多付 0.1-0.5s 握手。共享连接池后，同一事件循环内的所有 LLM 调用复用
# 已建立的连接。
#
# 必须按事件循环隔离：httpx 连接池里的连接绑定创建时的 event loop，
# 跨 loop 复用（如测试里多次 asyncio.run）会拿到已死亡的连接报错。
# 单次请求超时不受影响——openai SDK 层按 request_timeout 对每个请求单独计时。
# 环境代理（HTTP_PROXY 等）仍按 httpx 默认 trust_env 行为生效。

_async_http_clients: dict[int, Any] = {}
_client_pool_lock = threading.Lock()


def _shared_async_http_client():
    """返回当前事件循环专属的共享 httpx.AsyncClient；不可用时返回 None（走默认行为）"""
    if not getattr(settings, "llm_shared_http_client", True):
        return None
    try:
        import httpx

        loop = asyncio.get_running_loop()
        key = id(loop)
        with _client_pool_lock:
            client = _async_http_clients.get(key)
            if client is None:
                # 事件循环销毁后 id 可能被复用，池子超过 4 个直接清空重建
                #（生产 uvicorn 单循环只会有 1 个条目）
                if len(_async_http_clients) > 4:
                    _async_http_clients.clear()
                client = httpx.AsyncClient(
                    # 兜底超时：正常情况下 openai SDK 按 request_timeout 计时，
                    # 这里只是防止裸连接池永不超时
                    timeout=httpx.Timeout(120.0, connect=15.0),
                    # 高并发下连接池放开：LLM API 的并发受业务限流约束，不会打爆上游
                    limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
                )
                _async_http_clients[key] = client
            return client
    except RuntimeError:
        # 无运行中的事件循环（同步上下文）：同步路径本就有独立的 client，不需要共享
        return None
    except Exception as e:
        print(f"[LLM] 共享连接池创建失败（回退默认行为）: {e}")
        return None


def _is_moonshot(kwargs: dict) -> bool:
    """这家（Kimi / Moonshot）不认 reasoning_effort，传了会 400。"""
    model = str(kwargs.get("model") or "").lower()
    base_url = str(kwargs.get("base_url") or "").lower()
    return "moonshot" in base_url or "kimi" in model or "moonshot" in model


def get_chat_llm(*, with_fallback: bool = True, **kwargs: Any) -> Runnable:
    """创建 ChatOpenAI 实例，默认注入超时/重试/模型/密钥配置。

    密钥与地址每次调用时从「用户填写 > .env > 默认值」解析，所以用户在设置页
    保存后无需重启服务即可生效。

    配置了 fallback_model 且调用方未显式指定 model 时，
    返回 主模型.with_fallbacks([备用模型])，主模型调用失败自动降级。

    with_fallback=False：返回裸 ChatOpenAI，不套 fallback 链。
    需要 bind_tools 的场景（工具调用）必须用这个——with_fallbacks 返回的是
    RunnableWithFallbacks，它没有 bind_tools 方法，直接调用会 AttributeError。
    代价是失去主模型故障时的自动降级，由调用方自己兜底（工具路径失败即回退直答）。
    """
    cfg = resolve_llm_config(settings)

    kwargs.setdefault("api_key", cfg["api_key"])
    kwargs.setdefault("base_url", cfg["base_url"])
    kwargs.setdefault("request_timeout", settings.llm_request_timeout)
    kwargs.setdefault("max_retries", settings.llm_max_retries)

    # 调用方显式传了 api_key（如测试注入）就尊重调用方，此时才允许"未配置"放行
    if not kwargs.get("api_key"):
        raise LLMNotConfiguredError(
            "尚未配置 LLM API Key：请打开页面右上角「设置」填写自己的 API Key，"
            "或在项目根目录的 .env 中设置 LLM_API_KEY。"
        )

    # 调用方显式传了 http_async_client 就尊重调用方（如测试注入 mock client）
    if "http_async_client" not in kwargs:
        shared = _shared_async_http_client()
        if shared is not None:
            kwargs["http_async_client"] = shared

    explicit_model = "model" in kwargs
    kwargs.setdefault("model", cfg["model"])

    # reasoning_effort 不是通用参数：OpenAI / DeepSeek 系认，Kimi 直接 400。
    # 设置页里 Kimi 是内置预设，开源用户很可能就选它，所以在这个唯一入口统一剥掉，
    # 免得每个调用点各写一遍「是不是 kimi」。
    if "reasoning_effort" in kwargs and _is_moonshot(kwargs):
        kwargs.pop("reasoning_effort")

    llm_type = ChatOpenAI
    if settings.production_mode:
        from src.core.llm_budget import MeteredChatOpenAI
        llm_type = MeteredChatOpenAI
        kwargs.setdefault("stream_usage", settings.llm_stream_usage)
        kwargs["max_retries"] = 0
    llm = llm_type(**kwargs)

    # 显式指定 model 的场景（如特殊用途模型）不套 fallback，避免行为被意外替换；
    # with_fallback=False 同样直接返回裸实例（bind_tools 需要）
    if explicit_model or not cfg["fallback_model"] or not with_fallback:
        return llm

    fallback = llm_type(**{**kwargs, "model": cfg["fallback_model"]})
    return llm.with_fallbacks([fallback])


# ============================================================
# 空响应容错（2026-08-29 新增；2026-09-29 加首 token 超时、删降级兜底）
# ============================================================
# 实测（deepseek-v4-flash 经第三方中转）：上游存在随机性故障——HTTP 200 但
# content 为空（约 13s 超时后返回空壳），发生率随时段波动，同一 prompt 前一分钟
# 成功、后一分钟全空。空响应不抛异常，ChatOpenAI 内置重试（针对网络错误/5xx）
# 不会触发。危害：图谱构建每批 0 实体白烧调用；主链路分析拿到空回答则本轮白跑。
#
# 对策：关键调用点用 ainvoke_nonempty / astream_nonempty 包一层——
# 空响应视为失败立即重试（再摇一次骰子，上游随机性下重试命中率很高；
# logs/server_main.log 实测 9 次空响应全部一次重试即命中）；
# 流式版本仅在"尚未向用户推送任何 token"时重试（此时重复推送风险为零，安全），
# 并额外卡一个「首 token 超时」——上游空壳会挂到它自身超时才回，等满纯属白等。
#
# 重试全耗尽后的表现由调用方决定：chat_agent 已不再回退「无资料直答」
# （会丢掉本轮检索资料），改为抛 LLMEmptyResponseError 明确失败。

_EMPTY_RETRY_ATTEMPTS = 2


def _is_empty_response(resp: Any) -> bool:
    content = getattr(resp, "content", None)
    return not (content and str(content).strip())


async def ainvoke_nonempty(
    llm: Runnable,
    messages: Any,
    attempts: int = _EMPTY_RETRY_ATTEMPTS,
    fallback_llm: Runnable = None,
):
    """ainvoke + 空响应重试。上游返回空壳（200 但无内容）时视为失败重试。

    fallback_llm：主模型 attempts 轮全空后切换备用模型再试一轮
    （实测中转故障时两个模型可能同时故障，但时段不同表现不同，值得一试）。
    """
    resp = None
    for i in range(attempts + 1):
        resp = await llm.ainvoke(messages)
        if not _is_empty_response(resp):
            return resp
        print(f"[LLM] 上游返回空响应（第 {i + 1} 次），重试…")
    if fallback_llm is not None:
        print("[LLM] 主模型持续空响应，切换备用模型重试")
        for i in range(attempts + 1):
            resp = await fallback_llm.ainvoke(messages)
            if not _is_empty_response(resp):
                return resp
            print(f"[LLM] 备用模型返回空响应（第 {i + 1} 次），重试…")
    return resp  # 全空则原样返回，由调用方按空内容走既有兜底


async def _aclose_quietly(stream: Any) -> None:
    """关闭被放弃的流（首 token 超时 / 中途异常），避免遗留未关闭的上游连接。"""
    aclose = getattr(stream, "aclose", None)
    if aclose is None:
        return
    try:
        await aclose()
    except Exception:
        pass


async def astream_nonempty(
    llm: Runnable,
    messages: Any,
    attempts: int = _EMPTY_RETRY_ATTEMPTS,
    ttft_timeout: float = None,
):
    """astream + 空响应重试 + 首 token 超时：逐 token 产出。

    两条失败判据，都只在「尚未向调用方推送任何 token」时才成立，所以都能安全重试：
      1. **首 token 超时**：上游空壳时会挂到它自身超时才回 200+空内容（实测约 13s），
         等满纯属白等 → 卡住 ttft_timeout（默认取 settings.llm_ttft_timeout）立即放弃；
      2. **整次流零 token**：正常结束但内容为空。
    首 token 一到就不再计时 —— 正常生成本来就可能较慢，不设整段上限。
    已推送过部分内容后失败一律不重试（否则会把内容重复推一遍）。

    重试全部耗尽时返回空（由调用方决定如何兜底），不在此处抛业务异常：
    空响应的「该怎么对外表现」是产品决策，不该由这层基础设施定。
    """
    timeout = (
        ttft_timeout
        if ttft_timeout is not None
        else getattr(settings, "llm_ttft_timeout", 6.0)
    )
    for i in range(attempts + 1):
        got = ""
        stream = llm.astream(messages).__aiter__()
        loop = asyncio.get_running_loop()
        ttft_deadline = loop.time() + timeout
        timed_out = False
        try:
            while True:
                # 只对第一个 token 计时；拿到后 wait=None（整段不再限时）
                wait = None
                if not got:
                    wait = ttft_deadline - loop.time()
                    if wait <= 0:
                        timed_out = True
                        break
                try:
                    chunk = await asyncio.wait_for(stream.__anext__(), timeout=wait)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    # 首 token 迟迟不来，放弃本次尝试（必然 got 为空）
                    timed_out = True
                    break
                token = getattr(chunk, "content", None) or ""
                if token:
                    got += token
                    yield token
        except Exception:
            if got:
                raise  # 已推送部分内容，交由调用方既有逻辑处理
            if i >= attempts:
                raise
            print(f"[LLM] 流式调用异常且无输出（第 {i + 1} 次），重试…")
            continue
        finally:
            # 覆盖所有放弃路径（超时 / 异常 / 调用方提前关闭），不留悬挂的上游流；
            # 正常读完的流再 aclose 是 no-op，无副作用。
            await _aclose_quietly(stream)
        if timed_out:
            print(f"[LLM] 首 token 超过 {timeout:.0f}s 无输出（第 {i + 1} 次），重试…")
            continue
        if got:
            return
        # 整次流空：未向调用方推送任何内容，安全重试
        print(f"[LLM] 上游返回空流（第 {i + 1} 次），重试…")
