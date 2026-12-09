"""
FastAPI 路由端点
提供名人对话查询、文档上传、健康检查等 API
"""

import asyncio
from copy import deepcopy
from hmac import compare_digest
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from openai import APITimeoutError

from framework.runtime import (
    set_scene_config,
    get_chroma_client,
    get_conversation_history,
    _summarize_old_turns,
)
from framework.roundtable import (
    MAX_ROUNDTABLE_CHARS,
    RoundtableConflictError,
    continue_roundtable,
    drop_roundtable_checkpoint,
    prepare_roundtable_choice,
    prepare_roundtable_start,
    roundtable_pending_choice,
    roundtable_snapshot,
)
from framework.legend import MAX_ACTION_CHARS as LEGEND_MAX_ACTION_CHARS
from framework.legend import StatePatchFilter as LegendStatePatchFilter
from framework.legend import extract_state_patch as legend_extract_state_patch
from framework.legend import stream_turn as legend_stream_turn
from scenes.persona_chat.legend_store import (
    MAX_NPCS as LEGEND_MAX_NPCS,
    MAX_ONLY_FIELDS as LEGEND_MAX_ONLY_FIELDS,
    MAX_STATE_FIELDS as LEGEND_MAX_STATE_FIELDS,
    LegendSave,
    apply_state_patch,
    delete_legend,
    generate_legend_id,
    list_legends,
    load_legend,
    normalize_fields,
    reset_state,
    save_legend,
    validate_new_save,
)
from src.core.config import settings
from src.core.state import AgentState
from src.core.session_store import get_store as _get_session_store
from src.core.logger import get_logger, set_request_id, stages_begin, stage_mark, stages_snapshot
from src.core.llm_budget import summary as llm_budget_summary, usage_for
from src.core.content_filter import StreamContentFilter, contains_sensitive, sanitize_output, refusal_message
from src.core.monitor import get_monitor
from src.core.feedback import get_feedback_store
from src.core import accounts
from src.api.doc_refs import (
    build_doc_map as _build_doc_map,
    citations_from_doc_map as _citations_from_doc_map,
)
from src.api.deps import (
    client_ip as _client_ip,
    character_for,
    check_data_owner,
    data_owner,
    check_rate as _check_rate,
    current_session_token as _current_session_token,
    get_current_user,
    set_auth_cookie as _set_auth_cookie,
    require_admin as _require_admin,
    require_operations,
    sampling_for as _sampling_for,
)
from src.api.graph_admin import (
    _GRAPH_BUILD_FAIL_AT,
    graph_job_building as _graph_job_building,
    run_graph_build as _run_graph_build,
)
from src.document_processing.parser import DocumentParser
from src.retrieval.chunker import AdaptiveChunker
from src.retrieval.embedder import get_embedder

# persona_chat 场景
from scenes.persona_chat.config import persona_chat_config

# 酒馆式提示词装配器（人设 + 性格 + 场景 + 世界书 + 示例对话 + 分区语气 + 后历史指令）
from scenes.persona_chat.prompt_builder import (
    build_character_prompt,
    build_persona_messages,
    build_post_history_directive,
    has_tavern_components,
    compose_lorebook_scan_text,
)

# 角色卡导出/导入（原生 JSON 格式，含世界书与示例对话）
from scenes.persona_chat.card_io import export_card, parse_card, CARD_FORMAT, CARD_VERSION
from scenes.persona_chat.skill_loader import resolve_persona_sections


from scenes.persona_chat.custom_store import (
    save_custom_character,
    delete_custom_character_file,
    generate_custom_id,
    is_valid_custom_id,
    collection_name_for,
    load_custom_characters,
)
from scenes.persona_chat.persona_builder import build_persona
from src.retrieval.ingest import ingest_texts_async
from src.retrieval.knowledge_graph import graph_path, graph_exists, load_graph

# 管理后台页面（/admin）所在目录
_FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"

router = APIRouter()


# ============================================================
# 请求/响应模型
# ============================================================

class UploadResponse(BaseModel):
    """上传响应"""
    document_id: str
    filename: str
    status: str


# ============================================================
# 会话存储（临时内存存储，后续可替换为 Redis）
# ============================================================

_session_store: dict[str, dict] = {}
_chat_tasks: dict[tuple[str, str], asyncio.Task] = {}


def _require_resource(kind: str, resource_id: str, owner: str, *, claim: bool = False) -> None:
    store = _get_session_store()
    allowed = (
        store.claim_resource(kind, resource_id, owner) if claim
        else store.resource_owner(kind, resource_id) == owner
    )
    if not allowed:
        raise HTTPException(status_code=404, detail="记录不存在")

# 答案缓存：用户::角色::问题 -> (expire_ts, 答案及前端返回字段)
# 只缓存"新会话首问"，避免带上下文的追问被错误命中
_ANSWER_CACHE: dict[str, tuple[float, dict]] = {}
_ANSWER_CACHE_TTL = 3600

# 用户长期记忆的异步提取任务引用集（防 GC：create_task 的返回值若不持有，任务可能被回收）
_MEMORY_TASKS: set = set()


def _persist_session_db(session_id: str) -> None:
    """把会话状态（归属角色 / 最近问题 / 路由 / 答案）写入 SQLite，重启后可恢复"""
    try:
        data = _session_store.get(session_id, {})
        store = _get_session_store()
        store.ensure(session_id)
        store.set_meta(
            session_id,
            character=data.get("character", ""),
            query=data.get("query", ""),
            route_history=data.get("route_history", []),
            final_answer=data.get("final_answer", ""),
        )
    except Exception as e:
        print(f"[History] 写入会话持久化失败: {e}")


def _admin_request(request: Request, token: str = "") -> None:
    if settings.production_mode:
        require_operations(request)
    else:
        _require_admin(request.headers.get("X-Admin-Token") or token)


@router.get("/admin/stats")
async def admin_stats(request: Request, token: str = ""):
    """
    成本 / 错误监控：今日与本周汇总（请求数、错误、缓存命中率、费用、平均延迟、按角色拆分）。
    配置 MONITOR_TOKEN 后需带 ?token=xxx 访问；留空则直接可看（上线前务必设置）。
    """
    _admin_request(request, token)
    monitor = get_monitor()
    return {
        "today": monitor.summary(monitor.since_start_of_day()),
        "week": monitor.summary(time.time() - 7 * 86400),
        "model_budget": llm_budget_summary() if settings.production_mode else None,
    }


# ============================================================
# 意见反馈 + 管理后台控制台
# ============================================================

class FeedbackIn(BaseModel):
    """用户提交的反馈（意见 / bug / 建议）"""
    content: str
    character: str = ""      # 提交时正在对话的角色（便于定位上下文）
    contact: str = ""        # 可选联系方式（QQ / 微信 / 邮箱），留空则匿名
    page: str = ""           # 来源页面标记


class FeedbackStatusIn(BaseModel):
    """管理端更新反馈处理状态"""
    status: str              # pending / resolved / replied
    reply: str = ""          # 仅 replied 时需要填写回复内容


@router.post("/admin/feedback")
async def submit_feedback(payload: FeedbackIn, request: Request):
    """
    用户意见反馈提交入口（**无需 token**，所有访客可提交）。
    落盘 SQLite，管理后台 /admin 直接查看与标记处理。

    限流独立分桶（bucket=feedback）：无鉴权端点必须限流，防脚本刷库。
    """
    ip = _client_ip(request)
    _check_rate(ip, per_minute=5, per_day=50, bucket="feedback")
    try:
        row = get_feedback_store().record(
            content=payload.content,
            character=payload.character,
            contact=payload.contact,
            page=payload.page,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    print(f"[Feedback] 收到反馈 from={ip} char={payload.character or '无'}: {payload.content[:50]}")
    return {"ok": True, "id": row["id"]}


@router.get("/admin/feedback")
async def list_feedback(request: Request, token: str = "", status: str = "", limit: int = 200):
    """管理端拉取反馈列表（需 token）"""
    _admin_request(request, token)
    store = get_feedback_store()
    return {
        "items": store.list(status=status or None, limit=limit),
        "counts": store.count_by_status(),
    }


@router.post("/admin/feedback/{fid}/status")
async def set_feedback_status(request: Request, fid: int, payload: FeedbackStatusIn, token: str = ""):
    """管理端标记反馈状态（pending/resolved/replied，需 token）"""
    _admin_request(request, token)
    row = get_feedback_store().set_status(fid, payload.status, payload.reply)
    if not row:
        raise HTTPException(status_code=404, detail="反馈不存在")
    return {"ok": True, "feedback": row}


@router.get("/admin/dashboard")
async def admin_dashboard(request: Request, token: str = ""):
    """
    管理后台聚合数据（需 token）：用量监控 + 会话统计 + 自定义角色 + 知识图谱状态 + 反馈概览。
    前端 /admin 页面调用此接口渲染控制台。
    """
    _admin_request(request, token)
    now = time.time()
    # usage 见下方（圆桌数据后），先算会话与圆桌以确立 _known 过滤集

    # 会话统计（按角色拆分会话数 / 对话轮次）
    sessions = _get_session_store().stats(settings.session_ttl_days)
    # 只统计当前可用角色（教育成长区 + 娱乐区），未知会话归 unknown
    admin_owner = None if settings.monitor_token else ""
    visible = [c for c in persona_chat_config.characters.values() if admin_owner is None or not c.owner]
    _known = {c.id for c in visible} | {"unknown"}
    sessions["by_character"] = {
        k: v for k, v in sessions.get("by_character", {}).items() if k in _known
    }

    # 圆桌会议会话（议题 / 与会者 / 最近记录）
    rt_items = _get_session_store().list_roundtables(ttl_days=settings.session_ttl_days, owner=admin_owner)
    roundtables = {"total": len(rt_items), "recent": rt_items[:10]}

    # 用量监控（today/week/all）——按角色拆分的"请求/费用/错误"只统计当前可用角色
    monitor = get_monitor()
    usage = {
        "today": monitor.summary(monitor.since_start_of_day()),
        "week": monitor.summary(now - 7 * 86400),
        "all": monitor.summary(0),
    }
    for _u in usage.values():
        if "per_character" in _u:
            _u["per_character"] = {
                k: v for k, v in _u["per_character"].items() if k in _known
            }

    # 自定义角色列表
    custom_objs = load_custom_characters()
    custom_list = [
        {
            "id": c.id,
            "name": c.name,
            "created_at": getattr(c, "created_at", 0),
            "is_custom": getattr(c, "is_custom", False),
        }
        for c in custom_objs.values()
        if c.is_custom and (admin_owner is None or not c.owner)
    ]

    # 知识图谱状态（遍历所有角色 collection）
    graph_list = []
    for c in visible:
        col = c.chroma_collection
        if graph_exists(col):
            g = load_graph(col) or {}
            graph_list.append({
                "character": c.id,
                "collection": col,
                "entities": len(g.get("entities", {}) or {}),
                "relations": len(g.get("relations", []) or []),
            })

    # 反馈概览
    fb = get_feedback_store()
    feedback = {"counts": fb.count_by_status(), "recent": fb.list(limit=20)}

    return {
        "generated_at": now,
        "usage": usage,
        "sessions": sessions,
        "roundtables": roundtables,
        "custom_characters": custom_list,
        "custom_count": len(custom_list),
        "graphs": graph_list,
        "feedback": feedback,
    }


@router.get("/admin", include_in_schema=False)
async def serve_admin():
    """管理后台页面（独立 HTML，不暴露在用户聊天界面）"""
    p = _FRONTEND_DIR / "admin.html"
    if not p.exists():
        raise HTTPException(status_code=404, detail="管理后台页面不存在，请确认 frontend/admin.html")
    return FileResponse(str(p))


# ---- 法务页面（用户协议 / 隐私政策）：独立静态页，登录弹层与使用须知处均链接 ----
@router.get("/terms", include_in_schema=False)
async def serve_terms():
    p = _FRONTEND_DIR / "terms.html"
    if not p.exists():
        raise HTTPException(status_code=404, detail="用户协议页面不存在")
    return FileResponse(str(p))


@router.get("/privacy", include_in_schema=False)
async def serve_privacy():
    p = _FRONTEND_DIR / "privacy.html"
    if not p.exists():
        raise HTTPException(status_code=404, detail="隐私政策页面不存在")
    return FileResponse(str(p))

# ============================================================
# 账号系统：注册 / 登录 / 登出 / 当前用户
# ============================================================
# 会话用不透明 token 放 HttpOnly Cookie（SameSite=Lax），服务端 SQLite 查表校验。
# 登录与否目前影响两件事：① 限流主体（登录用户按账号限流，匿名按 IP）；
# ② 后续点数/付费额度的挂载点（账号是收费系统的地基）。
# 匿名用户依旧可正常对话——登录是可选能力，不强制。

class AuthRegisterIn(BaseModel):
    account: str
    password: str
    display_name: Optional[str] = None


class AuthLoginIn(BaseModel):
    account: str
    password: str


@router.post("/auth/register")
async def auth_register(http_request: Request, payload: AuthRegisterIn, response: Response):
    """注册并直接登录。限流独立分桶（bucket=auth），防脚本批量注册。"""
    _check_rate(_client_ip(http_request), per_minute=5, per_day=20, bucket="auth")
    try:
        user = accounts.create_user(payload.account, payload.password, payload.display_name or "")
        accounts.purge_expired_sessions()
        token = accounts.create_session(user["id"])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _set_auth_cookie(response, token)
    print(f"[Auth] 新用户注册: {user['account']} ip={_client_ip(http_request)}")
    return {"user": {"id": user["id"], "account": user["account"], "display_name": user["display_name"]}}


@router.post("/auth/login")
async def auth_login(http_request: Request, payload: AuthLoginIn, response: Response):
    _check_rate(_client_ip(http_request), per_minute=5, per_day=20, bucket="auth")
    try:
        user = accounts.authenticate(payload.account, payload.password)
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))
    accounts.purge_expired_sessions()
    token = accounts.create_session(user["id"])
    _set_auth_cookie(response, token)
    return {"user": {"id": user["id"], "account": user["account"], "display_name": user["display_name"]}}


@router.post("/auth/logout")
async def auth_logout(http_request: Request, response: Response):
    accounts.delete_session(_current_session_token(http_request))
    response.delete_cookie(settings.auth_cookie_name, path="/")
    return {"ok": True}


@router.get("/auth/me")
async def auth_me(http_request: Request):
    user = get_current_user(http_request)
    return {"user": user}


@router.delete("/auth/account")
async def auth_delete_account(http_request: Request):
    """
    注销账号（隐私政策承诺的"删除权"）：立即删除该用户的全部登录会话与账号记录。

    需已登录（凭 Cookie 身份操作，防越权注销他人）。对话记录保存在用户本地
    浏览器，不受影响；用量统计为无身份关联的聚合数据，保留但不指向个人。
    """
    user = get_current_user(http_request)
    if not user:
        raise HTTPException(status_code=401, detail="请先登录")
    _set_memory_preference(f"u:{user['id']}", False, erase=True)
    accounts.delete_account(user["id"])
    print(f"[Auth] 账号已注销: {user['account']} ip={_client_ip(http_request)}")
    return {"deleted": True}


def _memory_user(request: Request) -> str:
    user = get_current_user(request)
    if not user:
        raise HTTPException(401, "请先登录")
    check_data_owner(request, user["id"])
    return f"u:{user['id']}"


def _set_memory_preference(user_key: str, enabled: bool, *, erase: bool = False) -> None:
    from src.core.memory import get_memory_store
    from src.core.memory_debounce import get_debouncer

    get_memory_store().set_preference(user_key, enabled, erase=erase)
    get_debouncer().cancel_user(user_key)


@router.get("/auth/memory")
async def memory_details(request: Request):
    from src.core.memory import get_memory_store

    user_key = _memory_user(request)
    store = get_memory_store()
    enabled, _ = store.preference(user_key)
    return {"available": settings.memory_enabled, "enabled": enabled, **store.visible_items(user_key)}


class MemoryPreferenceIn(BaseModel):
    enabled: bool


@router.put("/auth/memory")
async def update_memory_preference(request: Request, payload: MemoryPreferenceIn):
    user_key = _memory_user(request)
    if payload.enabled and not settings.memory_enabled:
        raise HTTPException(409, "当前服务尚未开放长期记忆")
    _set_memory_preference(user_key, payload.enabled)
    return {"enabled": payload.enabled}


@router.delete("/auth/memory")
async def erase_memory(request: Request):
    _set_memory_preference(_memory_user(request), False, erase=True)
    return {"deleted": True, "enabled": False}


# 会话归属记录持久化文件（session_id -> character_id）：
# 后端只记录会话"首次提问"时的角色，后续切换角色不会覆盖，
# 因此是修复前端被污染的历史对话归属（characterId 被改写、
# 消息缺失 sceneIcon 的旧数据）的最可靠依据。
# 服务重启后仍可识别"这个会话最初是跟谁对话的"。
_SESSION_META_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "session_meta.json"


def _persist_session_meta():
    """把会话归属记录写盘（服务重启后仍可识别历史对话属于哪个角色）"""
    try:
        _SESSION_META_FILE.parent.mkdir(parents=True, exist_ok=True)
        meta = {sid: d.get("character", "") for sid, d in _session_store.items() if d.get("character")}
        _SESSION_META_FILE.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"[History] 写入会话归属记录失败: {e}")


def _load_session_meta():
    """启动时加载持久化的会话归属记录（仅恢复 character 字段）"""
    try:
        if _SESSION_META_FILE.exists():
            raw = json.loads(_SESSION_META_FILE.read_text(encoding="utf-8"))
            for sid, char_id in raw.items():
                if char_id and sid not in _session_store:
                    _session_store[sid] = {
                        "session_id": sid,
                        "character": char_id,
                        "query": "",
                        "route_history": [],
                        "final_answer": "",
                    }
            if raw:
                print(f"[History] 已加载 {len(raw)} 条会话归属记录")
    except Exception as e:
        print(f"[History] 加载会话归属记录失败: {e}")


_load_session_meta()

# 已在前端删除过的会话 ID 集合：
# 用户删除对话后，即使前端因缓存/页面恢复等原因再次携带旧历史请求，
# 后端也拒绝恢复，防止“删了对话后重新问同样的问题被误判为重复提问”。
# 注意：原先是纯内存集合，服务一重启就丢失、已删会话的“禁止恢复”保护随之失效，
# 导致被删对话的历史（连同 AI 旧回答）在重启后复活。现持久化到磁盘，重启后仍拦截。
_DELETED_SESSIONS_FILE = Path(__file__).resolve().parent.parent.parent / "data" / "deleted_sessions.json"
_deleted_sessions: set[str] = set()


def _load_deleted_sessions():
    """启动时加载已删除会话集合（磁盘持久化，重启后仍然拒绝恢复旧历史）"""
    try:
        if _DELETED_SESSIONS_FILE.exists():
            raw = json.loads(_DELETED_SESSIONS_FILE.read_text(encoding="utf-8"))
            _deleted_sessions.update(raw)
            if raw:
                print(f"[History] 已加载 {len(raw)} 条已删除会话记录")
    except Exception as e:
        print(f"[History] 加载已删除会话记录失败: {e}")


def _persist_deleted_sessions():
    """把已删除会话集合写盘，服务重启后仍能拦截这些会话的恢复请求"""
    try:
        _DELETED_SESSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _DELETED_SESSIONS_FILE.write_text(
            json.dumps(sorted(_deleted_sessions), ensure_ascii=False), encoding="utf-8"
        )
    except Exception as e:
        print(f"[History] 写入已删除会话记录失败: {e}")


_load_deleted_sessions()

# 前端历史恢复锁：两个请求（如同一浏览器两个标签页共享 sessionId）
# 同时携带各自历史到达时，恢复操作必须串行，避免后写覆盖先写
_history_restore_lock = threading.Lock()


def _restore_history_from_frontend(session_id: str, history: list[dict]):
    """
    从前端发来的对话历史恢复到后端 store。
    解决服务重启后后端丢失上下文的问题。
    """
    if not history:
        return
    # 用户已在前端删除该会话：拒绝用前端历史恢复（防止重复提问误判）
    if session_id in _deleted_sessions:
        print(f"[History] 会话 {session_id} 已删除，忽略前端发来的历史（防止重复提问误判）")
        return
    # 只在后端历史为空时恢复（避免覆盖已有数据）
    with _history_restore_lock:
        if get_conversation_history(session_id):
            return
        # 将前端历史转为 (query, answer) 元组
        restored = []
        i = 0
        while i < len(history):
            msg = history[i]
            if msg.get("type") == "user" or msg.get("role") == "user":
                user_msg = msg.get("content", "")
                # 找下一个助手消息
                assistant_msg = ""
                if i + 1 < len(history):
                    next_msg = history[i + 1]
                    if next_msg.get("type") == "assistant" or next_msg.get("role") == "assistant":
                        assistant_msg = next_msg.get("content", "")
                        i += 1
                # 跳过没有助手回答的轮次（通常是当前正在问的问题，不是历史），
                # 避免把"用户：X 助手：（空）"写入历史，导致 LLM 误判用户重复提问
                if user_msg and assistant_msg:
                    restored.append((user_msg, assistant_msg))
            i += 1
        to_summarize = []
        if restored:
            # 恢复的历史超过存储上限时，超出部分异步压缩为摘要，避免早期上下文直接丢失
            max_turns = settings.max_history_turns if hasattr(settings, 'max_history_turns') else 10
            if len(restored) > max_turns:
                to_summarize = restored[:-max_turns]
                restored = restored[-max_turns:]
                print(f"[History] 恢复历史超限，压缩 {len(to_summarize)} 轮旧对话为摘要")
            _get_session_store().set_history(session_id, restored)
            print(f"[History] 从前端恢复会话历史: session={session_id}, 轮次={len(restored)}")
    if to_summarize:
        asyncio.create_task(_summarize_old_turns(session_id, to_summarize))


# ============================================================
# API 端点
# ============================================================

@router.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "message": "Multi-Agent RAG Persona Chat is running"}


@router.get("/ready")
async def readiness():
    from src.api.readiness import check_readiness

    result = await asyncio.to_thread(check_readiness)
    return JSONResponse(result, status_code=200 if result["ready"] else 503)


@router.delete("/conversation/{session_id}")
async def delete_conversation(http_request: Request, session_id: str):
    """
    删除指定会话的全部后端数据（对话历史 + 摘要 + 会话状态）。
    前端删除对话时调用，确保后端内存中的历史同步清除。
    """
    _require_resource("chat", session_id, data_owner(http_request))
    for (sid, _), task in list(_chat_tasks.items()):
        if sid == session_id:
            task.cancel()
    deleted_history = bool(_get_session_store().get(session_id))
    deleted_session = False
    if session_id in _session_store:
        del _session_store[session_id]
        deleted_session = True
    # 真正清理 SQLite 持久化层：此前 DELETE 只清内存（_conversation_history_store /
    # _session_store），sessions 表里的行一直残留，服务重启后若前端再次发来该
    # session 的旧历史就会被重新灌回上下文，表现为“被删对话复活、带旧回答”。
    _get_session_store().delete_chat(session_id)
    # 无论后端是否真的存在该会话历史，都标记为“已删除”并持久化：
    # 服务重启后后端内存历史可能已丢失，但前端确实删除了对话，
    # 此后同一 session 再次请求时必须拒绝前端携带的旧历史，避免恢复已删除的内容。
    _deleted_sessions.add(session_id)
    _persist_session_meta()
    _persist_deleted_sessions()
    # 同步失效答案缓存：_ANSWER_CACHE 按（用户, 角色, 问题）索引、不含 session_id，
    # 删除会话后若不清，用户重新提出同一问题会命中旧缓存并原样回放（连 route_history
    # 都是旧的），表现为「删掉的对话凭空复现」。删除接口拿不到该会话用过的全部 key，
    # 故整表清空；缓存只是省一次图执行的优化，清空的代价仅是多跑一次完整流程。
    _ANSWER_CACHE.clear()
    print(f"[History] 删除会话: session={session_id}, history={deleted_history}, session_store={deleted_session}")
    return {
        "session_id": session_id,
        "deleted": deleted_history or deleted_session,
        "message": "会话已删除" if (deleted_history or deleted_session) else "会话不存在",
    }


@router.get("/conversation/pending/{session_id}")
async def get_pending_answer(http_request: Request, session_id: str, turn_id: Optional[str] = None):
    """
    获取“尚未被前端接收”的回答（刷新页面后恢复用）。

    前端在 SSE 流式传输中断开（刷新/关闭页面）时，后端的一对一编排
    作为独立后台任务仍会继续执行，完成后把最终答案写入 _session_store。
    页面重新加载后前端轮询本端点，即可把丢失的回答捞回来。

    返回 query 字段：前端用它校验答案与当前问题是否匹配，
    防止把另一个标签页的回答错贴到当前问题下。

    turn_id：按轮次恢复的依据。前端每次提问生成一个，请求、恢复都带着它，
    后端只回该轮的答案——同一句重发、多标签页、生成中切会话都不会串。
    不传 turn_id 时退回按 query 文本匹配（兼容旧前端）。
    """
    _require_resource("chat", session_id, data_owner(http_request))
    turn = _get_session_store().get_turn(session_id, turn_id)
    if not turn or turn["status"] != "completed":
        return {
            "pending": False,
            "status": turn["status"] if turn else "missing",
            "turn_id": turn_id or "",
            "query": "",
            "final_answer": "",
            "route_history": [],
        }
    return {
        "pending": True,
        "status": "completed",
        "turn_id": turn.get("turn_id", ""),
        "variant_of": turn.get("variant_of"),
        "query": turn.get("query", ""),
        "final_answer": turn.get("final_answer", ""),
        "route_history": turn.get("route_history", []),
        "graph_used": bool(turn.get("graph_used", False)),
        "doc_map": turn.get("doc_map") or [],
        "citations": turn.get("citations") or "",
        "info_gap_questions": turn.get("info_gap_questions"),
    }


@router.post("/conversation/{session_id}/turns/{turn_id}/stop")
async def stop_chat_turn(http_request: Request, session_id: str, turn_id: str):
    _require_resource("chat", session_id, data_owner(http_request))
    store = _get_session_store()
    if store.end_turn(session_id, turn_id, "stopped"):
        task = _chat_tasks.get((session_id, turn_id))
        if task:
            task.cancel()
        return {"status": "stopped"}
    turn = store.get_turn(session_id, turn_id)
    if not turn:
        raise HTTPException(status_code=404, detail="生成记录不存在")
    return {"status": turn["status"]}


@router.get("/conversation/{session_id}/meta")
async def conversation_meta(http_request: Request, session_id: str):
    """
    查询会话的归属角色（后端权威记录）。

    后端只在会话"首次提问"时记录角色，后续切换角色不会覆盖该记录，
    因此是修复前端被污染的历史对话归属（characterId 被改写）的最可靠依据。
    """
    _require_resource("chat", session_id, data_owner(http_request))
    data = _get_session_store().get(session_id) or _session_store.get(session_id)
    if not data or not data.get("character"):
        return {"session_id": session_id, "known": False, "character": None}
    return {"session_id": session_id, "known": True, "character": data["character"]}


# ============================================================
# Persona Chat 场景端点（与名人对话）
# ============================================================

class PersonaQueryRequest(BaseModel):
    """名人对话查询请求"""
    query: str
    session_id: Optional[str] = None
    character_id: Optional[str] = "jung"
    history: Optional[list[dict]] = None  # 前端发来的对话历史 [{role, content}]
    # 重新生成：作废本轮旧答案重答（后端弹出最后一轮，重答后写回；跳过答案缓存）
    regenerate: bool = False
    variant_of: Optional[str] = None
    # 按轮次恢复的依据：前端每次提问生成一个，断线/刷新后用它只捞回这一轮的答案
    turn_id: Optional[str] = None
    # 历史编辑：把后端存储的会话历史截断到 N 轮（前端删掉被编辑轮次之后的内容重发时携带）
    truncate_to_turns: Optional[int] = None


class CharacterInfo(BaseModel):
    """角色信息"""
    id: str
    name: str
    description: str
    tagline: str = ""
    ability: str = ""
    review: str = ""
    avatar: str = "🎭"
    theme: str = ""
    location: Optional[dict] = None
    is_custom: bool = False
    zone: str = "education"            # 分区：education（教育成长区）| entertainment（娱乐区）
    first_mes: str = ""                # 开场白（进入对话时前端直接展示，不消耗 LLM）




# ============================================================
# 自建角色：研究 / 创建 / 删除
# ============================================================

class CharacterResearchRequest(BaseModel):
    """创建前"智能收集资料"：网络搜索 + LLM 合成人设草稿，供用户预览/微调"""
    name: str                         # 人物名字（必填）
    background: str = ""              # 用户已有的背景（可空）
    web_search: bool = True           # 是否用网络搜索辅助（热门人物建议开启）


class CharacterCreateRequest(BaseModel):
    """创建一个用户自建角色"""
    name: str                         # 人物名字（必填）
    background: str = ""              # 背景知识（必填其一：背景或 role_prompt 至少给一个）
    role_prompt: Optional[str] = None  # 用户写好的角色人设（不给则经网络搜索自动生成）
    char_id: Optional[str] = None     # 可选自定义 id（须 a-z0-9_，2-40 位）；不给则自动生成
    description: str = ""             # 一句话简介（首页卡片）
    tagline: str = ""                 # 个性化标语（首页问候语）
    ability: str = ""                 # 能力标签（首页卡片一句话定位）
    review: str = ""                  # 评语（首页卡片一句点评）
    avatar: str = "🎭"               # 头像 emoji
    theme: str = ""                   # 前端主题 original/paper/noir/street/live（空则 original）
    location: Optional[dict] = None   # 经典地点 {name,lat,lon,note}
    use_web_search: bool = True       # 创建时是否用网络搜索辅助生成人设与背景
    enable_verification: bool = True # 是否启用引用核查（沉浸型人设可关）

    # ---- 酒馆式角色卡构件（均可留空：留空则随人设一同自动生成）----
    first_mes: str = ""               # 开场白
    mes_example: str = ""             # 示例对话（{{user}}/{{char}}）
    scenario: str = ""                # 场景设定
    personality: str = ""             # 性格特质
    lorebook: list = []               # 世界书：[{"keyword","content"}]
    voice_directive: str = ""         # 角色口吻规则（留空则从分区技能模板复制）
    post_history_instructions: str = ""  # 历史后的约束（同样存入角色技能）




@router.get("/persona/characters")
async def list_characters(http_request: Request):
    """
    获取可用角色列表
    """
    characters = []
    owner = data_owner(http_request, allow_guest=True)
    for char_def in _visible_characters(owner):
        characters.append(CharacterInfo(
            id=char_def.id,
            name=char_def.name,
            description=char_def.description,
            tagline=char_def.tagline,
            ability=char_def.ability,
            review=char_def.review,
            avatar=char_def.avatar,
            theme=char_def.theme,
            location=char_def.location,
            is_custom=char_def.is_custom,
            zone=char_def.zone,
            first_mes=resolve_persona_sections(char_def).first_mes,
        ))
    return {"characters": characters}


def _visible_characters(owner: str) -> list:
    return [
        c for c in persona_chat_config.characters.values()
        if not c.is_custom or (c.owner == owner and (owner or not settings.production_mode))
    ]


@router.post("/persona/characters/research")
async def research_character(http_request: Request, request: CharacterResearchRequest):
    """
    创建前的"智能收集资料"：

    给定人物名字（+可选背景），用网络搜索收集公开资料，再交给 LLM 合成
    - role_prompt：建议的人设提示词
    - background：建议的背景知识库（markdown）
    - sources：实际用到的网络片段（空表示未搜到，前端据此提示用户手动补充）

    该端点不影响任何存储，仅返回草稿供用户预览、微调后再提交 /persona/characters/create。

    限流独立分桶（bucket=research）：本端点会触发多引擎网络搜索 + LLM 合成，
    属于重操作，不能与聊天共享额度，也不可无限滥用。
    """
    _check_rate(_client_ip(http_request), per_minute=3, per_day=20, bucket="research")

    data_owner(http_request)
    name = (request.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="请提供人物名字 name")
    if contains_sensitive(name) or contains_sensitive(request.background or ""):
        raise HTTPException(status_code=400, detail="人物名字或背景包含不允许的内容，请调整后再试")

    try:
        role_prompt, background, sources, card = await build_persona(
            name=name,
            user_background=request.background or "",
            use_web_search=request.web_search,
            provided_role_prompt=None,  # 草稿阶段不绑定用户人设，始终由 LLM 生成建议
        )
    except Exception as e:
        print(f"[Research] 生成失败: {e}")
        raise HTTPException(status_code=500, detail=f"资料收集失败: {str(e)}")

    return {
        "name": name,
        "role_prompt": role_prompt,
        "background": background,
        "sources": sources,
        "web_search_used": bool(sources),
        # 酒馆式角色卡草稿：前端可回填进表单，用户能直接改开场白与示例对话
        "first_mes": card.get("first_mes", ""),
        "mes_example": card.get("mes_example", ""),
        "scenario": card.get("scenario", ""),
        "personality": card.get("personality", ""),
        "lorebook": card.get("lorebook", []),
    }




@router.post("/persona/characters/create")
async def create_character(http_request: Request, request: CharacterCreateRequest):
    """
    创建一个用户自建角色，并把它提交的人物设定 + 背景灌入独立 ChromaDB collection。

    流程：
    1. 校验名字；解析/生成角色 id（与内置角色命名空间隔离）
    2. 若开启网络搜索：收集公开资料
    3. 合成 role_prompt 与 background（用户提供 role_prompt 则保留之，只合并背景）
    4. 把 background 向量化写入 custom_<id> collection
    5. 落盘 <id>.json 并注册进场景配置，立即可对话

    限流独立分桶（bucket=create，建角是重操作）；总角色数有上限，防滥用撑爆磁盘/向量库。
    """
    owner = data_owner(http_request)
    _check_rate(owner or _client_ip(http_request), per_minute=3, per_day=20, bucket="create")

    name = (request.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="请提供人物名字 name")
    if contains_sensitive(name) or contains_sensitive(request.background or "") or contains_sensitive(request.role_prompt or ""):
        raise HTTPException(status_code=400, detail="人物名字、背景或人设包含不允许的内容，请调整后再试")

    # 自建角色总量上限：无账号体系的阶段防"脚本批量造角"撑爆磁盘与向量库
    _custom_count = sum(c.is_custom for c in _visible_characters(owner))
    if _custom_count >= settings.max_custom_characters:
        raise HTTPException(
            status_code=400,
            detail=f"自建角色已达上限（{settings.max_custom_characters} 个），请先删除一些再创建",
        )

    # 解析/生成 id
    if request.char_id and request.char_id.strip():
        cid = request.char_id.strip().lower()
        if not is_valid_custom_id(cid):
            raise HTTPException(
                status_code=400,
                detail="char_id 仅允许小写字母/数字/下划线，长度 2-40",
            )
    else:
        cid = generate_custom_id(name)

    if cid in persona_chat_config.characters:
        raise HTTPException(status_code=400, detail=f"角色 id '{cid}' 已存在，请换一个")

    provided_role = (request.role_prompt or "").strip() or None

    # 至少要有人设或背景，否则无法成角色
    if not provided_role and not request.use_web_search:
        if not (request.background or "").strip():
            raise HTTPException(
                status_code=400,
                detail="请至少提供「背景」或「角色人设 role_prompt」，或开启网络搜索自动生成",
            )

    try:
        role_prompt, background, sources, card = await build_persona(
            name=name,
            user_background=request.background or "",
            use_web_search=request.use_web_search,
            provided_role_prompt=provided_role,
        )
    except Exception as e:
        print(f"[Create] 构建人设失败: {e}")
        raise HTTPException(status_code=500, detail=f"构建人设失败: {str(e)}")

    if not role_prompt:
        raise HTTPException(status_code=400, detail="未能生成角色人设，请手动填写 role_prompt")

    if not background or not background.strip():
        background = name  # 最小背景兜底，保证检索库非空

    # 入库：背景写入独立 collection
    collection_name = collection_name_for(cid)
    try:
        n_chunks = await ingest_texts_async(collection_name, cid, background)
    except Exception as e:
        print(f"[Create] 背景入库失败: {e}")
        raise HTTPException(status_code=500, detail=f"背景入库失败: {str(e)}")

    # 组装 CharacterDef 并落盘 + 注册
    from scenes.persona_chat.models import CharacterDef
    char = CharacterDef(
        id=cid,
        name=name,
        description=(request.description or request.tagline or name),
        role_prompt=role_prompt,
        owner=owner,
        chroma_collection=collection_name,
        data_source="",  # 自建角色无文件目录，知识库来自提交的背景文本
        avatar=(request.avatar or "🎭").strip() or "🎭",
        tagline=request.tagline or "",
        ability=request.ability or "",
        review=request.review or "",
        theme=request.theme or "original",
        location=request.location,
        enable_verification=False,  # 娱乐区关引用核查（去 AI 味，不出现出处/置信度）
        is_custom=True,
        created_at=time.time(),
        # 自建角色默认归娱乐区：像人、轻检索、极短、关引用核查
        zone="entertainment",
        # 酒馆式角色卡：用户手填的优先，留空则用自动生成的结果补上。
        # 有示例对话/世界书，角色才能走"零检索 + 像本人"的路子。
        first_mes=(request.first_mes or "").strip() or card.get("first_mes", ""),
        mes_example=(request.mes_example or "").strip() or card.get("mes_example", ""),
        scenario=(request.scenario or "").strip() or card.get("scenario", ""),
        personality=(request.personality or "").strip() or card.get("personality", ""),
        lorebook=(request.lorebook or []) or card.get("lorebook", []),
        voice_directive=request.voice_directive.strip(),
        post_history_instructions=request.post_history_instructions.strip(),
    )
    try:
        save_custom_character(char)
    except Exception as e:
        print(f"[Create] 角色技能与元数据保存失败: {e}")
        raise HTTPException(status_code=500, detail="角色保存失败，请检查存储目录后重试") from e
    persona_chat_config.characters[cid] = char

    print(f"[Create] 自建角色 '{name}' (id={cid}) 已创建，背景 {n_chunks} 块")
    return {
        "character": CharacterInfo(
            id=char.id,
            name=char.name,
            description=char.description,
            tagline=char.tagline,
            ability=char.ability,
            review=char.review,
            avatar=char.avatar,
            theme=char.theme,
            location=char.location,
            is_custom=True,
            zone=char.zone,
            first_mes=resolve_persona_sections(char).first_mes,
        ),
        "chunks": n_chunks,
        "web_search_used": bool(sources),
        "sources": sources,
    }


@router.delete("/persona/characters/{char_id}")
async def delete_character(http_request: Request, char_id: str):
    """
    删除一个自建角色：从场景配置注销、删除落盘 JSON、清空其 ChromaDB collection。

    内置角色（is_custom=False）不可删除。
    """
    char = character_for(char_id, data_owner(http_request))
    if not char:
        raise HTTPException(status_code=404, detail=f"角色 '{char_id}' 不存在")
    if not char.is_custom:
        raise HTTPException(status_code=400, detail="内置角色不可删除")

    # 先删除持久化内容；失败时保留内存注册，避免重启后角色意外复活。
    try:
        delete_custom_character_file(char_id)
    except (OSError, ValueError) as e:
        raise HTTPException(status_code=500, detail="角色文件删除失败，请重试") from e
    persona_chat_config.characters.pop(char_id, None)
    # 清空向量库
    try:
        from framework.runtime import get_chroma_client
        client = get_chroma_client()
        client.delete_collection(name=char.chroma_collection)
        from src.retrieval.advanced_search import invalidate_bm25_cache
        invalidate_bm25_cache(char.chroma_collection)
        # 一并失效该角色的知识图谱（若有）
        from src.retrieval.knowledge_graph import invalidate_graph
        invalidate_graph(char.chroma_collection)
    except Exception as e:
        print(f"[Delete] 删除 collection 失败（可忽略）: {e}")

    print(f"[Delete] 已删除自建角色: {char_id}")
    return {"deleted": True, "id": char_id}


@router.get("/persona/characters/{char_id}/export")
async def export_character_card(http_request: Request, char_id: str):
    """
    导出角色卡（原生 JSON 格式）：人设 / 世界书 / 示例对话等软设定打包下载。

    - 自建角色：从其 collection 反查背景全文一并导出，导入方可完整重建知识库；
    - 内置角色：只导出软设定（background 留空——语料文件体积大且未必可再分发），
      导出的卡在别处导入后仍可人设驱动对话。
    """
    char = character_for(char_id, data_owner(http_request, allow_guest=True))
    if not char:
        raise HTTPException(status_code=404, detail=f"角色 '{char_id}' 不存在")

    background = ""
    if char.is_custom:
        try:
            from scenes.persona_chat.card_io import background_from_collection
            background = background_from_collection(get_chroma_client().get_collection(char.chroma_collection))
        except Exception as e:
            print(f"[CardExport] 反查背景失败（导出为空背景卡）: {e}")

    card = export_card(char, background=background)
    fname = f"{char_id}-card.json"
    return JSONResponse(
        content=card,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


class CardImportRequest(BaseModel):
    """角色卡导入请求：card=原生 JSON 卡片；png_base64=社区通用 PNG 角色卡（二选一）"""
    card: Optional[dict] = None
    png_base64: Optional[str] = None


def _parse_import_request(request: CardImportRequest):
    if (request.png_base64 is None) == (request.card is None):
        raise HTTPException(status_code=400, detail="请提供一个角色卡文件")
    try:
        if request.png_base64 is not None:
            import base64
            from scenes.persona_chat.card_io import parse_png_character_card

            native = parse_png_character_card(base64.b64decode(request.png_base64, validate=True))
        else:
            native = request.card
        fields = parse_card(native)
    except (ValueError, AttributeError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"无法读取角色卡：{exc}") from exc
    if any(contains_sensitive(fields[key]) for key in ("name", "role_prompt", "background")):
        raise HTTPException(status_code=400, detail="角色卡内容包含不允许的内容，已拒绝导入")
    return fields, native


@router.post("/persona/characters/import/preview")
async def preview_character_card(http_request: Request, request: CardImportRequest):
    _check_rate(_client_ip(http_request), per_minute=15, bucket="card_preview")
    fields, native = _parse_import_request(request)
    supported = {"keyword", "keywords", "key", "keys", "content", "enabled", "disable"}
    raw_entries = native.get("lorebook")
    raw_entries = raw_entries if isinstance(raw_entries, list) else []
    ignored = sorted({key for entry in raw_entries if isinstance(entry, dict) for key in entry if key not in supported})
    section_labels = {
        "role_prompt": "人物设定", "personality": "性格", "scenario": "场景",
        "first_mes": "开场白", "mes_example": "对话示例", "voice_directive": "人物口吻",
        "post_history_instructions": "后历史指令", "background": "背景资料",
    }
    return {
        "name": fields["name"], "description": fields["description"], "zone": fields["zone"],
        "sections": [label for key, label in section_labels.items() if fields[key]],
        "lorebook": fields["lorebook"], "ignored_lorebook_fields": ignored,
        "skipped_lorebook_entries": len(raw_entries) - len(fields["lorebook"]),
    }


@router.post("/persona/characters/import")
async def import_character_card(http_request: Request, request: CardImportRequest):
    """
    导入一张角色卡，创建为自建角色并立即可对话。

    - 带 background 的卡：背景切块入库，得到与导出方同等内容的知识库；
    - 不带 background 的卡：创建纯人设驱动角色（照常对话，仅无检索兜底）；
    - 支持 png_base64：社区通用 PNG 角色卡（格式互操作，仅处理用户主动导入的内容，
      不预装不分发任何第三方卡片）；
    - id 自动生成，与导入方隔离；同名不冲突。
    """
    owner = data_owner(http_request)
    _check_rate(owner or _client_ip(http_request), per_minute=3, per_day=20, bucket="create")

    fields, _ = _parse_import_request(request)

    # 与"创建角色"共用同一个自建角色总量上限
    _custom_count = sum(c.is_custom for c in _visible_characters(owner))
    if _custom_count >= settings.max_custom_characters:
        raise HTTPException(
            status_code=400,
            detail=f"自建角色已达上限（{settings.max_custom_characters} 个），请先删除一些再导入",
        )

    name = fields["name"]
    cid = generate_custom_id(name)
    while cid in persona_chat_config.characters:  # 极小概率撞 id，重生成一次
        cid = generate_custom_id(name)

    collection_name = collection_name_for(cid)
    n_chunks = 0
    if fields["background"]:
        try:
            n_chunks = await ingest_texts_async(collection_name, cid, fields["background"])
        except Exception as e:
            print(f"[CardImport] 背景入库失败（角色仍创建，无检索兜底）: {e}")

    from scenes.persona_chat.models import CharacterDef
    char = CharacterDef(
        id=cid,
        name=name,
        description=fields["description"],
        role_prompt=fields["role_prompt"] or fields["name"],
        owner=owner,
        chroma_collection=collection_name,
        data_source="",
        avatar=fields["avatar"],
        tagline=fields["tagline"],
        ability=fields["ability"],
        theme=fields["theme"],
        enable_verification=fields["enable_verification"],
        is_custom=True,
        created_at=time.time(),
        zone=fields["zone"],
        first_mes=fields["first_mes"],
        mes_example=fields["mes_example"],
        scenario=fields["scenario"],
        personality=fields["personality"],
        lorebook=fields["lorebook"],
        voice_directive=fields["voice_directive"],
        post_history_instructions=fields["post_history_instructions"],
    )
    try:
        save_custom_character(char)
    except Exception as e:
        print(f"[CardImport] 角色技能与元数据保存失败: {e}")
        raise HTTPException(status_code=500, detail="角色保存失败，请检查存储目录后重试") from e
    persona_chat_config.characters[cid] = char

    print(f"[CardImport] 已导入角色卡 '{name}' (id={cid})，背景 {n_chunks} 块")
    return {
        "character": CharacterInfo(
            id=char.id,
            name=char.name,
            description=char.description,
            tagline=char.tagline,
            ability=char.ability,
            review=char.review,
            avatar=char.avatar,
            theme=char.theme,
            location=char.location,
            is_custom=True,
            zone=char.zone,
            first_mes=resolve_persona_sections(char).first_mes,
        ),
        "chunks": n_chunks,
        "lorebook_entries": len(fields["lorebook"]),
    }


# 引用编号与出处清单见 src/api/doc_refs.py（build_doc_map / citations_from_doc_map），
# 编号契约与 analysis_agent._build_context 绑死，改动必须两处同时对齐。
@router.post("/persona/query")
async def persona_query_endpoint(http_request: Request, request: PersonaQueryRequest):
    """
    名人对话查询端点（流式输出）

    临时切换到 persona_chat 场景配置，查询完成后恢复。
    """
    preview_token = http_request.headers.get("X-Prompt-Preview-Token")
    preview_enabled = preview_token is not None
    if preview_enabled and (
        not settings.monitor_token
        or not compare_digest(preview_token.encode(), settings.monitor_token.encode())
    ):
        raise HTTPException(status_code=403, detail="提示词预览令牌无效或尚未配置")

    rid = uuid.uuid4().hex[:12]
    set_request_id(rid)
    logger = get_logger("persona.query")
    client_ip = _client_ip(http_request)
    # 限流主体：登录用户按账号（共享出口 IP 不再互相误伤、换 IP 无法绕过），匿名按 IP
    _user = get_current_user(http_request)
    _rate_subject = f"user:{_user['id']}" if _user else client_ip
    logger.info(
        "start ip=%s user=%s char=%s question_chars=%d",
        client_ip, _user["id"] if _user else "-", request.character_id or "jung", len(request.query),
    )
    t0 = time.time()
    _check_rate(_rate_subject, per_minute=settings.rate_limit_per_minute, per_day=settings.rate_limit_per_day)
    session_id = request.session_id or str(uuid.uuid4())
    character_id = request.character_id or "jung"
    owner = _user["id"] if _user else ""
    check_data_owner(http_request, owner)
    if settings.production_mode and not owner:
        raise HTTPException(status_code=401, detail="请先登录", headers={"X-Login-Required": "1"})
    character = character_for(character_id, owner)
    if not character:
        raise HTTPException(status_code=400, detail=f"角色 '{character_id}' 不存在")

    # 输入侧内容安全：命中敏感词直接礼貌拒绝，不进入流水线
    if contains_sensitive(request.query):
        logger.info("blocked_sensitive ip=%s q=%r", client_ip, request.query[:60])

        async def _refusal_stream():
            yield f"data: {json.dumps({'type': 'error', 'content': refusal_message()})}\n\n"
            yield f"data: {json.dumps({'type': 'end', 'session_id': session_id})}\n\n"

        return StreamingResponse(
            _refusal_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    _require_resource("chat", session_id, owner, claim=True)
    if session_id in _deleted_sessions:
        raise HTTPException(status_code=404, detail="记录不存在")
    store = _get_session_store()
    existing_session = store.get(session_id)
    if existing_session and existing_session["character"] not in ("", character_id):
        raise HTTPException(status_code=409, detail="会话角色已固定")
    original = None
    if request.variant_of:
        original = store.get_turn(session_id, request.variant_of)
        if not request.regenerate or not original or original["status"] != "completed" or original["query"] != request.query:
            raise HTTPException(status_code=409, detail="找不到要重答的原始问答")
    turn_id = request.turn_id or str(uuid.uuid4())
    run = store.begin_turn(session_id, turn_id, request.query, character=character_id)
    if run["status"] not in ("started", "completed"):
        raise HTTPException(status_code=409, detail="该会话已有生成任务，或该轮次已经结束")
    if run["status"] == "started":
        _restore_history_from_frontend(session_id, request.history or [])

    # 知识图谱常驻：角色首次被对话且图谱缺失时仍会自动后台构建（用户无需点按钮），
    # 但触发时机已从「请求开始」推迟到「回答返回之后」（见 event_stream 末尾），
    # 避免后台构建的成百次 LLM 调用与本次回答争夺 DeepSeek API / CPU，拉高回答延迟。
    # 图谱就绪后由 AI 自主判断何时调用（should_trigger_graph_retrieval）。

    if session_id not in _session_store:
        _session_store[session_id] = {
            "session_id": session_id,
            "query": request.query,
            "route_history": [],
            "final_answer": "",
            "scene": "persona_chat",
            "character": character_id,
        }
        # 老前端与后台会话统计仍需要能看到已开始生成的会话。
        _persist_session_meta()
        if not existing_session:
            _persist_session_db(session_id)

    async def event_stream():
        """生成 SSE 事件流（token 级流式）"""
        stages_begin()  # 阶段耗时收集：检索/重排/首字/核查 → monitor 延迟瀑布
        token_queue: asyncio.Queue = asyncio.Queue()
        pipeline_error: list[Exception] = []
        # 本请求独立的结果容器：即使两个请求共享同一 session_id（如同一浏览器
        # 两个标签页），也绝不从共享的 _session_store 读最终答案，
        # 避免并发时互相覆盖导致串扰/丢回答
        result_box: dict = {"final_answer": "", "route_history": [], "info_gap_questions": None}
        session = store.get(session_id) or {}
        expected_version = int(session.get("version") or 0)
        history_before = [tuple(turn) for turn in json.loads(session.get("history") or "[]")]
        original_length = len(history_before)
        if request.regenerate and history_before and history_before[-1][0] == request.query:
            history_before = history_before[:-1]
        if request.truncate_to_turns is not None:
            history_before = history_before[:max(0, request.truncate_to_turns)]
        # 选中的候选版随可见历史进入下一轮。同一序列中只替换实际展示的回答版本。
        supplied = request.history or []
        displayed = []
        for user_msg, assistant_msg in zip(supplied, supplied[1:]):
            if ((user_msg.get("type") or user_msg.get("role")) == "user"
                    and (assistant_msg.get("type") or assistant_msg.get("role")) == "assistant"
                    and isinstance(assistant_msg.get("content"), str)):
                displayed.append((user_msg.get("content"), assistant_msg["content"]))
        if history_before and [q for q, _ in displayed[-len(history_before):]] == [q for q, _ in history_before]:
            history_before = displayed[-len(history_before):]
        # 缓存键必须带用户维度：答案里会注入该用户的长期记忆块（见下方 _memory_block），
        # 若只按（角色, 问题）索引，用户 A 的答案会被用户 B 原样命中。
        # 匿名用户不建记忆（下方注释），统一归入 anon 段，可安全共享。
        _user_key = f"u:{_user['id']}" if _user else None
        memory_state = (False, 0)
        if _user_key and settings.memory_enabled:
            from src.core.memory import get_memory_store
            memory_state = get_memory_store().preference(_user_key)
        memory_on, memory_generation = memory_state
        _user_seg = _user_key or "anon"
        cache_key = f"{_user_seg}::{character_id}::{request.query.strip()}"
        if settings.memory_enabled:
            cache_key += f"::memory:{int(memory_on)}:{memory_generation}"
        was_cache_hit = False

        _first_token_at: list[float] = []
        content_filter = StreamContentFilter()

        async def stream_callback(token: str):
            token = content_filter.feed(token)
            if not token:
                return
            # 首字延迟：只记第一次 token 到达的时刻
            if not _first_token_at:
                _first_token_at.append(time.time())
                stage_mark("first_token_ms", (_first_token_at[0] - t0) * 1000)
            await token_queue.put(token)

        def accept_answer(payload: dict) -> bool:
            """生成与缓存回放共用写入路径；在返回正文前保存本轮问答。"""
            record = {key: value for key, value in payload.items() if key != "retrieved_docs"}
            record.update(
                query=request.query, character=character_id, variant_of=request.variant_of,
                root_turn_id=(original.get("root_turn_id") or request.variant_of) if original else turn_id,
            )
            if character.enable_verification:
                record["citations"] = _citations_from_doc_map(record.get("doc_map") or [])
            history = history_before + [(request.query, record["final_answer"])]
            keep = max(1, settings.max_history_turns)
            if not store.complete_turn(
                session_id, turn_id, record, history[-keep:], expected_version=expected_version,
                clear_summary=original_length > len(history_before) and not request.regenerate,
            ):
                return False
            if history[:-keep]:
                asyncio.create_task(_summarize_old_turns(session_id, history[:-keep]))
            result_box.update(deepcopy(payload))
            # 每轮答案单独记一条 turn 记录（带 turn_id），断线恢复按 turn_id 取，
            # 不再只留 session 的最新值——同一句重发、多标签页、切会话都不会串。
            _turn_rec = {"turn_id": request.turn_id or "", "query": request.query, **deepcopy(result_box)}
            _prev_turns = list(_session_store[session_id].get("turns") or [])
            # 同一 turn_id 只留一条（缓存回放/重试不会重复登记）
            _prev_turns = [t for t in _prev_turns if t.get("turn_id") != _turn_rec["turn_id"]]
            _prev_turns.append(_turn_rec)
            # 最多留最近 20 轮，避免长对话把进程内存撑大
            _prev_turns = _prev_turns[-20:]
            _session_store[session_id].update({
                **deepcopy(result_box), "query": request.query, "turns": _prev_turns,
            })
            return True

        async def run_pipeline():
            """在后台任务中运行一对一编排（framework/chat_agent.py）"""
            # persona 场景配置（contextvar 按请求隔离，create_task 复制父上下文）
            # 按角色注入对应的 chroma_collection，避免 adler 用户误检索荣格大库
            # （修复：先前全局 persona_chat_config 的 chroma_collection 写死为 persona_jung）
            from dataclasses import replace as _dc_replace
            char_config = _dc_replace(persona_chat_config, chroma_collection=character.chroma_collection)
            set_scene_config(char_config)
            try:
                # 一次请求只取一次历史快照（event_stream 开头已读 history_before）。
                # 同一请求内 prompt 装配与世界书扫描用同一份，避免两次读之间
                # 被并发请求插进一轮，导致「注入的历史」和「扫描的历史」不一致。
                history = history_before
                print(f"[Persona Query] 加载会话历史: session={session_id}, 轮次={len(history)}")

                # 酒馆式装配：人设 + 性格 + 场景 + 世界书命中词条 + 示例对话（+ 娱乐区语气指令）
                # 世界书扫描范围 = 本轮消息 + 最近几轮对话（接住"我们刚才聊的那个XX"类指代）
                _scan_text = compose_lorebook_scan_text(request.query, history)
                # 一对一走分条装配：示例对话成为真正的 user/assistant 消息（酒馆式）。
                # character_role_prompt 仍一并传入——兜底路径与检索纪律等逻辑引用它，
                # 且 persona_messages 缺失时（解析失败等）自动退回单条 system。
                _role_prompt = build_character_prompt(
                    character, include_lorebook=False, include_examples=False
                )
                try:
                    _persona_messages = build_persona_messages(
                        character, query=request.query,
                        scan_text=_scan_text, has_history=bool(history),
                    )
                except Exception as _pb:
                    print(f"[Persona Query] 分条装配失败，退回单条 system: {_pb}")
                    _persona_messages = None

                # 检索力度不由 API 层预判分区：改由 chat_agent 的
                # search_library 工具入参 strong 在运行时决定——模型按请求性质选
                # 强检索（全管线 5 条，可溯源）或轻量（top-3 软背景，娱乐区默认）；
                # 完全不检索就表现为"模型不调这个工具"，没有单独的开关参数。
                _is_ent = character.zone == "entertainment"
                # 娱乐区但无示例对话/世界书：只能靠背景检索撑住，日志留痕便于发现"弱角色卡"
                if _is_ent and not has_tavern_components(character):
                    logger.info("ent_char_no_card char=%s（缺示例对话/世界书）", character_id)

                # 用户长期记忆：登录用户跨会话记住背景/偏好/关注主题（匿名不建）
                _memory_block = ""
                _episode_block = ""
                if memory_on:
                    try:
                        from src.core.memory import retrieve_memory_block
                        _memory_block = await retrieve_memory_block(_user_key, request.query)
                    except Exception as _me:
                        print(f"[Memory] 记忆检索失败（忽略）: {_me}")
                    # 往事：用户和这位人物之间发生过的事，按人物隔离召回
                    try:
                        from src.core.memory import retrieve_episode_block
                        _episode_block = await retrieve_episode_block(
                            _user_key, character_id, request.query
                        )
                    except Exception as _ee:
                        print(f"[Memory] 往事召回失败（忽略）: {_ee}")

                initial_state: AgentState = {
                    "query": request.query,
                    "session_id": session_id,
                    "retrieved_docs": [],
                    "analysis": "",
                    "code_result": "",
                    "verification": "",
                    "final_answer": "",
                    "history": history,
                    "route_history": [],
                    "next_agent": None,
                    "error": None,
                    "character_role_prompt": _role_prompt,
                    "persona_messages": _persona_messages,
                    "enable_verification": character.enable_verification,
                    # 后历史指令：历史之后再钉一次角色，防长对话漂移
                    "post_history_directive": build_post_history_directive(
                        character, query=request.query, scan_text=_scan_text
                    ),
                    # 按角色的采样覆盖，未配置则 None（沿用默认）
                    "sampling": _sampling_for(character),
                    "zone": character.zone,
                    "user_memory": _memory_block,
                    "episode_memory": _episode_block,
                    "stream_callback": stream_callback,
                }

                # 一对一：chat_agent 自己持有检索工具的唯一执行体
                # （framework/chat_agent.py）。教育区/娱乐区不再分两条路，
                # 检索力度由工具的 strong 参数在运行时决定。
                from framework.chat_agent import run_chat_agent

                async def _on_stage(name: str) -> None:
                    # 阶段进度：agent_done 事件，前端据此显示"判断该怎么回应""翻查原著"。
                    # 阶段名沿用旧节点标识，前端映射表零改动。
                    await token_queue.put({"__node_done__": name, "output": {}})

                if preview_enabled:
                    async def _on_prompt(preview: dict) -> None:
                        await token_queue.put({"type": "prompt_preview", **preview})

                    accumulated = await run_chat_agent(initial_state, on_stage=_on_stage, on_prompt=_on_prompt)
                else:
                    accumulated = await run_chat_agent(initial_state, on_stage=_on_stage)

                tail = content_filter.finish()
                if tail:
                    await token_queue.put(tail)
                answer = accumulated.get("final_answer", "")
                info_gap_qs = accumulated.get("info_gap_questions")
                if answer:
                    blocked = content_filter.blocked or contains_sensitive(answer)
                    if blocked:
                        answer = refusal_message()
                        info_gap_qs = None
                    saved = accept_answer({
                        "route_history": accumulated.get("route_history", []),
                        "final_answer": answer,
                        "analysis": accumulated.get("analysis", ""),
                        "retrieved_docs": [] if blocked else accumulated.get("retrieved_docs", []),
                        "info_gap_questions": info_gap_qs,
                        "graph_used": not blocked and bool(accumulated.get("graph_used", False)),
                        # 编号在证据进入模型时已定（framework/chat_agent.py 的 sink["doc_map"]），
                        # 这里原样转发，不再对累计 docs 重编号——重编会让角标指错资料。
                        # 只有上游没带清单时（测试 mock / 旧实现）才按 docs 现算一份。
                        "doc_map": (
                            [] if blocked else accumulated["doc_map"] if "doc_map" in accumulated
                            else _build_doc_map(accumulated.get("retrieved_docs", []) or [])
                        ),
                    })
                    if not saved:
                        return
                    # 记忆提取改为「停顿触发」：每轮回答后只攒轮次、重置 5 分钟倒计时，
                    # 用户停下 5 分钟才把这批对话一次性交给提取。聊 10 轮 = 2 次调用
                    # 而不是 20 次。同一会话内人物靠对话历史就能看到前面的轮次，
                    # 停顿前没提取不影响体验（详见 src/core/memory_debounce.py）。
                    if memory_on and get_memory_store().preference(_user_key) == memory_state:
                        from src.core.memory_debounce import get_debouncer
                        get_debouncer().schedule(
                            _user_key, character_id, character.name,
                            request.query, answer, generation=memory_generation,
                        )
                if answer and not history_before and not request.regenerate and not preview_enabled:
                    # 只存回放需要的字段；不保留整段检索原文，也不共享可变列表。
                    _ANSWER_CACHE[cache_key] = (
                        time.time() + _ANSWER_CACHE_TTL,
                        deepcopy({key: result_box.get(key) for key in (
                            "final_answer", "route_history", "info_gap_questions", "graph_used", "doc_map",
                        )}),
                    )
                    # 过期清理：字典只进不出是慢泄漏（长期运行每条 (角色,问题) 占一条），
                    # 超过软上限时先清过期项，清完仍超则按插入序淘汰最旧的
                    if len(_ANSWER_CACHE) > 512:
                        now = time.time()
                        for k in [k for k, v in _ANSWER_CACHE.items() if v[0] < now]:
                            _ANSWER_CACHE.pop(k, None)
                        while len(_ANSWER_CACHE) > 512:
                            _ANSWER_CACHE.pop(next(iter(_ANSWER_CACHE)), None)
                    print(f"[Persona Query] 已缓存答案: {cache_key}")
            except asyncio.CancelledError:
                store.end_turn(session_id, turn_id, "stopped")
            except Exception as e:
                store.end_turn(session_id, turn_id, "failed")
                pipeline_error.append(e)
            finally:
                store.end_turn(session_id, turn_id, "failed")
                _chat_tasks.pop((session_id, turn_id), None)
                await token_queue.put(None)
        async def supervise_pipeline():
            pipeline = asyncio.create_task(run_pipeline())
            _chat_tasks[(session_id, turn_id)] = pipeline
            try:
                while not pipeline.done():
                    await asyncio.wait({pipeline}, timeout=2)
                    if not pipeline.done() and not store.renew_turn(session_id, turn_id):
                        pipeline.cancel()
                await pipeline
            except asyncio.CancelledError:
                # 取消入口可能在子任务首次调度前触发，仍须释放 SSE 读取端。
                await token_queue.put(None)
            except Exception as error:
                pipeline.cancel()
                pipeline_error.append(error)
                await token_queue.put(None)
            finally:
                _chat_tasks.pop((session_id, turn_id), None)

        try:
            cached = _ANSWER_CACHE.get(cache_key)
            cache_hit = bool(
                not preview_enabled and not history_before and not request.regenerate and cached
                and cached[0] > time.time() and cached[1].get("final_answer")
            )
            pipeline_task = (
                asyncio.create_task(supervise_pipeline())
                if run["status"] == "started" and not cache_hit else None
            )
            if run["status"] == "completed":
                result_box.update(run)
            elif cache_hit:
                logger.info("cache_hit ip=%s key=%s", client_ip, cache_key)
                was_cache_hit = True
                accept_answer(cached[1])
            yield f"data: {json.dumps({'type': 'start', 'session_id': session_id, 'turn_id': turn_id})}\n\n"
            yield f"data: {json.dumps({'type': 'thinking', 'content': f'{character.name}正在思考...'})}\n\n"
            if pipeline_task:
                while True:
                    item = await token_queue.get()
                    if item is None:
                        break
                    if isinstance(item, dict) and "__node_done__" in item:
                        node_name = item["__node_done__"]
                        yield f"data: {json.dumps({'type': 'agent_done', 'agent': node_name})}\n\n"
                    elif isinstance(item, dict) and item.get("type") == "prompt_preview":
                        yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                    elif isinstance(item, str):
                        yield f"data: {json.dumps({'type': 'token', 'content': item})}\n\n"

                await pipeline_task

                if pipeline_error:
                    raise pipeline_error[0]

            final_answer = result_box.get("final_answer", "")
            if not final_answer and (store.get_turn(session_id, turn_id) or {}).get("status") == "stopped":
                yield f"data: {json.dumps({'type': 'stopped', 'turn_id': turn_id})}\n\n"
                yield f"data: {json.dumps({'type': 'end', 'session_id': session_id})}\n\n"
                return
            if not final_answer:
                raise RuntimeError("本轮回答未能保存，请重试")
            route_history = result_box.get("route_history", [])
            info_gap_qs = result_box.get("info_gap_questions")
            graph_used = bool(result_box.get("graph_used", False))

            # 引用标注映射：正文 [n] / 推断 [Gk] → 资料（来源/章节），前端渲染悬浮出处。
            # 编号在证据进入模型时已由 chat_agent 分配一次，这里只转发。
            _doc_map = result_box.get("doc_map") or []

            yield f"data: {json.dumps({'type': 'trace', 'route_history': route_history})}\n\n"

            if info_gap_qs and final_answer:
                yield f"data: {json.dumps({'type': 'questions', 'content': final_answer, 'questions': info_gap_qs, 'graph_used': graph_used, 'doc_map': _doc_map})}\n\n"
            elif final_answer:
                yield f"data: {json.dumps({'type': 'result', 'content': final_answer, 'graph_used': graph_used, 'doc_map': _doc_map})}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'result', 'content': '查询完成'})}\n\n"

            # ---- 引用出处：直接由本轮注入清单生成，不再异步跑核查 ----
            # 出处（著作名/章节）在检索阶段就随 metadata 进来了，_build_doc_map 已经把它整理成
            # 与正文角标 [n] / [Gk] 一一对应的清单。旧实现为此另跑一遍 verifier：论断级
            # n-gram 核查 + 论断>3 时一次 LLM，最长等 15s，只为了抽出和 doc_map 重复的出处；
            # 而它真正的产出（原著有据/部分依据/引用可信度）前端从未展示。2026-10-22 删除。
            if character.enable_verification and _doc_map:
                _cite = _citations_from_doc_map(_doc_map)
                if _cite:
                    yield f"data: {json.dumps({'type': 'citations', 'content': _cite, 'graph_used': graph_used})}\n\n"

            # ---- 知识图谱自动构建：推迟到回答返回之后再触发 ----
            # 避免后台构建的成百次 LLM 调用与本次回答争夺 DeepSeek API / CPU（见上方注释）。
            # 失败退避：构建失败（如上游空响应熔断）后 1 小时内不自动重试，
            # 防止每次对话都重新触发一次注定失败的几百次 LLM 调用拖垮服务。
            if (not settings.production_mode and not was_cache_hit and settings.graph_rag_enabled and settings.graph_auto_build
                    and character.zone == "education"):
                try:
                    from src.retrieval.knowledge_graph import graph_exists as _ge
                    _col = character.chroma_collection
                    _fail_at = _GRAPH_BUILD_FAIL_AT.get(_col, 0)
                    _backoff_ok = (time.time() - _fail_at) > 3600
                    if not _ge(_col) and _backoff_ok:
                        if not _graph_job_building(_col):
                            asyncio.create_task(_run_graph_build(_col, force=False))
                            logger.info("auto_build_graph char=%s col=%s", character_id, _col)
                except Exception as _ae:
                    print(f"[GraphAutoBuild] 自动构建触发失败（忽略）: {_ae}")

            logger.info(
                "done ip=%s char=%s elapsed_ms=%d answer_chars=%d",
                client_ip, character_id,
                int((time.time() - t0) * 1000), len(final_answer),
            )
            try:
                prompt_chars = len(request.query) + sum(len(q) + len(a) for q, a in history_before)
                input_tokens, output_tokens = usage_for(rid)
                get_monitor().record(
                    request_id=rid,
                    character=character_id,
                    prompt_chars=prompt_chars,
                    answer_chars=len(final_answer),
                    prompt_tokens=0 if was_cache_hit else input_tokens,
                    completion_tokens=0 if was_cache_hit else output_tokens,
                    latency_ms=int((time.time() - t0) * 1000),
                    cache_hit=was_cache_hit,
                    stages=stages_snapshot(),
                )
            except Exception as e:
                print(f"[Monitor] 用量记录失败: {e}")
            yield f"data: {json.dumps({'type': 'end', 'session_id': session_id})}\n\n"

        except Exception as e:
            logger.exception("query_error ip=%s char=%s", client_ip, character_id)
            store.end_turn(session_id, turn_id, "failed")
            # LLMEmptyResponseError 会把本轮已花掉的检索结果挂在自己身上带出来
            # （sink 是 chat_agent 的局部变量，不挂就随栈销毁）。这里落一条日志，
            # 让"资料可用于排查"真的成立——用户侧仍然只收到 error 事件。
            _carried = getattr(e, "docs", None) or []
            if _carried:
                logger.warning(
                    "query_error 带出本轮检索 %d 条，来源=%s",
                    len(_carried),
                    [(d.metadata or {}).get("source", "?") for d in _carried[:3]],
                )
            try:
                input_tokens, output_tokens = usage_for(rid)
                get_monitor().record(
                    request_id=rid,
                    character=character_id,
                    prompt_chars=len(request.query),
                    prompt_tokens=input_tokens,
                    completion_tokens=output_tokens,
                    latency_ms=int((time.time() - t0) * 1000),
                    error=True,
                    stages=stages_snapshot(),
                )
            except Exception:
                pass
            error_event = {"type": "error", "content": str(e)}
            if getattr(e, "status_code", None) == 429:
                error_event.update(status_code=429, content="模型暂时无法接受更多请求，请稍后重试")
            elif isinstance(e, (APITimeoutError, TimeoutError)):
                error_event.update(status_code=504, content="模型响应超时，请稍后重试")
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'end', 'session_id': session_id})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store" if preview_enabled else "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/persona/roundtable")
async def persona_roundtable_endpoint(http_request: Request, request: "RoundtableRequest"):
    """
    圆桌会议端点（流式输出）：将多名名人拉入同一议题，主持人决定谁发言、相互交锋。

    请求体：{ topic, character_ids:[...], rounds, session_id?, picker? }
    返回 SSE 事件流：start / round / choice / choice_request / speaker_start / token /
    speaker_end / converged / budget_exhausted / end /
    summary_start / summary / summary_end / error。

    picker="agent" 时按角色提交的有效请缨排序选人。
    picker="user" 时用户当主持人：遇到决策点会推 `choice_request` 并**挂起**这条流
    （不会再收到 end）。前端随后 POST .../choice 继续，那条请求返回的是续流的 SSE。
    """
    rid = uuid.uuid4().hex[:12]
    set_request_id(rid)
    logger = get_logger("persona.roundtable")
    client_ip = _client_ip(http_request)
    topic = (request.topic or "").strip()
    character_ids = [str(c).strip() for c in (request.character_ids or []) if str(c).strip()]
    rounds = int(request.rounds or 1)
    picker = "agent" if str(request.picker or "").lower() == "agent" else "user"
    session_id = request.session_id or str(uuid.uuid4())
    owner = data_owner(http_request)
    logger.info(
        "start ip=%s topic=%r speakers=%s rounds=%d picker=%s",
        client_ip, topic[:60], character_ids, rounds, picker,
    )

    if not topic:
        raise HTTPException(status_code=400, detail="请提供圆桌会议的议题 topic")
    if len(character_ids) < 2:
        raise HTTPException(status_code=400, detail="圆桌会议至少需要选择 2 位对话者")
    if len(character_ids) > MAX_ROUNDTABLE_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"圆桌会议最多支持 {MAX_ROUNDTABLE_CHARS} 位对话者（人太多会削弱交锋感）",
        )
    # 只保留确实存在的角色，并去重
    valid_ids = []
    seen = set()
    for cid in character_ids:
        if cid in seen:
            continue
        if character_for(cid, owner):
            seen.add(cid)
            valid_ids.append(cid)
    if len(valid_ids) < 2:
        raise HTTPException(
            status_code=400,
            detail="有效的对话者不足 2 位",
        )

    _check_rate(
        (lambda u: f"user:{u['id']}" if u else client_ip)(get_current_user(http_request)),
        per_minute=settings.rate_limit_per_minute, per_day=settings.rate_limit_per_day,
    )

    # 输入侧内容安全：命中敏感词直接礼貌拒绝，不进入流水线
    if contains_sensitive(topic):
        logger.info("blocked_sensitive ip=%s topic=%r", client_ip, topic[:60])

        async def _refusal_stream():
            yield f"data: {json.dumps({'type': 'error', 'content': refusal_message()})}\n\n"
            yield f"data: {json.dumps({'type': 'end', 'session_id': session_id})}\n\n"

        return StreamingResponse(
            _refusal_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    t0 = time.time()
    if owner and request.session_id and not _get_session_store().resource_owner("roundtable", session_id):
        if await roundtable_snapshot(session_id) is not None:
            raise HTTPException(status_code=404, detail="记录不存在")
    _require_resource("roundtable", session_id, owner, claim=True)
    set_request_id(f"rt:{session_id}")
    try:
        events = await prepare_roundtable_start(
            topic, valid_ids, rounds, session_id, picker=picker, on_complete=_persist_roundtable_result,
        )
    except RoundtableConflictError as exc:
        raise HTTPException(status_code=409, detail=exc.content) from exc

    async def event_stream():
        async for chunk in _roundtable_sse(
            events,
            session_id=session_id,
            logger=logger,
            client_ip=client_ip,
            t0=t0,
        ):
            yield chunk

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _roundtable_sse(agen, *, session_id: str, logger, client_ip: str, t0: float):
    """只负责传输事件；会议运行和最终落库由后台任务负责，不依赖订阅连接存活。"""
    try:
        async for evt in agen:
            yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
    except Exception as exc:
        logger.exception("roundtable_stream_error session=%s ip=%s", session_id, client_ip)
        yield f"data: {json.dumps({'type': 'error', 'content': str(exc)}, ensure_ascii=False)}\n\n"


async def _persist_roundtable_result(end_payload: dict, summary: dict):
    """每次正常完场由拥有执行权的后台任务调用一次，断线或多订阅不会重复落库。"""
    session_id = str(end_payload.get("session_id") or "")
    logger = get_logger("persona.roundtable")
    _get_session_store().save_roundtable(
        session_id=session_id,
        topic=end_payload.get("topic") or "",
        speakers=end_payload.get("speakers") or [],
        rounds=int(end_payload.get("rounds") or 0),
        transcript=end_payload.get("transcript") or [],
        summary=summary or {},
    )
    stages = dict(end_payload.get("timings") or {})
    meeting_ms = int(end_payload.get("meeting_ms") or 0)
    stages["total_ms"] = meeting_ms
    input_tokens, output_tokens = usage_for(f"rt:{session_id}")
    get_monitor().record(
        request_id=f"rt:{session_id}",
        character="roundtable",
        prompt_chars=int(end_payload.get("prompt_chars") or 0),
        answer_chars=int(end_payload.get("answer_chars") or 0),
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        latency_ms=meeting_ms,
        stages=stages,
    )
    logger.info("done session=%s transcript_len=%d stages=%s",
                session_id, len(end_payload.get("transcript") or []), stages)


@router.post("/persona/roundtable/{session_id}/choice")
async def roundtable_choice_endpoint(http_request: Request, session_id: str, request: "RoundtableChoiceRequest"):
    """用户点将（用户当主持人时）：把选择喂回挂起的会议，并**继续推送后续事件的 SSE 流**。

    返回的不是 JSON 而是 SSE——因为点将不是"写个值就走"，它要把会议接着开下去。
    与旧实现的区别：不再"写进内存 + 唤醒某个正在等待的流"，而是把选择作为
    `Command(resume=...)` 交给 LangGraph，从 checkpoint 恢复现场。所以点将请求可以
    落在任意一个 worker 上，也不会因进程重启而丢——只要连的是同一个 checkpoint 库。

    character_id 必须是本轮请缨候选，或显式传 __end__ 结束讨论。
    空值与无效选择返回 400，保留挂起现场，不代替用户选人。会议已经结束则返回 409。
    """
    _require_resource("roundtable", session_id, data_owner(http_request))
    cid = (request.character_id or "").strip()
    decision_id = (request.decision_id or "").strip()
    if not cid or not decision_id:
        raise HTTPException(status_code=400, detail="点将必须包含当前轮次的决定标识和所选人物")
    set_request_id(f"rt:{session_id}")
    try:
        events = await prepare_roundtable_choice(
            session_id, cid, decision_id, on_complete=_persist_roundtable_result,
        )
    except RoundtableConflictError as exc:
        status = 400 if exc.code == "invalid_choice" else 409
        raise HTTPException(status_code=status, detail=exc.content) from exc

    logger = get_logger("persona.roundtable")
    t0 = time.time()

    async def event_stream():
        async for chunk in _roundtable_sse(
            events,
            session_id=session_id,
            logger=logger,
            client_ip="choice",
            t0=t0,
        ):
            yield chunk

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/persona/roundtable/{session_id}/pending")
async def roundtable_pending_endpoint(http_request: Request, session_id: str):
    """查这场会议此刻是否挂在"等点将"，是则返回全部请缨回执与可选候选人。

    用途：用户当主持人时挂起了会议，前端刷新/断线重连后靠它把点将弹窗找回来。
    挂起状态落在 SQLite 的 checkpoint 里，所以换进程、隔一段时间回来都还在。
    """
    _require_resource("roundtable", session_id, data_owner(http_request))
    pending = await roundtable_pending_choice(session_id)
    if pending is None:
        return {"pending": False}
    return {"pending": True, **pending}


@router.get("/persona/roundtable/{session_id}/snapshot")
async def roundtable_snapshot_endpoint(http_request: Request, session_id: str):
    """恢复整场会议的权威快照，包含已完成正文、配额与当前点将状态。"""
    _require_resource("roundtable", session_id, data_owner(http_request))
    snapshot = await roundtable_snapshot(session_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="圆桌会议记录不存在")
    return snapshot


@router.post("/persona/roundtable/{session_id}/continue")
async def roundtable_continue_endpoint(http_request: Request, session_id: str):
    """继续已保存的会议；先返回完整快照，运行中的会议不重复发起点将。"""
    _require_resource("roundtable", session_id, data_owner(http_request))
    set_request_id(f"rt:{session_id}")
    try:
        events = await continue_roundtable(session_id, on_complete=_persist_roundtable_result)
    except RoundtableConflictError as exc:
        status = 404 if exc.code in ("not_found", "session_missing") else 409
        raise HTTPException(status_code=status, detail=exc.content) from exc
    logger = get_logger("persona.roundtable")
    return StreamingResponse(
        _roundtable_sse(events, session_id=session_id, logger=logger, client_ip="continue", t0=time.time()),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


# ============================================================
# 圆桌会议会话管理（历史 / 查看 / 删除）
# ============================================================
@router.get("/persona/roundtable/history")
async def roundtable_history_endpoint(http_request: Request):
    """圆桌会议历史（最近 30 天，按时间倒序；不含完整发言，查看详情走 GET /persona/roundtable/{session_id}）"""
    items = _get_session_store().list_roundtables(ttl_days=30, owner=data_owner(http_request))
    return {"items": items}


@router.get("/persona/roundtable/{session_id}")
async def roundtable_get_endpoint(http_request: Request, session_id: str):
    """按 session_id 查看一场圆桌会议（议题、与会者、完整发言记录）"""
    _require_resource("roundtable", session_id, data_owner(http_request))
    data = _get_session_store().get_roundtable(session_id)
    if not data:
        raise HTTPException(status_code=404, detail="圆桌会议记录不存在")
    return data


@router.delete("/persona/roundtable/{session_id}")
async def roundtable_delete_endpoint(http_request: Request, session_id: str):
    """删除一场圆桌会议记录（连同它在 checkpoint 库里的图现场一起清掉）"""
    _require_resource("roundtable", session_id, data_owner(http_request))
    await drop_roundtable_checkpoint(session_id, strict=True)
    _get_session_store().delete_roundtable(session_id)
    return {"ok": True, "session_id": session_id}


class RoundtableRequest(BaseModel):
    """圆桌会议（争鸣）请求"""
    topic: str
    character_ids: list[str]
    rounds: int = 1
    session_id: Optional[str] = None
    # 谁当主持人：user = 用户自己（遇决策点挂起等他点将，他全权负责）；
    #             agent = 代班主持（从同一批角色请缨中按规则选人）
    picker: str = "user"


class RoundtableChoiceRequest(BaseModel):
    """当前决定标识与选择共同提交；重复或过期标识不能再次消费。"""
    character_id: str = ""
    decision_id: str = ""


@router.post("/persona/upload")
async def persona_upload_document(
    http_request: Request,
    file: UploadFile = File(...),
    character_id: str = "jung",
):
    """
    上传文档到名人对话知识库

    文档会被存入对应角色的 ChromaDB collection。
    """
    rid = uuid.uuid4().hex[:12]
    set_request_id(rid)
    logger = get_logger("persona.upload")
    client_ip = _client_ip(http_request)
    logger.info("start ip=%s char=%s file=%s", client_ip, character_id, file.filename)
    _check_rate(client_ip, per_minute=5, per_day=settings.upload_limit_per_day)
    owner = data_owner(http_request, allow_guest=True)
    character = character_for(character_id, owner)
    if not character:
        raise HTTPException(
            status_code=400,
            detail=f"角色 '{character_id}' 不存在",
        )
    if settings.production_mode and not character.is_custom:
        require_operations(http_request)

    allowed_types = {".pdf", ".md", ".py", ".txt", ".java", ".cpp", ".c", ".js"}
    filename = (file.filename or "unknown").replace("\\", "/").rsplit("/", 1)[-1]
    file_ext = "." + filename.split(".")[-1].lower() if "." in filename else ""

    if file_ext not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {file_ext}。支持的类型: {', '.join(allowed_types)}",
        )

    document_id = str(uuid.uuid4())
    max_bytes = settings.upload_max_mb * 1024 * 1024

    # 先按 Content-Length 预检，避免大文件直接打满内存
    content_length = http_request.headers.get("content-length", "")
    if content_length.isdigit() and int(content_length) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"文件超过大小限制（最大 {settings.upload_max_mb}MB）",
        )

    file_path = None
    try:
        upload_dir = Path("data/raw")
        upload_dir.mkdir(parents=True, exist_ok=True)
        file_path = upload_dir / f"{document_id}_{filename}"
        total = 0
        try:
            with file_path.open("wb") as buffer:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"文件超过大小限制（最大 {settings.upload_max_mb}MB）",
                        )
                    buffer.write(chunk)
        except HTTPException:
            file_path.unlink(missing_ok=True)
            raise
        if total == 0:
            file_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="文件为空，请重新上传")

        print(f"[Persona Upload] 文件已保存: {file_path}")

        parser = DocumentParser()
        elements = parser.parse(file_path)
        print(f"[Persona Upload] 文档解析完成: {len(elements)} 个元素")

        chunker = AdaptiveChunker(
            min_size=settings.chunk_size // 2,
            max_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        chunks = chunker.chunk(elements, source=filename)
        print(f"[Persona Upload] 文档分块完成: {len(chunks)} 个块")

        # 非正文块过滤（书名页/版权页/目录/碎片），必须在向量化之前，
        # 否则 embedding 对应的是过滤前的文本。见 src/retrieval/corpus_filter.py
        from src.retrieval.corpus_filter import clean_chunks
        before = len(chunks)
        chunks, dropped = clean_chunks(chunks)
        if dropped:
            print(f"[Persona Upload] 非正文块过滤: 丢弃 {before - len(chunks)} 块 {dict(dropped)}")
        if not chunks:
            file_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="文档里没有可入库的正文（只有书名页/版权页/目录）")

        embedder = get_embedder()
        vectors, metadatas = embedder.embed_documents_with_metadata(chunks)

        client = get_chroma_client()

        # 使用角色对应的 collection
        collection = client.get_or_create_collection(
            name=character.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch_end = min(i + batch_size, len(chunks))
            batch_ids = [f"{document_id}_{j}" for j in range(i, batch_end)]
            batch_texts = [chunks[j].page_content for j in range(i, batch_end)]
            batch_metadatas = [chunks[j].metadata for j in range(i, batch_end)]
            batch_vectors = vectors[i:batch_end]

            collection.add(
                ids=batch_ids,
                documents=batch_texts,
                embeddings=batch_vectors,
                metadatas=batch_metadatas,
            )

        file_path.unlink()

        # BM25 缓存失效：新文档已入库，下次检索自动重建索引
        from src.retrieval.advanced_search import invalidate_bm25_cache
        invalidate_bm25_cache(character.chroma_collection)

        print(f"[Persona Upload] 文档已存入 {character.chroma_collection}: {len(chunks)} 个向量")

        return UploadResponse(
            document_id=document_id,
            filename=filename,
            status="completed",
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"[Persona Upload] 文档处理失败: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"文档处理失败: {str(e)}",
        )
    finally:
        if file_path is not None:
            file_path.unlink(missing_ok=True)


# ============================================================
# 传奇（剧情模式）
# ============================================================
# 与「争鸣」同级的一种玩法：用户给出世界观/主角/配角，然后自己扮演主角推进剧情，
# 叙述与所有配角由同一个模型扮演（为什么是单模型而非多智能体，见 framework/legend.py）。
#
# 与自建角色的边界（用户明确要求「不进入其他对话体系」）：
#   传奇存档是自包含的一坨 JSON（世界观 + 角色卡 + 剧情历史），
#   既不写进 `data/persona_chat/custom/`，也不建 `custom_*` collection，
#   更不会出现在首页「对话对象」列表里。删档即彻底消失。

class LegendNPCIn(BaseModel):
    """传奇里的一个配角（提交用）"""
    name: str
    role: str = ""      # 身份/定位
    persona: str = ""   # 性格、口吻、与主角的关系


class LegendStateFieldIn(BaseModel):
    """状态栏里的一个字段（作者定义的词条/属性）。

    kind: number = 数值（好感度、体力…）；tag = 词条（「受伤」「警觉」…）。
    """
    name: str
    kind: str = "number"
    init: float | str | None = None
    desc: str = ""


class LegendCreateRequest(BaseModel):
    """新建一局传奇"""
    world: str                              # 世界观设定（必填）
    protagonist_name: str                   # 主角名（必填）
    protagonist_desc: str = ""              # 主角身份与设定
    npcs: list[LegendNPCIn] = []            # 配角（0~4 个）
    opening: str = ""                       # 开场情境（可空，让模型自己起头）
    style: str = "classic"                  # 叙事风格：classic / light / dark
    # 状态栏字段定义：通用（每个在场人物各一份）与仅主角
    state_fields: list[LegendStateFieldIn] = []
    only_fields: list[LegendStateFieldIn] = []


class LegendActRequest(BaseModel):
    """玩家的一次行动。action 留空 = 开局（模型自己起头）"""
    action: str = ""
    # 前端持有的最近历史，用于服务重启后恢复上下文（与 /persona/query 同样的思路）
    history: list[dict] = []


def _legend_sse_headers() -> dict:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


def _legend_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/persona/legend/create")
async def persona_legend_create(http_request: Request, request: LegendCreateRequest):
    """新建一局传奇：只落盘设定，不生成内容（开局在 act 里做）。

    为什么创建与开局分开：设定校验失败的代价应该很低（一次 400），
    而开局要调模型（数秒 + token）。先让用户确认设定通过了再花这笔钱。
    """
    client_ip = _client_ip(http_request)
    npcs = [n.model_dump() for n in (request.npcs or [])]
    raw_state_fields = [f.model_dump() for f in (request.state_fields or [])]
    raw_only_fields = [f.model_dump() for f in (request.only_fields or [])]

    ok, why = validate_new_save(
        world=request.world,
        protagonist_name=request.protagonist_name,
        npcs=npcs,
        state_fields=raw_state_fields,
        only_fields=raw_only_fields,
    )
    if not ok:
        raise HTTPException(status_code=400, detail=why)

    _check_rate(
        (lambda u: f"user:{u['id']}" if u else client_ip)(get_current_user(http_request)),
        per_minute=settings.rate_limit_per_minute,
        per_day=settings.rate_limit_per_day,
    )

    # 输入侧内容安全：设定里的敏感内容同样要在进入模型前拦掉
    for field_name, text in (("世界观", request.world),
                             ("主角设定", request.protagonist_desc),
                             ("开场情境", request.opening)):
        if contains_sensitive(text):
            raise HTTPException(status_code=400, detail=f"{field_name}包含不适宜的内容")
    for n in npcs:
        if contains_sensitive(n.get("persona", "")) or contains_sensitive(n.get("role", "")):
            raise HTTPException(status_code=400, detail=f"配角「{n.get('name','')}」的设定包含不适宜的内容")
    # 状态栏字段名与说明同样会进 prompt，一样要过
    for f in raw_state_fields + raw_only_fields:
        if contains_sensitive(str(f.get("name") or "")) or contains_sensitive(str(f.get("desc") or "")):
            raise HTTPException(status_code=400, detail="状态栏词条里包含不适宜的内容")

    style = request.style if request.style in ("classic", "light", "dark") else "classic"
    save = LegendSave(
        id=generate_legend_id(request.protagonist_name),
        title=request.protagonist_name.strip(),
        world=request.world.strip(),
        protagonist_name=request.protagonist_name.strip(),
        protagonist_desc=(request.protagonist_desc or "").strip(),
        npcs=[{
            "name": n["name"].strip(),
            "role": (n.get("role") or "").strip(),
            "persona": (n.get("persona") or "").strip(),
        } for n in npcs if (n.get("name") or "").strip()],
        opening=(request.opening or "").strip(),
        style=style,
        state_fields=normalize_fields(raw_state_fields)[:LEGEND_MAX_STATE_FIELDS],
        only_fields=normalize_fields(raw_only_fields)[:LEGEND_MAX_ONLY_FIELDS],
    )
    # 字段定义落定后把值初始化出来（含每个配角各一份）；之后模型只改值，不动定义
    reset_state(save)
    _require_resource("legend", save.id, data_owner(http_request), claim=True)
    save_legend(save)
    get_logger("persona.legend").info(
        "create ip=%s id=%s npcs=%d", client_ip, save.id, len(save.npcs))
    return {
        "id": save.id,
        "title": save.title,
        "protagonist": save.protagonist_name,
        "npcs": [n["name"] for n in save.npcs],
    }


@router.post("/persona/legend/{legend_id}/act")
async def persona_legend_act(http_request: Request, legend_id: str,
                             request: LegendActRequest):
    """推进一步剧情（SSE 流式）。

    action 留空 = 开局。返回事件：start / token / end / error。

    ★不检索、不标来源：传奇是虚构叙事，没有语料可查，也绝不能给出「出处」。
    这跟「问道」区的硬逻辑正好相反，是这一模式的定义性特征。
    """
    rid = uuid.uuid4().hex[:12]
    set_request_id(rid)
    logger = get_logger("persona.legend")
    client_ip = _client_ip(http_request)

    _require_resource("legend", legend_id, data_owner(http_request))
    save = load_legend(legend_id)
    if save is None:
        raise HTTPException(status_code=404, detail="存档不存在或已删除")

    action = (request.action or "").strip()
    if len(action) > LEGEND_MAX_ACTION_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"单次行动最多 {LEGEND_MAX_ACTION_CHARS} 字",
        )
    if contains_sensitive(action):
        logger.info("blocked_sensitive ip=%s", client_ip)

        async def _refusal():
            yield _legend_event({"type": "error", "content": refusal_message()})
            yield _legend_event({"type": "end", "legend_id": legend_id})
        return StreamingResponse(_refusal(), media_type="text/event-stream",
                                 headers=_legend_sse_headers())

    _check_rate(
        (lambda u: f"user:{u['id']}" if u else client_ip)(get_current_user(http_request)),
        per_minute=settings.rate_limit_per_minute,
        per_day=settings.rate_limit_per_day,
    )

    # 服务重启后前端可把最近历史回灌（存档里也有，这里以更长的为准）
    if request.history and not save.turns:
        save.turns = [
            {"role": h.get("role"), "content": h.get("content") or "",
             "ts": h.get("ts") or 0.0}
            for h in request.history
            if h.get("role") in ("user", "narrator") and (h.get("content") or "").strip()
        ]

    is_opening = not action
    logger.info("act ip=%s id=%s opening=%s len=%d",
                client_ip, legend_id, is_opening, len(action))

    async def event_stream():
        started = time.time()
        yield _legend_event({
            "type": "start",
            "legend_id": save.id,
            "title": save.title,
            "protagonist": save.protagonist_name,
            "npcs": [n["name"] for n in save.npcs],
            "opening": is_opening,
        })
        # ★状态块（<<<STATE … STATE>>>）在流式过程中就被摘掉，玩家看不到。
        # 在流里摘而不是等流完再切：前端边收边渲染，晚切会让状态块在界面上闪一下。
        sieve = LegendStatePatchFilter()
        content_filter = StreamContentFilter()
        parts: list[str] = []
        try:
            async for token in legend_stream_turn(save, None if is_opening else action):
                visible = content_filter.feed(sieve.feed(token))
                if visible:
                    parts.append(visible)
                    yield _legend_event({"type": "token", "content": visible})
            rest = content_filter.feed(sieve.finish()) + content_filter.finish()
            if rest:
                parts.append(rest)
                yield _legend_event({"type": "token", "content": rest})
        except Exception as e:
            logger.warning("stream_failed id=%s: %s", legend_id, e)
            yield _legend_event({
                "type": "error",
                "content": "这一轮生成失败了，请重试（已写好的内容不会丢）。",
            })
            yield _legend_event({"type": "end", "legend_id": legend_id})
            return

        text = refusal_message() if content_filter.blocked else sanitize_output("".join(parts).strip())
        if not text:
            yield _legend_event({
                "type": "error",
                "content": "模型这一轮没有产出内容，请重试。",
            })
            yield _legend_event({"type": "end", "legend_id": legend_id})
            return

        ts = time.time()
        # 只有真的生成了才写历史：开局那次不算一轮（它没有玩家的行动）
        if not is_opening:
            save.turns.append({"role": "user", "content": action, "ts": ts})
        save.turns.append({"role": "narrator", "content": text, "ts": ts})

        # 状态栏：正文带了块就用块（零额外开销）；没带就补一次极小的结构化抽取。
        # 真链路实测模型不会每轮都吐块（跑三遍 1/3、3/3、1/3），不能靠 prompt 赌。
        #
        # ★这一步刻意放在 end 之前、而不是先 end 再补一个 state 事件：
        # 那样前端会提前放开输入框，玩家在抽取还没落盘的窗口里发下一轮，
        # 两轮各自 load→save 整份存档，后写的那份会把先写的状态覆盖掉。
        # 代价是漏块的那一轮要多等约 6 秒（正文已经流式显示出来了，不影响阅读）。
        changed: dict = {"state": {}, "only": {}}
        source = ""
        if save.has_state() and not content_filter.blocked:
            source = "block" if sieve.blocks else "extract"
            try:
                patch = sieve.patch()
                if patch is None:
                    patch = await legend_extract_state_patch(save, text)
                if patch:
                    changed = apply_state_patch(save, patch)
                else:
                    source = ""
            except Exception as e:
                logger.warning("state_patch_failed id=%s: %s", legend_id, e)
                source = ""
        save_legend(save)

        yield _legend_event({
            "type": "end",
            "legend_id": save.id,
            "turns": save.turn_count(),
            "chars": len(text),
            "elapsed_ms": int((time.time() - started) * 1000),
            # 状态栏：整份当前值 + 这一轮真正改动的部分（前端据此刷新面板）
            "state": save.state,
            "only": save.only,
            "changed": changed,
            "state_source": source,   # block / extract / 空 —— 排查用
        })

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers=_legend_sse_headers())


@router.get("/persona/legends")
async def persona_legend_list(http_request: Request):
    """所有传奇存档的摘要（不含剧情全文），按最近更新倒序。"""
    owner = data_owner(http_request)
    store = _get_session_store()
    return {
        "legends": [item for item in list_legends() if store.resource_owner("legend", item["id"]) == owner],
        "max_npcs": LEGEND_MAX_NPCS,
        # 字段上限由服务端给，前端不写死——两边各写一份迟早会漂
        "max_state_fields": LEGEND_MAX_STATE_FIELDS,
        "max_only_fields": LEGEND_MAX_ONLY_FIELDS,
    }


@router.get("/persona/legend/{legend_id}")
async def persona_legend_get(http_request: Request, legend_id: str):
    """读取一局传奇的完整存档（用于续玩）。"""
    _require_resource("legend", legend_id, data_owner(http_request))
    save = load_legend(legend_id)
    if save is None:
        raise HTTPException(status_code=404, detail="存档不存在或已删除")
    return {
        "id": save.id,
        "title": save.title,
        "world": save.world,
        "protagonist_name": save.protagonist_name,
        "protagonist_desc": save.protagonist_desc,
        "npcs": save.npcs,
        "opening": save.opening,
        "style": save.style,
        "turns": save.turns,
        "turn_count": save.turn_count(),
        # 状态栏：字段定义（作者定）与当前值（模型改）
        "state_fields": save.state_fields,
        "only_fields": save.only_fields,
        "state": save.state,
        "only": save.only,
        "created_at": save.created_at,
        "updated_at": save.updated_at,
    }


@router.delete("/persona/legend/{legend_id}")
async def persona_legend_delete(http_request: Request, legend_id: str):
    """删档。彻底删除——传奇不建 collection，没有别处残留。"""
    _require_resource("legend", legend_id, data_owner(http_request))
    if not delete_legend(legend_id):
        raise HTTPException(status_code=404, detail="存档不存在或已删除")
    return {"deleted": True, "id": legend_id}
