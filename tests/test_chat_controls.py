"""
对话操作与角色卡测试。

覆盖：
- 历史截断 / 弹轮：truncate_conversation_history / pop_last_turn（重新生成与历史编辑的后端基础）
- 世界书扫描窗口：最近几轮对话里的关键词也能命中词条（compose_lorebook_scan_text）
- 角色卡导出/导入：card_io.export_card / parse_card 往返与非法输入

（2026-09-30：轻聊快速通道的整句白名单判定已随规则快速通道一起删除——
寒暄与闲聊现在由 chat_agent 的模型自行决定"不检索 / 轻量检索"。）
"""
import pytest

from framework import runtime
from framework.runtime import (
    truncate_conversation_history,
    pop_last_turn,
    restore_turn,
)
from src.core import session_store as session_store_mod
from src.core.config import settings
from scenes.persona_chat.card_io import export_card, parse_card, CARD_FORMAT
from scenes.persona_chat.models import CharacterDef
from scenes.persona_chat import skill_loader
from scenes.persona_chat.skill_loader import PersonaSections, render_persona_skill
from scenes.persona_chat.prompt_builder import (
    compose_lorebook_scan_text,
    build_character_prompt,
    build_post_history_directive,
)


# ============================================================
# 历史截断 / 弹轮
# ============================================================

@pytest.fixture()
def history_session(tmp_path, monkeypatch):
    """准备一个 4 轮历史的测试会话（写真实 SQLite），结束后清理。

    2026-10-26 起历史不再有进程内副本，测试也必须落库。
    """
    monkeypatch.setattr(settings, "session_db_path", str(tmp_path / "sessions.db"))
    monkeypatch.setattr(session_store_mod, "_store", None)   # 重置单例，用新路径
    sid = "test-controls-session"
    runtime.append_conversation(sid, "问题1", "回答1")
    runtime.append_conversation(sid, "问题2", "回答2")
    runtime.append_conversation(sid, "问题3", "回答3")
    runtime.append_conversation(sid, "问题4", "回答4")
    yield sid
    runtime._get_session_store().delete(sid)


def test_truncate_conversation_history(history_session):
    sid = history_session
    n = truncate_conversation_history(sid, 2)
    assert n == 2
    assert runtime.get_conversation_history(sid) == [("问题1", "回答1"), ("问题2", "回答2")]
    # 截断到超出当前长度是空操作；不存在的会话返回 -1
    assert truncate_conversation_history(sid, 10) == 2
    assert truncate_conversation_history("no-such-session", 3) == -1


def test_truncate_to_zero_clears(history_session):
    sid = history_session
    assert truncate_conversation_history(sid, 0) == 0
    assert runtime.get_conversation_history(sid) == []


def test_pop_last_turn(history_session):
    sid = history_session
    # 返回被弹出的旧轮次，重答失败时用它写回
    assert pop_last_turn(sid, expect_query="问题4") == ("问题4", "回答4")
    turns = runtime.get_conversation_history(sid)
    assert turns[-1] == ("问题3", "回答3")
    # 校验失败时不弹（防止并发误删）
    assert pop_last_turn(sid, expect_query="问题1") is None
    assert len(turns) == 3


def test_pop_last_turn_empty_session(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "session_db_path", str(tmp_path / "sessions.db"))
    monkeypatch.setattr(session_store_mod, "_store", None)
    assert pop_last_turn("test-pop-empty") is None


def test_restore_turn_puts_popped_answer_back(history_session):
    """重答失败保住原版：弹出 → 写回 → 历史与弹出前完全一致"""
    sid = history_session
    before = runtime.get_conversation_history(sid)
    popped = pop_last_turn(sid, expect_query="问题4")
    assert popped == ("问题4", "回答4")
    assert len(runtime.get_conversation_history(sid)) == len(before) - 1
    assert restore_turn(sid, popped) is True
    assert runtime.get_conversation_history(sid) == before


# ============================================================
# 世界书扫描窗口
# ============================================================

def _char_with_lorebook(tmp_path, monkeypatch):
    monkeypatch.setattr(skill_loader, "SKILL_DIR", tmp_path)
    character = CharacterDef(
        id="t", name="测试人物", description="",
        chroma_collection="persona_t", data_source="",
    )
    sections = PersonaSections(
        role_prompt="你是测试人物。",
        lorebook=[
            {"keyword": " shadow", "content": "阴影是你不愿承认的那部分自己。"},
        ],
    )
    (tmp_path / "t.md").write_text(render_persona_skill(character, sections), encoding="utf-8")
    return character


def test_lorebook_scan_text_contains_history():
    history = [("我们刚才聊的阴影是什么", "阴影是人格中被压抑的部分。"), ("后来呢", "后来你谈到了整合。")]
    text = compose_lorebook_scan_text("那它要怎么面对", history)
    assert "阴影" in text and "那它要怎么面对" in text
    # 扫描窗口只取最近几轮
    long_history = [(f"q{i}", f"a{i}") for i in range(10)]
    text2 = compose_lorebook_scan_text("q", long_history)
    assert "a0" not in text2 and "a9" in text2


def test_lorebook_triggers_via_recent_history(tmp_path, monkeypatch):
    """关键词只出现在最近几轮对话里（不在本轮消息中），词条也应被注入。"""
    char = _char_with_lorebook(tmp_path, monkeypatch)
    scan_text = compose_lorebook_scan_text(
        "那它要怎么面对", [("我们刚才聊的 shadow 是什么", "……")]
    )
    prompt = build_character_prompt(char, query="那它要怎么面对", scan_text=scan_text)
    assert "阴影是你不愿承认的那部分自己" in prompt
    # 世界书简化后只有一个人设之后的注入点，「历史之后」那一档已删除。
    # 同一关键词重复出现时先到先得——后加的重复词条不占注入名额。
    sections = skill_loader.resolve_persona_sections(char)
    sections.lorebook.append({"keyword": "shadow", "content": "重复关键词词条"})
    (tmp_path / "t.md").write_text(render_persona_skill(char, sections), encoding="utf-8")
    prompt2 = build_character_prompt(char, query="那它要怎么面对", scan_text=scan_text)
    assert "阴影是你不愿承认的那部分自己" in prompt2
    assert "重复关键词词条" not in prompt2
    # 后历史指令只承载语气与格式约束，不再注入任何词条
    post = build_post_history_directive(char, query="那它要怎么面对", scan_text=scan_text)
    assert "阴影是你不愿承认的那部分自己" not in post
    assert "重复关键词词条" not in post


def test_lorebook_not_triggered_without_history_hit(tmp_path, monkeypatch):
    char = _char_with_lorebook(tmp_path, monkeypatch)
    prompt = build_character_prompt(char, query="今天天气不错")
    assert "阴影是你不愿承认的那部分自己" not in prompt


# ============================================================
# 角色卡导出 / 导入
# ============================================================

def _full_card_char():
    return CharacterDef(
        id="demo", name="演示人物", description="简介", role_prompt="你是演示人物。",
        chroma_collection="persona_demo", data_source="",
        first_mes="坐。", mes_example="{{user}}: 你好\n{{char}}: 嗯。",
        scenario="书房夜谈", personality="沉稳、毒舌",
        lorebook=[
            {"keyword": "阴影", "content": "……", "position": "before_char"},
            {"keyword": "", "content": "缺关键词，导出时应被丢弃"},
        ],
        zone="education", theme="paper", enable_verification=True, is_custom=True,
        voice_directive="用短句，保留讽刺。",
        post_history_instructions="直接回应最后一个问题。",
    )


def test_card_export_parse_roundtrip(tmp_path, monkeypatch):
    from scenes.persona_chat import custom_store
    monkeypatch.setattr(custom_store, "CUSTOM_DIR", tmp_path)
    char = _full_card_char()
    custom_store.save_custom_character(char)
    card = export_card(char, background="背景全文")
    assert card["format"] == CARD_FORMAT
    fields = parse_card(card)
    assert fields["name"] == "演示人物"
    assert fields["role_prompt"] == "你是演示人物。"
    assert fields["first_mes"] == "坐。"
    assert fields["zone"] == "education"
    assert fields["enable_verification"] is True
    assert fields["background"] == "背景全文"
    assert fields["voice_directive"] == "用短句，保留讽刺。"
    assert fields["post_history_instructions"] == "直接回应最后一个问题。"
    # 缺关键词的词条被清洗掉
    assert len(fields["lorebook"]) == 1
    assert fields["lorebook"][0]["keyword"] == "阴影"


def test_card_rejects_invalid():
    with pytest.raises(ValueError):
        parse_card("not a dict")
    with pytest.raises(ValueError):
        parse_card({"format": CARD_FORMAT, "name": ""})
    # 既无人设也无背景
    with pytest.raises(ValueError):
        parse_card({"format": CARD_FORMAT, "name": "某人"})
    # 不认识的格式 / 过新的版本
    with pytest.raises(ValueError):
        parse_card({"format": "someone-else", "name": "x", "role_prompt": "y"})
    with pytest.raises(ValueError):
        parse_card({"format": CARD_FORMAT, "version": 99, "name": "x", "role_prompt": "y"})


def test_card_importable_without_background_when_role_prompt_present():
    fields = parse_card({"format": CARD_FORMAT, "name": "某人", "role_prompt": "你是某人。"})
    assert fields["role_prompt"] == "你是某人。"
    assert fields["background"] == ""
    assert fields["lorebook"] == []
