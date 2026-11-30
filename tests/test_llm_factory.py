"""LLM 工厂的参数兼容层：Kimi 不认 reasoning_effort，别把请求打成 400。"""
from src.core import llm as llm_mod


def _capture(monkeypatch, *, model: str, base_url: str = "https://api.example.com/v1"):
    """把 ChatOpenAI 换成捕针，返回它收到的 kwargs。"""
    captured = {}

    class FakeChat:
        def __init__(self, **kw):
            captured.update(kw)

        def with_fallbacks(self, others):
            return self

    monkeypatch.setattr(llm_mod, "ChatOpenAI", FakeChat)
    monkeypatch.setattr(
        llm_mod,
        "resolve_llm_config",
        lambda settings: {
            "api_key": "sk-test-1234567890",
            "base_url": base_url,
            "model": model,
            "fallback_model": "",
        },
    )
    # 不建共享连接池，避免测试里起事件循环
    monkeypatch.setattr(llm_mod, "_shared_async_http_client", lambda: None)
    return captured


def test_kimi_drops_reasoning_effort(monkeypatch):
    captured = _capture(monkeypatch, model="kimi-k2-0905", base_url="https://api.moonshot.cn/v1")
    llm_mod.get_chat_llm(reasoning_effort="none")
    assert "reasoning_effort" not in captured


def test_moonshot_base_url_drops_reasoning_effort(monkeypatch):
    """模型名没写 kimi、但地址是 moonshot 的，也要剥。"""
    captured = _capture(monkeypatch, model="moonshot-v1-8k")
    llm_mod.get_chat_llm(reasoning_effort="none")
    assert "reasoning_effort" not in captured


def test_deepseek_keeps_reasoning_effort(monkeypatch):
    captured = _capture(monkeypatch, model="deepseek-chat")
    llm_mod.get_chat_llm(reasoning_effort="none")
    assert captured["reasoning_effort"] == "none"
