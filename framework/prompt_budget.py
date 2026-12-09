"""一对一生成的输入预算和请求级提示词预览。"""

import json
import re
from dataclasses import dataclass

from langchain_core.messages import convert_to_openai_messages


_ASCII_RUN = re.compile(r"[\x00-\x7f]+")
_REPLY_FRAMING_TOKENS = 4


def estimate_text_tokens(text: str) -> int:
    """跨模型的本地估算，汉字等非 ASCII 字符按每字 2 token 预留。"""
    ascii_chars = ascii_tokens = 0
    for match in _ASCII_RUN.finditer(text):
        size = match.end() - match.start()
        ascii_chars += size
        ascii_tokens += (size + 2) // 3
    return ascii_tokens + (len(text) - ascii_chars) * 2


def message_tokens(messages: list) -> int:
    total = 0
    for message in messages:
        if isinstance(message, tuple):
            total += 8 + estimate_text_tokens(message[1])
        else:
            wire = convert_to_openai_messages(message)
            total += 8 + estimate_text_tokens(json.dumps(wire, ensure_ascii=False))
    return total


class PromptBudgetError(ValueError):
    """必需的消息超出输入容量。"""


@dataclass(frozen=True)
class PromptBudget:
    context_tokens: int
    reply_tokens: int
    tools: tuple[dict, ...] = ()

    @property
    def input_tokens(self) -> int:
        return self.context_tokens - self.reply_tokens

    @property
    def overhead_tokens(self) -> int:
        schema_tokens = estimate_text_tokens(json.dumps(self.tools, ensure_ascii=False)) if self.tools else 0
        return _REPLY_FRAMING_TOKENS + schema_tokens


@dataclass
class PromptAssembly:
    budget: PromptBudget
    sections: list[tuple[str, list]]
    required_tokens: int
    latest_history_tokens: int

    @property
    def messages(self) -> list:
        return [message for _, messages in self.sections for message in messages]

    def evidence_space(self, *, keep_latest: bool = True) -> int:
        available = self.budget.input_tokens - self.required_tokens
        if keep_latest and self.latest_history_tokens <= available:
            available -= self.latest_history_tokens
        return available

    def preview(self) -> dict:
        sections = [
            {
                "name": name,
                "estimated_tokens": message_tokens(messages),
                "messages": convert_to_openai_messages(messages),
            }
            for name, messages in self.sections if messages
        ]
        return {
            "context_tokens": self.budget.context_tokens,
            "input_budget_tokens": self.budget.input_tokens,
            "reserved_reply_tokens": self.budget.reply_tokens,
            "estimated_overhead_tokens": self.budget.overhead_tokens,
            "estimated_input_tokens": self.budget.overhead_tokens + sum(
                section["estimated_tokens"] for section in sections
            ),
            "tools": list(self.budget.tools),
            "sections": sections,
        }
