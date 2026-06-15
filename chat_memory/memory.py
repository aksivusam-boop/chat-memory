"""Conversation memory strategies for chat agents.

A long conversation eventually exceeds the context window, so you need a policy
for what to keep. Each strategy implements the same small interface:

* ``add(role, content)`` — append a turn.
* ``messages()`` — the turns to send to the model.
* ``summary()`` — an optional running summary to fold into the system prompt
  (``None`` for strategies that don't summarize).

Keeping ``summary()`` separate from ``messages()`` mirrors the Messages API,
where the system prompt is distinct from the message list.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def to_api(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


def estimate_tokens(text: str) -> int:
    """Cheap approximation (~4 chars/token); good enough for budgeting."""
    return max(1, round(len(text) / 4)) if text else 0


class Memory(Protocol):
    def add(self, role: str, content: str) -> None: ...
    def messages(self) -> list[Message]: ...
    def summary(self) -> str | None: ...


@dataclass
class BufferMemory:
    """Keep the entire conversation verbatim."""

    _messages: list[Message] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self._messages.append(Message(role, content))

    def messages(self) -> list[Message]:
        return list(self._messages)

    def summary(self) -> str | None:
        return None


@dataclass
class WindowMemory:
    """Keep only the most recent ``max_turns`` messages."""

    max_turns: int = 10
    _messages: list[Message] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self._messages.append(Message(role, content))
        if len(self._messages) > self.max_turns:
            self._messages = self._messages[-self.max_turns :]

    def messages(self) -> list[Message]:
        return list(self._messages)

    def summary(self) -> str | None:
        return None


@dataclass
class TokenWindowMemory:
    """Keep the most recent messages that fit within a token budget."""

    max_tokens: int = 1000
    _messages: list[Message] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self._messages.append(Message(role, content))

    def messages(self) -> list[Message]:
        kept: list[Message] = []
        budget = self.max_tokens
        for msg in reversed(self._messages):
            cost = estimate_tokens(msg.content)
            if cost > budget and kept:
                break
            budget -= cost
            kept.append(msg)
        kept.reverse()
        return kept

    def summary(self) -> str | None:
        return None


class Summarizer(Protocol):
    def summarize(self, messages: list[Message], prior: str) -> str: ...


class NaiveSummarizer:
    """Offline summarizer: compress old turns into terse one-liners.

    Replace with a Claude-backed summarizer for production-quality recaps.
    """

    def __init__(self, max_chars: int = 80) -> None:
        self.max_chars = max_chars

    def summarize(self, messages: list[Message], prior: str) -> str:
        lines = [prior] if prior else []
        for m in messages:
            text = re.sub(r"\s+", " ", m.content).strip()
            if len(text) > self.max_chars:
                text = text[: self.max_chars - 1] + "…"
            lines.append(f"- {m.role}: {text}")
        return "\n".join(lines)


@dataclass
class SummaryMemory:
    """Summarize older turns once the buffer exceeds ``keep_recent`` messages.

    The running summary is exposed via :meth:`summary` (intended for the system
    prompt) while :meth:`messages` returns only the recent verbatim turns.
    """

    keep_recent: int = 6
    summarizer: Summarizer = field(default_factory=NaiveSummarizer)
    _summary: str = ""
    _messages: list[Message] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self._messages.append(Message(role, content))
        if len(self._messages) > self.keep_recent:
            overflow = self._messages[: -self.keep_recent]
            self._messages = self._messages[-self.keep_recent :]
            self._summary = self.summarizer.summarize(overflow, self._summary)

    def messages(self) -> list[Message]:
        return list(self._messages)

    def summary(self) -> str | None:
        return self._summary or None
