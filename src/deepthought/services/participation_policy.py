"""Deterministic, bounded admission policy for the Discord gateway."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import re

from .contribution_policy import explicit_silence_request
from .conversation_intent import conversation_signals


@dataclass(frozen=True)
class ParticipationDecision:
    respond: bool
    reason: str


class ParticipationPolicy:
    """Admit addressed turns and conservative, opt-in unsolicited questions."""

    def __init__(
        self, *, ambient_channels: frozenset[str] = frozenset(),
        followup_seconds: float = 90.0, ambient_cooldown: float = 120.0,
        max_channels: int = 1024, legacy_all: bool = False,
    ) -> None:
        self.ambient_channels = ambient_channels
        self.followup_seconds = max(0.0, followup_seconds)
        self.ambient_cooldown = max(0.0, ambient_cooldown)
        self.max_channels = max(1, max_channels)
        self.legacy_all = legacy_all
        self._focus: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self._ambient: OrderedDict[str, float] = OrderedDict()

    def _remember(self, mapping: OrderedDict, key: str, value: object) -> None:
        mapping[key] = value
        mapping.move_to_end(key)
        while len(mapping) > self.max_channels:
            mapping.popitem(last=False)

    def record_reply(self, channel_id: str, author_id: str | None, now: float) -> None:
        if author_id:
            self._remember(self._focus, channel_id, (author_id, now))

    def decide(
        self, *, channel_id: str | None, author_id: str | None, text: str,
        now: float, direct_message: bool = False, mentioned: bool = False,
        reply_to_bot: bool = False, reply_to_other: bool = False,
        mentions_other: bool = False, pace: float = 0.0,
        has_attachment: bool = False,
    ) -> ParticipationDecision:
        if not channel_id or not author_id:
            return ParticipationDecision(False, "missing_identity")
        if not text.strip() and not has_attachment:
            return ParticipationDecision(False, "empty")
        focus = self._focus.get(channel_id)
        if focus and (focus[0] != author_id or now - focus[1] > self.followup_seconds):
            self._focus.pop(channel_id, None)
            focus = None
        if explicit_silence_request(text) and (mentioned or reply_to_bot or direct_message or focus):
            self._focus.pop(channel_id, None)
            return ParticipationDecision(False, "explicit_boundary")
        if self.legacy_all:
            return ParticipationDecision(True, "legacy_all")
        if mentioned or reply_to_bot:
            return ParticipationDecision(True, "addressed")
        if direct_message:
            return ParticipationDecision(True, "direct_message")
        if reply_to_other or mentions_other:
            self._focus.pop(channel_id, None)
            return ParticipationDecision(False, "addressed_elsewhere")
        if focus:
            if conversation_signals(text)["mode"] == "acknowledgment":
                self._focus.pop(channel_id, None)
                return ParticipationDecision(False, "conversation_closed")
            return ParticipationDecision(True, "active_followup")
        if channel_id in self.ambient_channels and pace <= 8:
            last = self._ambient.get(channel_id)
            open_question = bool(re.match(
                r"^\s*(?:does anyone|can anyone|anyone know|any ideas|"
                r"could someone|can someone|does somebody|who knows)\b",
                text, re.IGNORECASE,
            )) and "?" in text
            if open_question and (last is None or now - last >= self.ambient_cooldown):
                self._remember(self._ambient, channel_id, now)
                return ParticipationDecision(True, "opt_in_open_question")
        return ParticipationDecision(False, "observe")
