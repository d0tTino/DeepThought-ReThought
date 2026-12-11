"""Conservative candidate-sampling budget for conversational generation.

This is not a classifier of reasoning difficulty or a token-budget control.
Only unambiguous, context-free Discord social turns may use fewer candidates.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


_SIMPLE = re.compile(r"(?:hi|hey|hello|good morning|good evening|thanks|thank you|thanks so much|thank you so much|ty|okay|ok|got it)[.! ]*", re.I)


@dataclass(frozen=True)
class Budget:
    candidates: int
    reason: str


def choose(*, enabled: bool, configured: int, text: str,
           social: dict[str, Any], confidence: dict[str, Any],
           facts: list[str], evidence: list[dict],
           multimodal: dict[str, Any], recent_summary: str | None,
           channel_id: str | None, author_id: str | None,
           conversation_window: object = None) -> Budget:
    full = Budget(max(1, configured), "configured")
    if not enabled or configured <= 1:
        return full
    if not channel_id or not author_id or confidence.get("qos_profile") != "fast_chat":
        return full
    intent = social.get("conversation_intent")
    if not isinstance(intent, dict) or intent.get("participation_reason") not in ("addressed", "direct_message"):
        return full
    if intent.get("mode") not in ("conversation", "acknowledgment") or intent.get("explicit_silence") is True:
        return full
    if social.get("discord_preference") == "detailed" or social.get("preference_command_status"):
        return full
    if evidence or recent_summary:
        return full
    # Core always emits current-turn and channel bookkeeping. They are not
    # recalled knowledge. Allow only exact strings derived from this request.
    allowed_facts = {
        f"[recent_episodic_turns] user: {' '.join(text.split())}",
        f"[channel_thread_continuity] channel focus: channel:{channel_id}",
        f"[channel_thread_continuity] thread focus: thread:{channel_id}",
        f"[channel_thread_continuity] active participants: {author_id}",
    }
    if any(fact not in allowed_facts for fact in facts):
        return full
    if conversation_window is not None:
        if not isinstance(conversation_window, list) or len(conversation_window) > 1:
            return full
        if conversation_window and (
            not isinstance(conversation_window[0], dict)
            or conversation_window[0].get("role") != "user"
            or not isinstance(conversation_window[0].get("text"), str)
            or conversation_window[0]["text"].strip() != text.strip()
        ):
            return full
    # Require the assembler's affirmative text-only marker, not merely a
    # missing image field or a profile name supplied by a legacy producer.
    if confidence.get("requested_providers") != ["memory"]:
        return full
    if (multimodal.get("attachments") or multimodal.get("notes") or multimodal.get("evidence")
            or multimodal.get("by_modality")):
        return full
    visual = multimodal.get("confidence")
    fallback = multimodal.get("fallback")
    if not isinstance(visual, dict) or visual.get("low_confidence") is not False:
        return full
    if not isinstance(fallback, dict) or fallback.get("ask_clarifying_question") is not False:
        return full
    text = re.sub(r"^(?:<@!?\d+>\s*)+", "", text.strip())
    if not _SIMPLE.fullmatch(text):
        return full
    return Budget(1, "standalone_social_turn")
