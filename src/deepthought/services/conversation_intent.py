"""Local conversational intent cues, never a psychological profile."""
from __future__ import annotations

import re
from typing import Any, Mapping


def is_discord_request(payload: Mapping[str, Any]) -> bool:
    return payload.get("discord_origin") is True or any(
        payload.get(field) is not None for field in ("guild_id", "message_id", "thread_id")
    )


def conversation_signals(text: str, *, participation_reason: str | None = None) -> dict[str, Any]:
    """Conservative, turn-local guidance. No persistent sentiment/trust scoring."""
    normalized = " ".join(text.casefold().split())
    # Strip a leading Discord mention before evaluating explicit language.
    normalized = re.sub(r"^(?:<@!?\d+>\s*)+", "", normalized)
    if re.search(r"\b(?:just venting|need to vent|not looking for advice|don't want advice|no advice please)\b", normalized):
        mode = "listen"
    elif re.search(r"\b(?:stop replying|leave me alone|don't respond|do not respond)\b", normalized):
        mode = "respect_boundary"
    elif re.search(r"\b(?:what should i|how (?:do|can|should) i|can you|could you|please help|any advice)\b", normalized):
        mode = "help"
    elif re.fullmatch(r"(?:thanks(?: so much)?|thank you(?: so much)?|ty|got it|okay|ok|cool|nice)[.! ]*", normalized):
        mode = "acknowledgment"
    elif "?" in normalized:
        mode = "question"
    else:
        mode = "conversation"
    return {
        "mode": mode,
        "participation_reason": participation_reason or "unknown",
        "basis": "explicit wording and turn-local cues",
    }
