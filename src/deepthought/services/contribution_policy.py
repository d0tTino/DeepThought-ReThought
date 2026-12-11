"""Explicit, conservative contribution decisions after candidate ranking."""
from __future__ import annotations

import math
import re
from typing import Any, Mapping


def explicit_silence_request(text: str) -> bool:
    """Recognize standalone boundaries without matching quoted discussion."""
    normalized = re.sub(r"^(?:<@!?\d+>\s*)+", "", text.strip().casefold())
    return bool(re.fullmatch(
        r"(?:please\s+)?(?:stop replying|stop responding|leave me alone|"
        r"do not respond|don't respond|no need to reply|no need to respond)"
        r"(?:\s+(?:to me|to this|please|for now))?[.! ]*", normalized
    ))


def abstention_reason(
    hints: Mapping[str, Any] | None, *, eligible: bool,
    score: float, unsupported_evidence: float = 0.0,
) -> str | None:
    """Return an abstention reason, or None for normal response selection.

    The score is the existing selector's heuristic ranking, not a calibrated
    probability of truth. Ambient participation deliberately requires more.
    """
    intent = (hints or {}).get("conversation_intent")
    if not isinstance(intent, dict):
        return None
    if intent.get("explicit_silence") is True:
        return "explicit_boundary"
    if intent.get("model_unavailable") is True and intent.get("participation_reason") not in (
        "addressed", "direct_message", "active_followup"
    ):
        return "model_unavailable"
    if intent.get("participation_reason") != "opt_in_open_question":
        return None
    if not eligible:
        return "no_eligible_contribution"
    if unsupported_evidence > 0:
        return "unsupported_evidence"
    if not math.isfinite(score) or score < 0.75:
        return "insufficient_contribution_score"
    return None
