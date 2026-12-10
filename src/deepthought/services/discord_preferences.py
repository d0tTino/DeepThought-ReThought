"""Explicit, scoped Discord preferences and conservative response ratings."""
from __future__ import annotations

import re
from typing import Any, Mapping

from .memory_scope import channel_memory_key

STYLES = frozenset({"concise", "detailed", "balanced", "reset"})
STYLE_GUIDANCE = {
    "concise": "Prefer brief, direct answers unless the current request needs detail.",
    "detailed": "Prefer useful explanations and context without unnecessary repetition.",
    "balanced": "Use a balanced level of detail appropriate to the current request.",
    "reset": "No saved style preference; use the current request and ordinary defaults.",
}

PREFERENCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS discord_response_preferences (
    scope TEXT PRIMARY KEY,
    style TEXT NOT NULL CHECK(style IN ('concise','detailed','balanced','reset')),
    message_version TEXT NOT NULL
)
"""
PREFERENCE_UPSERT = """
INSERT INTO discord_response_preferences(scope, style, message_version)
VALUES (?, ?, ?)
ON CONFLICT(scope) DO UPDATE SET style=excluded.style,
    message_version=excluded.message_version
WHERE excluded.message_version > discord_response_preferences.message_version
"""
RATING_SCHEMA = """
CREATE TABLE IF NOT EXISTS discord_response_ratings (
    scope TEXT NOT NULL,
    response_id TEXT NOT NULL,
    rating TEXT NOT NULL CHECK(rating IN ('positive','negative')),
    PRIMARY KEY(scope, response_id)
)
"""
RATING_INSERT = """
INSERT OR IGNORE INTO discord_response_ratings(scope, response_id, rating)
VALUES (?, ?, ?)
"""


def preference_command(text: str) -> str | None:
    text = re.sub(r"^(?:<@!?\d+>\s*)+", "", text.strip().casefold())
    match = re.fullmatch(r"preference:\s*(concise|detailed|balanced|reset)", text)
    return match.group(1) if match else None


def preference_write(payload: Mapping[str, Any]) -> tuple[str, str, str] | None:
    """Only explicitly addressed commands can change scoped state."""
    if payload.get("participation_reason") not in ("addressed", "direct_message"):
        return None
    scope = channel_memory_key(payload.get("channel_id"), payload.get("author_id"))
    style = preference_command(str(payload.get("user_input", "")))
    message_id = payload.get("message_id")
    if not scope or style is None or not isinstance(message_id, str):
        return None
    if not re.fullmatch(r"[0-9]{1,20}", message_id) or int(message_id) <= 0:
        return None
    # Discord snowflakes sort chronologically; fixed width enables SQL ordering.
    return scope, style, message_id.zfill(20)


def rating_for_emoji(emoji: str) -> str | None:
    if emoji in {"👍", "👎"}:
        return "positive" if emoji == "👍" else "negative"
    return None


def rating_scope(metadata: Mapping[str, Any], actor_id: str | None) -> str | None:
    if metadata.get("delivery_verified") is not True:
        return None
    if actor_id != metadata.get("recipient_id"):
        return None
    return channel_memory_key(metadata.get("channel_id"), actor_id)
