"""Conservative storage keys for Discord conversational memory.

Discord channel IDs identify the actual audience boundary (including threads
and DMs). A user's identity alone cannot authorize cross-channel recall.
Legacy unscoped records are deliberately excluded from scoped retrieval.
"""
from __future__ import annotations

import json
from typing import Any, Mapping


PREFIX = "discord-memory:v1:"


def requires_channel_scope(payload: Mapping[str, Any]) -> bool:
    """Distinguish Discord-like requests from legacy channel-less inputs."""
    return any(payload.get(field) is not None for field in (
        "channel_id", "guild_id", "message_id", "thread_id",
    )) or payload.get("discord_origin") is True


def channel_memory_key(channel_id: str | None, user_id: str | None) -> str | None:
    """Return an unambiguous key, or no key if either identity is missing."""
    if not isinstance(channel_id, str) or not channel_id.strip():
        return None
    if not isinstance(user_id, str) or not user_id.strip():
        return None
    return PREFIX + json.dumps([channel_id, user_id], separators=(",", ":"))
