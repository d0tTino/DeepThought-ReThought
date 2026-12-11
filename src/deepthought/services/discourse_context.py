"""Bounded, speaker-attributed transcript for conversational continuity.

The gateway's channel-local window is authoritative for Discord. This is
recent context, not a persistent argument ledger or a verified factual record.
"""
from __future__ import annotations

import json
from typing import Any

MAX_TURNS = 8
MAX_TURN_CHARS = 1900
MAX_TRANSCRIPT_CHARS = 8000


def scoped_window(window: object, channel_id: object) -> list[dict[str, Any]]:
    if not isinstance(channel_id, str) or not channel_id or not isinstance(window, list):
        return []
    result = []
    seen = set()
    for turn in window[-MAX_TURNS:]:
        if not isinstance(turn, dict) or turn.get("channel_id") != channel_id:
            continue
        if turn.get("role") not in ("user", "assistant") or not isinstance(turn.get("text"), str):
            continue
        message_id = turn.get("message_id")
        if isinstance(message_id, str) and message_id:
            if message_id in seen:
                continue
            seen.add(message_id)
        result.append(dict(turn))
    return result


def transcript(window: object, *, user_input: str, author_id: str | None = None,
               channel_id: str | None = None) -> str:
    if not isinstance(window, list):
        return "[]"
    turns = []
    for turn in window[-MAX_TURNS:]:
        if not isinstance(turn, dict):
            continue
        role, text = turn.get("role"), turn.get("text")
        if role not in ("user", "assistant") or not isinstance(text, str) or not text.strip():
            continue
        if channel_id and turn.get("channel_id") not in (None, channel_id):
            continue
        speaker = turn.get("author_id")
        speaker = speaker[:64] if isinstance(speaker, str) else None
        turns.append((role, speaker, text, turn.get("message_id")))
    # The last gateway turn is the current message. Do not repeat it in the
    # transcript; identical words in earlier turns are meaningful and retained.
    if turns and turns[-1][:3] == ("user", author_id, user_input):
        turns.pop()
    result = []
    for role, speaker, text, message_id in reversed(turns):
        entry = {"speaker": "DeepThought" if role == "assistant" else
                 "current_user" if author_id and speaker == author_id else "participant",
                 "author_id": speaker, "text": text[:MAX_TURN_CHARS]}
        if len(text) > MAX_TURN_CHARS:
            entry["truncated"] = True
        if isinstance(message_id, str):
            entry["message_id"] = message_id[:64]
        candidate = json.dumps([entry, *result], ensure_ascii=True)
        if len(candidate) > MAX_TRANSCRIPT_CHARS:
            break
        result.insert(0, entry)
    return json.dumps(result, ensure_ascii=True)
