"""Explicit, private reset of the scoped text-memory stores.

Discord snowflake ordering, not processing time, guards against old event
redelivery. The cutoff is retained without retaining the forgotten text.
"""
from __future__ import annotations

import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from dataclasses import dataclass

from .memory_scope import channel_memory_key

SCHEMA = """
CREATE TABLE IF NOT EXISTS discord_text_memory_resets (
    scope TEXT PRIMARY KEY,
    cutoff TEXT NOT NULL,
    draft_id TEXT,
    expires_at REAL NOT NULL DEFAULT 0
)
"""
INSERT_EPISODE = """
INSERT OR IGNORE INTO discord_memory_episodes(scope,input_id,text,observed_at,salience)
SELECT ?,?,?,?,?
WHERE NOT EXISTS (
    SELECT 1 FROM discord_text_memory_resets WHERE scope=? AND cutoff > '00000000000000000000' AND cutoff >= ?
)
"""
TTL = 600


def version(value: object) -> str:
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]{0,19}", value):
        return value.zfill(20)
    # Unversioned legacy requests may write before a reset but not after it.
    return "0" * 20


@dataclass(frozen=True)
class ResetResult:
    text: str
    cleared: bool = False


class MemoryReset:
    def __init__(self, path: str | Path | None, *, enabled: bool = False):
        self.path = Path(path).resolve() if path else None
        self.enabled = enabled

    def execute(self, *, channel_id: str | None, author_id: str | None,
                message_id: str | None, action: str, private_dm: bool,
                participation_reason: str, now: float | None = None) -> ResetResult:
        scope = channel_memory_key(channel_id, author_id)
        msg_version = version(message_id)
        if (not scope or not private_dm or participation_reason not in ("addressed", "direct_message")
                or msg_version == "0" * 20):
            return ResetResult("Text-memory reset requires a verified private DM and message identity.")
        if not self.enabled or self.path is None or not self.path.is_file():
            return ResetResult("Text-memory reset is disabled or the shared memory database is unavailable.")
        now = time.time() if now is None else now
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=3)) as conn:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    # Require the upgraded core schema; never silently mutate an old DB.
                    for table in ("discord_text_memory_resets", "discord_memory_episodes", "discord_durable_reports"):
                        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                            return ResetResult("Text-memory reset requires the upgraded shared core database.")
                    row = conn.execute(
                        "SELECT cutoff,draft_id,expires_at FROM discord_text_memory_resets WHERE scope=?", (scope,)
                    ).fetchone()
                    cutoff, draft, expires = row or ("0"*20, None, 0)
                    if action == "reset":
                        if msg_version <= cutoff or (draft and msg_version <= draft):
                            return ResetResult("This reset request is not newer than the current request.")
                        conn.execute(
                            "INSERT INTO discord_text_memory_resets VALUES(?,?,?,?) "
                            "ON CONFLICT(scope) DO UPDATE SET draft_id=excluded.draft_id,expires_at=excluded.expires_at",
                            (scope,cutoff,msg_version,now+TTL),
                        )
                        return ResetResult(
                            "This will remove saved text episodes and durable reports for this DM only, "
                            "not Discord messages, other memory stores, commitments, logs or backups. "
                            f"To confirm, send memory: confirm-reset {message_id} within ten minutes. "
                            "Nothing has been removed yet."
                        )
                    match = re.fullmatch(r"confirm-reset ([1-9][0-9]{0,19})", action)
                    if not match or version(match[1]) != draft or now >= expires or msg_version <= draft or msg_version <= cutoff:
                        return ResetResult("No matching current reset request. Nothing changed.")
                    episodes = conn.execute("DELETE FROM discord_memory_episodes WHERE scope=?", (scope,)).rowcount
                    reports = conn.execute("DELETE FROM discord_durable_reports WHERE scope=?", (scope,)).rowcount
                    conn.execute("UPDATE discord_text_memory_resets SET cutoff=?,draft_id=NULL,expires_at=0 WHERE scope=?",
                                 (msg_version,scope))
                    return ResetResult(
                        f"Removed {episodes} saved text episodes and {reports} durable reports in this DM. "
                        "Older or unversioned text events cannot recreate them. "
                        "This does not erase Discord history, other stores, logs, backups or already-running processing.",
                        True,
                    )
        except (sqlite3.Error, OSError, ValueError):
            return ResetResult("Could not verify text-memory reset; no success is claimed.")
