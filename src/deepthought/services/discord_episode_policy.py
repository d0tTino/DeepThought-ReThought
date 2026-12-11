"""Operator-controlled scoped episode retention and read-only DM inspection."""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path

from .memory_scope import channel_memory_key

# Prune only the scope being written; the newest 256 are the recall budget.
# Retention is opt-in because changing it is destructive for old episodes.
MIN_LIMIT = 256
MAX_LIMIT = 100000
PRUNE_SQL = """
DELETE FROM discord_memory_episodes
WHERE scope=? AND input_id IN (
    SELECT input_id FROM discord_memory_episodes WHERE scope=?
    ORDER BY observed_at DESC, input_id DESC LIMIT -1 OFFSET ?
)
"""


def retention_limit(raw: str) -> int:
    if raw.strip() in ("", "0"):
        return 0
    if not re.fullmatch(r"[0-9]{1,6}", raw.strip()):
        raise ValueError("DISCORD_EPISODE_LIMIT must be 0 or an integer from 256 to 100000")
    value = int(raw)
    if not MIN_LIMIT <= value <= MAX_LIMIT:
        raise ValueError("DISCORD_EPISODE_LIMIT must be 0 or an integer from 256 to 100000")
    return value


def command(text: str) -> str | None:
    stripped = re.sub(r"^(?:<@!?\d+>\s*)+", "", text.strip())
    if not re.match(r"memory\s*:", stripped, re.I):
        return None
    match = re.fullmatch(r"memory\s*:\s*(status|recent|durable|reset|confirm-reset [1-9][0-9]{0,19})", stripped, re.I)
    return match[1].lower() if match else "help"


def _literal(value: object, limit: int) -> str:
    text = str(value)[:limit]
    text = "".join(c if unicodedata.category(c) not in ("Cc", "Cf", "Cs") else " " for c in text)
    return re.sub(r"([\\*_~\x60|<>[\]()])", r"\\\1", text.replace("@", "@\u200b"))


class EpisodeInspector:
    """Read the actual configured episode DB, never create one or mutate it."""
    def __init__(self, path: str | Path | None):
        self.path = Path(path).resolve() if path else None

    def inspect(self, *, channel_id: str | None, author_id: str | None, action: str,
                private_dm: bool, participation_reason: str) -> str:
        scope = channel_memory_key(channel_id, author_id)
        if not scope or not private_dm or participation_reason not in ("addressed", "direct_message"):
            return "Memory inspection requires a verified one-to-one DM."
        if action not in ("status", "recent", "durable"):
            return "Use memory: status, memory: recent or memory: durable to inspect text memory in this DM."
        if self.path is None or not self.path.is_file():
            return "Text-memory inspection is unavailable; no shared episode database is configured or accessible."
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=3)) as conn:
                conn.execute("PRAGMA query_only=ON")
                conn.execute("BEGIN")
                if action == "durable":
                    exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='discord_durable_reports'").fetchone()
                    if not exists:
                        return "No durable report store is available in this database."
                    total = conn.execute("SELECT COUNT(*) FROM discord_durable_reports WHERE scope=?", (scope,)).fetchone()[0]
                    rows = conn.execute(
                        "SELECT observed_at,text FROM discord_durable_reports WHERE scope=? "
                        "ORDER BY observed_at DESC,predicate,category,value_key LIMIT 5", (scope,),
                    ).fetchall()
                    lines = [f"Stored durable reports in this DM: {total}. Showing up to five; not independently verified or necessarily enabled for recall."]
                    for timestamp, text in rows:
                        line = f"- {_literal(timestamp, 35)}: {_literal(text, 180)}"
                        if len("\n".join([*lines,line]).encode("utf-16-le")) // 2 > 1800:
                            break
                        lines.append(line)
                    return "\n".join(lines)
                count, oldest, latest = conn.execute(
                    "SELECT COUNT(*),MIN(observed_at),MAX(observed_at) FROM discord_memory_episodes WHERE scope=?",
                    (scope,),
                ).fetchone()
                if not count:
                    return "No saved text episodes found for you in this DM. Other stores are not inspected."
                summary = (f"Saved text episodes in this DM: {count}. Recall examines at most the newest 256.\n"
                           f"Oldest: {_literal(oldest, 35)}; newest: {_literal(latest, 35)}.")
                if action == "status":
                    return summary + "\nThis is not an inventory of other memory stores or logs."
                rows = conn.execute(
                    "SELECT observed_at,text FROM discord_memory_episodes WHERE scope=? "
                    "ORDER BY observed_at DESC,input_id DESC LIMIT 5", (scope,),
                ).fetchall()
                lines = [summary, "Recent saved text (up to five excerpts; user statements, not verified facts):"]
                for timestamp, text in rows:
                    line = f"- {_literal(timestamp, 35)}: {_literal(text, 100)}"
                    if len(str(text)) > 100:
                        line += "…"
                    if len("\n".join([*lines, line]).encode("utf-16-le")) // 2 > 1800:
                        break
                    lines.append(line)
                return "\n".join(lines)
        except (sqlite3.Error, OSError, ValueError):
            return "Text-memory inspection is unavailable; the configured episode store could not be read."
