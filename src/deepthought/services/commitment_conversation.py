"""Conservative natural-language commitment interface, not a tool dispatcher."""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from dataclasses import dataclass

TTL = 600.0
SCHEMA = """
CREATE TABLE IF NOT EXISTS commitment_conversation_drafts (
    scope TEXT PRIMARY KEY,
    draft_id TEXT NOT NULL,
    title TEXT NOT NULL,
    expires_at REAL NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('pending','confirmed','declined'))
);
"""
ID = r"([1-9][0-9]{0,19})"


@dataclass(frozen=True)
class Route:
    kind: str
    argument: str = ""


def route(text: str) -> Route | None:
    text = re.sub(r"^(?:<@!?\d+>\s*)+", "", text.strip())
    if len(text) > 350 or any(unicodedata.category(c) in ("Cc", "Cf", "Cs") for c in text):
        return None
    normalized = " ".join(text.split())
    lowered = normalized.casefold().rstrip("?.!")
    for pattern, command in (
        (r"(?:please )?(?:show|list) (?:me )?my (?:open )?(?:tasks|commitments)", "list"),
        (r"what (?:are my open tasks|are my commitments|am i working on)", "list"),
        (r"what should i work on next", "opportunities"),
        (r"(?:show|list) (?:me )?my (?:work )?opportunities", "opportunities"),
        (r"(?:what is the status of|show (?:me )?the status of) (?:task|commitment) " + ID, "status"),
        (r"(?:show|give) me (?:the )?(?:result|report) for (?:task|commitment) " + ID, "result"),
        (r"what happened (?:with|to) (?:task|commitment) " + ID, "history"),
        (r"show me (?:the )?(?:proposal|plan) for (?:task|commitment) " + ID, "proposal"),
        (r"show me (?:the )?critique for (?:task|commitment) " + ID, "critique"),
        (r"show me (?:the )?evidence for (?:task|commitment) " + ID, "evidence"),
        (r"show me (?:the )?investigation for (?:task|commitment) " + ID, "investigation"),
        (r"show me (?:the )?followups for (?:task|commitment) " + ID, "followups"),
    ):
        match = re.fullmatch(pattern, lowered)
        if match:
            return Route("read", command + (" " + match[1] if match.groups() else ""))
    match = re.fullmatch(r"(?:please )?(?:add a task to|keep track of this task:|record a task to)\s+(.+)", normalized, re.I)
    if match:
        title = match[1].strip()
        return Route("draft", title) if 1 <= len(title) <= 120 else Route("invalid_title")
    match = re.fullmatch(r"(confirm|discard) (?:task|commitment) " + ID, normalized.casefold())
    if match:
        return Route(match[1], match[2])
    match = re.fullmatch(r"(?:please )?help me plan (?:task|commitment) " + ID, lowered)
    if match:
        return Route("planning_help", match[1])
    return None


def _newer(a: str, b: str) -> bool:
    return (len(a), a) > (len(b), b)


def create_draft(db: sqlite3.Connection, scope: str, draft_id: str, title: str, now: float) -> bool:
    row = db.execute("SELECT draft_id FROM commitment_conversation_drafts WHERE scope=?", (scope,)).fetchone()
    if row and not _newer(draft_id, row[0]):
        return False
    db.execute(
        "INSERT INTO commitment_conversation_drafts VALUES(?,?,?,?,'pending') "
        "ON CONFLICT(scope) DO UPDATE SET draft_id=excluded.draft_id,title=excluded.title,"
        "expires_at=excluded.expires_at,state='pending'",
        (scope, draft_id, title, now + TTL),
    )
    return True


def resolve_draft(db: sqlite3.Connection, scope: str, draft_id: str,
                  command_id: str, now: float, *, confirm: bool) -> tuple[str, str | None]:
    row = db.execute(
        "SELECT title,expires_at,state FROM commitment_conversation_drafts WHERE scope=? AND draft_id=?",
        (scope, draft_id),
    ).fetchone()
    if not row or row[2] != "pending" or now >= row[1] or not _newer(command_id, draft_id):
        return "No matching current task draft. Nothing changed.", None
    if not confirm:
        db.execute("UPDATE commitment_conversation_drafts SET state='declined' WHERE scope=?", (scope,))
        return "Task draft discarded. Nothing was recorded.", None
    return "", row[0]


def consume(db: sqlite3.Connection, scope: str, draft_id: str) -> None:
    changed = db.execute(
        "UPDATE commitment_conversation_drafts SET state='confirmed' "
        "WHERE scope=? AND draft_id=? AND state='pending'", (scope, draft_id)
    ).rowcount
    if changed != 1:
        raise RuntimeError("Task draft no longer current")
