"""Bounded, evidence-based deliberation over a user's own commitment ledger.

Discovery cannot mutate commitments, create plans, authorize tools, or send
messages. A separate opt-in scheduler persists its latest findings.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

from .commitment_execution import result_review

SCAN_INTERVAL = 900.0
STALE_JOB_SECONDS = 300.0
MAX_PROPOSALS = 3
SCHEMA = """
CREATE TABLE IF NOT EXISTS commitment_discovery_settings (
    scope TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL CHECK(enabled IN (0,1)),
    command_version TEXT NOT NULL,
    next_scan_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_discovery_due
ON commitment_discovery_settings(enabled,next_scan_at,scope);
CREATE TABLE IF NOT EXISTS commitment_discovery_reports (
    scope TEXT PRIMARY KEY,
    scanned_at REAL NOT NULL,
    proposals_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS commitment_discovery_dismissed (
    scope TEXT NOT NULL,
    task_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    PRIMARY KEY(scope,task_id,kind)
);
"""


@dataclass(frozen=True)
class Proposal:
    task_id: str
    kind: str
    priority: int


# Fixed guidance, never generated tool arguments from untrusted ledger titles.
GUIDANCE = {
    "invalid_evidence": ("Saved result fails verification.", "history"),
    "failed": ("Execution exhausted its retry budget.", "history"),
    "stalled": ("A queued job is overdue for its next attempt.", "history"),
    "verified": ("A verified report is available for inspection.", "result"),
    "approval": ("A plan exists but has not been authorized.", "status"),
    "unplanned": ("An open commitment has no execution plan; define its next step.", "status"),
}


def discover(db: sqlite3.Connection, scope: str, now: float) -> list[Proposal]:
    """Rank actual persisted states. Ordinary queued work needs no interruption."""
    rows = db.execute(
        "SELECT c.task_id,e.state,j.state,j.next_attempt_at "
        "FROM commitments c LEFT JOIN commitment_executions e "
        "ON c.scope=e.scope AND c.task_id=e.task_id LEFT JOIN commitment_jobs j "
        "ON c.scope=j.scope AND c.task_id=j.task_id "
        "WHERE c.scope=? AND c.status='open' "
        "ORDER BY length(c.task_id),c.task_id LIMIT 10", (scope,),
    ).fetchall()
    dismissed = set(db.execute(
        "SELECT task_id,kind FROM commitment_discovery_dismissed WHERE scope=?", (scope,)
    ).fetchall())
    proposals = []
    for task_id, execution, job, due_at in rows:
        if job == "failed":
            kind, priority = "failed", 90
        elif job == "queued":
            if due_at is None or due_at > now - STALE_JOB_SECONDS:
                continue
            kind, priority = "stalled", 80
        elif job == "cancelled":
            continue
        elif execution == "verified":
            header, _ = result_review(db, scope, task_id)
            kind, priority = ("verified", 70) if header.startswith(
                "Verified report from plan "
            ) else ("invalid_evidence", 100)
        elif execution == "planned":
            kind, priority = "approval", 50
        elif execution is None:
            kind, priority = "unplanned", 20
        else:
            continue
        if (task_id, kind) not in dismissed:
            proposals.append(Proposal(task_id, kind, priority))
    proposals.sort(key=lambda p: (-p.priority, len(p.task_id), p.task_id))
    return proposals[:MAX_PROPOSALS]


def render(proposals: list[Proposal], *, heading: str = "Current opportunities") -> str:
    if not proposals:
        return f"{heading}: nothing currently warrants a new action."
    lines = [heading + " (proposals only; no execution authorized):"]
    for proposal in proposals:
        explanation, action = GUIDANCE[proposal.kind]
        lines.append(f"Commitment {proposal.task_id}: {explanation} "
                     f"Inspect with commitment: {action} {proposal.task_id}.")
    return "\n".join(lines)


def configure(db: sqlite3.Connection, scope: str, command_id: str, enabled: bool,
              now: float) -> str:
    version = command_id.zfill(20)
    row = db.execute(
        "SELECT command_version FROM commitment_discovery_settings WHERE scope=?", (scope,)
    ).fetchone()
    if row and row[0] >= version:
        return "A newer discovery setting is already recorded."
    db.execute(
        "INSERT INTO commitment_discovery_settings VALUES(?,?,?,?) "
        "ON CONFLICT(scope) DO UPDATE SET enabled=excluded.enabled,"
        "command_version=excluded.command_version,next_scan_at=excluded.next_scan_at",
        (scope, int(enabled), version, now),
    )
    db.execute("DELETE FROM commitment_discovery_reports WHERE scope=?", (scope,))
    return ("Scheduled discovery enabled for this private DM; review findings with commitment: discoveries."
            if enabled else "Scheduled discovery disabled and its cached report cleared.")


def scan_once(db: sqlite3.Connection, now: float) -> bool:
    """One due opted-in scope per iteration; caller owns the transaction."""
    row = db.execute(
        "SELECT scope FROM commitment_discovery_settings WHERE enabled=1 AND next_scan_at<=? "
        "ORDER BY next_scan_at,scope LIMIT 1", (now,)
    ).fetchone()
    if not row:
        return False
    scope = row[0]
    proposals = discover(db, scope, now)
    raw = json.dumps([{"task_id": p.task_id, "kind": p.kind} for p in proposals],
                     separators=(",", ":"))
    db.execute(
        "INSERT INTO commitment_discovery_reports VALUES(?,?,?) ON CONFLICT(scope) "
        "DO UPDATE SET scanned_at=excluded.scanned_at,proposals_json=excluded.proposals_json",
        (scope, now, raw),
    )
    db.execute("UPDATE commitment_discovery_settings SET next_scan_at=? WHERE scope=?",
               (now + SCAN_INTERVAL, scope))
    return True


def saved_report(db: sqlite3.Connection, scope: str, now: float) -> str:
    row = db.execute(
        "SELECT r.scanned_at,r.proposals_json FROM commitment_discovery_reports r "
        "JOIN commitment_discovery_settings s ON r.scope=s.scope "
        "WHERE r.scope=? AND s.enabled=1", (scope,)
    ).fetchone()
    if not row:
        return "No scheduled discovery report is available. Use commitment: opportunities for a current review."
    # Retain only findings still supported by the live ledger. A report is not
    # permission to act and never resurrects a closed or changed commitment.
    try:
        recorded = {(p["task_id"], p["kind"]) for p in json.loads(row[1])}
        stamp = datetime.fromtimestamp(row[0], timezone.utc).isoformat(timespec="seconds")
    except (ValueError, TypeError, KeyError, OverflowError):
        return "Saved discovery report is invalid; use commitment: opportunities."
    current = [p for p in discover(db, scope, now) if (p.task_id, p.kind) in recorded]
    return render(current, heading=f"Scheduled findings from {stamp}, rechecked now")


def dismiss(db: sqlite3.Connection, scope: str, task_id: str, now: float) -> str:
    candidate = next((p for p in discover(db, scope, now) if p.task_id == task_id), None)
    if not candidate:
        return "No current ranked opportunity for that commitment."
    acknowledge(db, scope, task_id, candidate.kind)
    return "Opportunity dismissed for its current state. No commitment or plan changed."


def acknowledge(db: sqlite3.Connection, scope: str, task_id: str, kind: str) -> None:
    db.execute(
        "INSERT OR IGNORE INTO commitment_discovery_dismissed VALUES(?,?,?)",
        (scope, task_id, kind),
    )
