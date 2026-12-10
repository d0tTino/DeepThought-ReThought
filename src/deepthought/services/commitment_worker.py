"""Transactional worker for explicitly authorized, local read-only commitment plans.

All work and final state changes share one SQLite write transaction. Do not
add external I/O to this worker: external effects require a different
recovery protocol with idempotency keys and reconciliation.
"""
from __future__ import annotations

import sqlite3
import time

from .commitment_execution import TOOL_VERSION, run_review

MAX_ATTEMPTS = 3
RETRY_DELAYS = (2.0, 10.0)
QUEUE_SCHEMA = """
CREATE TABLE IF NOT EXISTS commitment_jobs (
    scope TEXT NOT NULL,
    task_id TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    authorization_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('queued','verified','failed','cancelled')),
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL,
    PRIMARY KEY(scope, task_id),
    UNIQUE(scope, authorization_id)
);
CREATE INDEX IF NOT EXISTS idx_commitment_jobs_due
ON commitment_jobs(state, next_attempt_at, authorization_id);
CREATE TABLE IF NOT EXISTS commitment_job_events (
    id INTEGER PRIMARY KEY,
    scope TEXT NOT NULL,
    task_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    event TEXT NOT NULL,
    occurred_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_commitment_job_events_scope
ON commitment_job_events(scope, task_id, id);
"""


def _event(db: sqlite3.Connection, scope: str, task_id: str, attempt: int,
           event: str, now: float) -> None:
    db.execute(
        "INSERT INTO commitment_job_events(scope,task_id,attempt,event,occurred_at) VALUES(?,?,?,?,?)",
        (scope, task_id, attempt, event, now),
    )


def queue_review(db: sqlite3.Connection, scope: str, task_id: str,
                 plan_id: str, authorization_id: str, now: float) -> str:
    plan = db.execute(
        "SELECT plan_id,tool_version,state FROM commitment_executions WHERE scope=? AND task_id=?",
        (scope, task_id),
    ).fetchone()
    if not plan or plan[0] != plan_id:
        return "No matching plan belongs to this commitment."
    if plan[1] != TOOL_VERSION:
        return "Plan tool version is unavailable; no work queued."
    if (len(authorization_id), authorization_id) <= (len(plan_id), plan_id):
        return "Authorization predates the plan; no work queued."
    if plan[2] == "verified":
        return f"Plan {plan_id} already executed; use commitment: result {task_id}."
    existing = db.execute(
        "SELECT state FROM commitment_jobs WHERE scope=? AND task_id=?", (scope, task_id)
    ).fetchone()
    if existing:
        return f"Plan {plan_id} already has a {existing[0]} worker job."
    db.execute(
        "INSERT INTO commitment_jobs(scope,task_id,plan_id,authorization_id,state,next_attempt_at) "
        "VALUES(?,?,?,?,'queued',?)", (scope, task_id, plan_id, authorization_id, now)
    )
    _event(db, scope, task_id, 0, "authorized", now)
    return f"Plan {plan_id} authorized and queued. No work completed yet. Check commitment: history {task_id}."


def job_state(db: sqlite3.Connection, scope: str, task_id: str) -> str | None:
    row = db.execute(
        "SELECT state FROM commitment_jobs WHERE scope=? AND task_id=?", (scope, task_id)
    ).fetchone()
    return row[0] if row else None


def cancel_job(db: sqlite3.Connection, scope: str, task_id: str, now: float) -> None:
    row = db.execute(
        "SELECT attempts FROM commitment_jobs WHERE scope=? AND task_id=? AND state='queued'",
        (scope, task_id),
    ).fetchone()
    if row:
        db.execute(
            "UPDATE commitment_jobs SET state='cancelled' WHERE scope=? AND task_id=? AND state='queued'",
            (scope, task_id),
        )
        _event(db, scope, task_id, row[0], "cancelled", now)


def process_due_job(db: sqlite3.Connection, now: float) -> bool:
    """Process at most one job; caller owns BEGIN IMMEDIATE and commit/rollback."""
    row = db.execute(
        "SELECT scope,task_id,plan_id,authorization_id,attempts FROM commitment_jobs "
        "WHERE state='queued' AND next_attempt_at<=? "
        "ORDER BY next_attempt_at,length(authorization_id),authorization_id LIMIT 1", (now,)
    ).fetchone()
    if not row:
        return False
    scope, task_id, plan_id, auth_id, attempts = row
    parent = db.execute(
        "SELECT status FROM commitments WHERE scope=? AND task_id=?", (scope, task_id)
    ).fetchone()
    if not parent or parent[0] != "open":
        cancel_job(db, scope, task_id, now)
        return True
    attempt = attempts + 1
    _event(db, scope, task_id, attempt, "attempt_started", now)
    db.execute("SAVEPOINT tool_execution")
    try:
        run_review(db, scope, task_id, plan_id, auth_id)
        result = db.execute(
            "SELECT state,run_id,plan_id FROM commitment_executions WHERE scope=? AND task_id=?",
            (scope, task_id),
        ).fetchone()
        if result != ("verified", auth_id, plan_id):
            raise ValueError("No verified result for the authorized plan")
    except Exception:
        db.execute("ROLLBACK TO tool_execution")
        db.execute("RELEASE tool_execution")
        terminal = attempt >= MAX_ATTEMPTS
        state = "failed" if terminal else "queued"
        next_at = now if terminal else now + RETRY_DELAYS[attempt - 1]
        db.execute(
            "UPDATE commitment_jobs SET state=?,attempts=?,next_attempt_at=? WHERE scope=? AND task_id=?",
            (state, attempt, next_at, scope, task_id),
        )
        _event(db, scope, task_id, attempt, "failed" if terminal else "retry_scheduled", now)
        return True
    db.execute("RELEASE tool_execution")
    db.execute(
        "UPDATE commitment_jobs SET state='verified',attempts=? WHERE scope=? AND task_id=?",
        (attempt, scope, task_id),
    )
    _event(db, scope, task_id, attempt, "verified", now)
    return True


def history(db: sqlite3.Connection, scope: str, task_id: str) -> str:
    row = db.execute(
        "SELECT state,attempts FROM commitment_jobs WHERE scope=? AND task_id=?", (scope, task_id)
    ).fetchone()
    if not row:
        return "No queued execution history exists for this commitment."
    events = db.execute(
        "SELECT attempt,event FROM commitment_job_events WHERE scope=? AND task_id=? ORDER BY id",
        (scope, task_id),
    ).fetchall()
    state, attempts = row
    lines = [f"Worker job: {state}. Attempts: {attempts}/{MAX_ATTEMPTS}."]
    lines.extend(f"Attempt {n}: {event.replace('_', ' ')}" for n, event in events)
    if state == "verified":
        lines.append(f"Use commitment: result {task_id} to verify the saved report.")
    return "\n".join(lines)
