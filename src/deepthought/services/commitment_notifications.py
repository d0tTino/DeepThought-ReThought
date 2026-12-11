"""Conservative one-shot notifications for explicitly watched DM jobs.

A claim is committed before attempting the external send. A crash between
claim and acknowledgment is intentionally not retried: delivery may have
succeeded. This is at-most-one application send attempt, not exactly-once
Discord delivery.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .commitment_execution import result_review
from .memory_scope import channel_memory_key

COOLDOWN_SECONDS = 60.0
MAX_AGE_SECONDS = 86400.0
NOTIFICATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS commitment_notifications (
    scope TEXT NOT NULL,
    task_id TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    recipient_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('waiting','attempted','sent','uncertain','suppressed')),
    claimed_at REAL,
    discord_message_id TEXT,
    PRIMARY KEY(scope, task_id)
);
CREATE INDEX IF NOT EXISTS idx_commitment_notifications_waiting
ON commitment_notifications(state, channel_id);
"""


@dataclass(frozen=True)
class Notification:
    scope: str
    task_id: str
    channel_id: str
    recipient_id: str
    content: str


def verified_private_channel(channel: object, channel_id: str | None, recipient_id: str | None) -> bool:
    """Verify the actual one-to-one DM destination, not just a guild-less message."""
    return bool(
        channel_id and recipient_id
        and str(getattr(channel, "id", None)) == channel_id
        and str(getattr(channel, "type", None)) == "private"
        and str(getattr(getattr(channel, "recipient", None), "id", None)) == recipient_id
        and callable(getattr(channel, "send", None))
    )


def register_notification(db: sqlite3.Connection, scope: str, task_id: str,
                          channel_id: str, recipient_id: str) -> None:
    if channel_memory_key(channel_id, recipient_id) != scope:
        raise ValueError("Notification destination does not match scope")
    db.execute(
        "INSERT INTO commitment_notifications(scope,task_id,channel_id,recipient_id,state) "
        "VALUES(?,?,?,?,'waiting')", (scope, task_id, channel_id, recipient_id)
    )


def suppress_notification(db: sqlite3.Connection, scope: str, task_id: str) -> str:
    changed = db.execute(
        "UPDATE commitment_notifications SET state='suppressed' "
        "WHERE scope=? AND task_id=? AND state='waiting'", (scope, task_id)
    ).rowcount
    if changed:
        return "Notification disabled for this job."
    state = notification_state(db, scope, task_id)
    if state == "attempted":
        return "A delivery attempt is already claimed and may be in progress; it will not be retried."
    return f"Notification state: {state or 'not requested'}; no change made."


def notification_state(db: sqlite3.Connection, scope: str, task_id: str) -> str | None:
    row = db.execute(
        "SELECT state FROM commitment_notifications WHERE scope=? AND task_id=?", (scope, task_id)
    ).fetchone()
    return row[0] if row else None


def claim_notification(db: sqlite3.Connection, now: float) -> Notification | None:
    """Caller owns an immediate transaction; select one eligible terminal outcome."""
    db.execute(
        "UPDATE commitment_notifications SET state='suppressed' WHERE state='waiting' AND "
        "EXISTS (SELECT 1 FROM commitments c WHERE c.scope=commitment_notifications.scope "
        "AND c.task_id=commitment_notifications.task_id AND c.status!='open')"
    )
    db.execute(
        "UPDATE commitment_notifications SET state='suppressed' WHERE state='waiting' AND "
        "EXISTS (SELECT 1 FROM commitment_jobs j WHERE j.scope=commitment_notifications.scope "
        "AND j.task_id=commitment_notifications.task_id AND j.state IN ('verified','failed','cancelled') "
        "AND NOT EXISTS (SELECT 1 FROM commitment_job_events e WHERE e.scope=j.scope AND e.task_id=j.task_id "
        "AND e.event IN ('verified','failed') AND e.occurred_at>=?))", (now - MAX_AGE_SECONDS,)
    )
    row = db.execute(
        "SELECT n.scope,n.task_id,n.channel_id,n.recipient_id,j.state "
        "FROM commitment_notifications n JOIN commitment_jobs j "
        "ON n.scope=j.scope AND n.task_id=j.task_id JOIN commitments c "
        "ON n.scope=c.scope AND n.task_id=c.task_id "
        "WHERE n.state='waiting' AND j.state IN ('verified','failed') AND c.status='open' "
        "AND NOT EXISTS (SELECT 1 FROM commitment_notifications recent "
        "WHERE recent.channel_id=n.channel_id AND recent.claimed_at>?) "
        "ORDER BY j.next_attempt_at,length(j.authorization_id),j.authorization_id LIMIT 1",
        (now - COOLDOWN_SECONDS,),
    ).fetchone()
    if not row:
        return None
    scope, task_id, channel_id, recipient_id, outcome = row
    if channel_memory_key(channel_id, recipient_id) != scope:
        suppress_notification(db, scope, task_id)
        return None
    if outcome == "verified":
        header, _items = result_review(db, scope, task_id)
        if not header.startswith("Verified report from plan "):
            suppress_notification(db, scope, task_id)
            return None
        content = f"Commitment {task_id}: review finished and verified. Use commitment: result {task_id} to view it."
    else:
        content = f"Commitment {task_id}: review failed after the allowed attempts. Use commitment: history {task_id}."
    db.execute(
        "UPDATE commitment_notifications SET state='attempted',claimed_at=? WHERE scope=? AND task_id=? AND state='waiting'",
        (now, scope, task_id),
    )
    return Notification(scope, task_id, channel_id, recipient_id, content)


def finish_notification(db: sqlite3.Connection, notice: Notification, message_id: str | None) -> None:
    db.execute(
        "UPDATE commitment_notifications SET state=?,discord_message_id=? "
        "WHERE scope=? AND task_id=? AND state='attempted'",
        ("sent" if message_id else "uncertain", message_id, notice.scope, notice.task_id),
    )
