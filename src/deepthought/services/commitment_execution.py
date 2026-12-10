"""Versioned, allowlisted commitment execution. No arbitrary code or I/O tools."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

TOOL = "review"
TOOL_VERSION = "commitment-review:v1"
EXECUTION_SCHEMA = """
CREATE TABLE IF NOT EXISTS commitment_executions (
    scope TEXT NOT NULL,
    task_id TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    tool TEXT NOT NULL CHECK(tool='review'),
    tool_version TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('planned','verified')),
    run_id TEXT,
    evidence_json TEXT,
    evidence_sha256 TEXT,
    PRIMARY KEY(scope, task_id),
    UNIQUE(scope, plan_id)
);
"""


def _canonical(data: Any) -> str:
    return json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _digest(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _report(snapshot: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "open_count": len(snapshot),
        "items": [{"id": row["id"], "title": row["title"]} for row in snapshot],
    }


def _verify(raw: str, digest: str, *, task_id: str, plan_id: str, run_id: str) -> dict | None:
    """Check a stored result against its bounded input snapshot and identity."""
    if _digest(raw) != digest:
        return None
    try:
        evidence = json.loads(raw)
        if not isinstance(evidence, dict) or any(
            evidence.get(key) != value for key, value in {
                "tool_version": TOOL_VERSION, "task_id": task_id,
                "plan_id": plan_id, "run_id": run_id,
            }.items()
        ):
            return None
        snapshot = evidence["snapshot"]
        if not isinstance(snapshot, list) or len(snapshot) > 10:
            return None
        ids = set()
        for item in snapshot:
            if (not isinstance(item, dict) or set(item) != {"id", "title"}
                    or not isinstance(item["id"], str) or not item["id"].isdigit()
                    or item["id"] in ids or not isinstance(item["title"], str)
                    or not 1 <= len(item["title"]) <= 120):
                return None
            ids.add(item["id"])
        if evidence.get("report") != _report(snapshot):
            return None
        return evidence["report"]
    except (KeyError, TypeError, ValueError):
        return None


def plan_review(db: sqlite3.Connection, scope: str, task_id: str, plan_id: str) -> str:
    existing = db.execute(
        "SELECT plan_id, state FROM commitment_executions WHERE scope=? AND task_id=?",
        (scope, task_id),
    ).fetchone()
    if existing:
        return f"Plan {existing[0]} already exists for commitment {task_id} ({existing[1]})."
    db.execute(
        "INSERT INTO commitment_executions(scope, task_id, plan_id, tool, tool_version, state) "
        "VALUES (?, ?, ?, ?, ?, 'planned')",
        (scope, task_id, plan_id, TOOL, TOOL_VERSION),
    )
    return (
        f"Plan {plan_id} for commitment {task_id}: review your own open commitments in this channel. "
        "Read-only report; no external actions. "
        f"To authorize execution: commitment: run {task_id} {plan_id}"
    )


def run_review(db: sqlite3.Connection, scope: str, task_id: str, plan_id: str, run_id: str) -> str:
    row = db.execute(
        "SELECT plan_id, tool_version, state FROM commitment_executions WHERE scope=? AND task_id=?",
        (scope, task_id),
    ).fetchone()
    if not row or row[0] != plan_id:
        return "No matching plan belongs to this commitment."
    if row[1] != TOOL_VERSION:
        return "Plan tool version is unavailable; no work executed."
    if (len(run_id), run_id) <= (len(plan_id), plan_id):
        return "Authorization predates the plan; no work executed."
    if row[2] == "verified":
        return f"Plan {plan_id} already executed; use commitment: result {task_id}."
    rows = db.execute(
        "SELECT task_id, title FROM commitments WHERE scope=? AND status='open' "
        "ORDER BY length(task_id), task_id LIMIT 11", (scope,),
    ).fetchall()
    snapshot = [{"id": task, "title": title} for task, title in rows]
    evidence = {
        "tool_version": TOOL_VERSION, "task_id": task_id, "plan_id": plan_id,
        "run_id": run_id, "snapshot": snapshot, "report": _report(snapshot),
    }
    raw = _canonical(evidence)
    digest = _digest(raw)
    report = _verify(raw, digest, task_id=task_id, plan_id=plan_id, run_id=run_id)
    if report is None:
        raise ValueError("Execution evidence failed verification")
    changed = db.execute(
        "UPDATE commitment_executions SET state='verified', run_id=?, evidence_json=?, "
        "evidence_sha256=? WHERE scope=? AND task_id=? AND plan_id=? AND state='planned'",
        (run_id, raw, digest, scope, task_id, plan_id),
    ).rowcount
    if changed != 1:
        raise RuntimeError("Plan state changed unexpectedly")
    return (
        f"Plan {plan_id} executed and verified: {report['open_count']} open commitments. "
        f"Use commitment: result {task_id} to see the saved report. "
        "The parent commitment remains open until you mark it done."
    )


def result_review(db: sqlite3.Connection, scope: str, task_id: str) -> tuple[str, list[dict[str, str]]]:
    row = db.execute(
        "SELECT plan_id, state, run_id, evidence_json, evidence_sha256 "
        "FROM commitment_executions WHERE scope=? AND task_id=?",
        (scope, task_id),
    ).fetchone()
    if not row:
        return "No execution plan exists for this commitment.", []
    plan_id, state, run_id, raw, digest = row
    if state != "verified":
        return f"Plan {plan_id} is awaiting authorization; no result exists.", []
    if not isinstance(raw, str) or not isinstance(digest, str) or not isinstance(run_id, str):
        return "Stored evidence is incomplete; verification failed.", []
    report = _verify(raw, digest, task_id=task_id, plan_id=plan_id, run_id=run_id)
    if report is None:
        return "Stored evidence failed verification; result withheld.", []
    return f"Verified report from plan {plan_id} ({report['open_count']} open at execution):", report["items"]
