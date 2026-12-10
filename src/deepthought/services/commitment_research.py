"""Explicitly authorized public repository evidence, never arbitrary URL fetching."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS commitment_research (
    scope TEXT NOT NULL,
    task_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    repository TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('pending','ready','failed','obsolete')),
    evidence_json TEXT,
    evidence_sha256 TEXT,
    PRIMARY KEY(scope, task_id)
);
"""
_REPOSITORY = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9_.-]{1,100}"


@dataclass(frozen=True)
class ResearchRequest:
    scope: str
    task_id: str
    request_id: str
    repository: str

    @property
    def url(self) -> str:
        return source_url(self.repository)


def valid_repository(value: str) -> bool:
    return bool(re.fullmatch(_REPOSITORY, value) and value.split("/")[1] not in (".", ".."))


def source_url(repository: str) -> str:
    if not valid_repository(repository):
        raise ValueError("Invalid repository name")
    return "https://api.github.com/repos/" + repository


def parse_command(text: str) -> tuple[str, str] | None:
    text = re.sub(r"^(?:<@!?\d+>\s*)+", "", text.strip())
    match = re.fullmatch(r"commitment:\s*research\s+([1-9][0-9]{0,19})\s+(" + _REPOSITORY + r")", text, re.I)
    if not match or not valid_repository(match.group(2)):
        return None
    return match.group(1), match.group(2).lower()


def _canonical(value: dict) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _text(value: object, max_length: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Invalid source text")
    # Only literal text; no control characters, bidi overrides or mentions.
    import unicodedata
    return "".join(c for c in value if unicodedata.category(c) not in ("Cc", "Cf", "Cs"))[:max_length]


def _date(value: object) -> str:
    if not isinstance(value, str) or len(value) > 35:
        raise ValueError("Invalid source timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Source timestamp lacks timezone")
    return parsed.astimezone(timezone.utc).isoformat(timespec="seconds")


def extract(request: ResearchRequest, raw: bytes, fetched_at: str) -> dict:
    if len(raw) > 65536:
        raise ValueError("Source response too large")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Invalid source response")
    name = data.get("full_name")
    if not isinstance(name, str) or name.lower() != request.repository:
        raise ValueError("Repository identity mismatch")
    if data.get("private") is not False or data.get("visibility") != "public":
        raise ValueError("Repository not confirmed public")
    branch = _text(data.get("default_branch"), 100)
    if not branch or type(data.get("archived")) is not bool:
        raise ValueError("Incomplete repository metadata")
    license_data = data.get("license")
    if license_data is not None and not isinstance(license_data, dict):
        raise ValueError("Invalid license metadata")
    return {
        "source": request.url,
        "repository": request.repository,
        "fetched_at": _date(fetched_at),
        "pushed_at": _date(data["pushed_at"]) if data.get("pushed_at") else None,
        "default_branch": branch,
        "description": _text(data.get("description"), 240),
        "license": _text(license_data.get("spdx_id"), 60) if license_data else None,
        "archived": data["archived"],
    }


def begin(db: sqlite3.Connection, scope: str, task_id: str, request_id: str,
          repository: str) -> ResearchRequest | None:
    if not valid_repository(repository) or (len(request_id), request_id) <= (len(task_id), task_id):
        return None
    if not db.execute("SELECT 1 FROM commitments WHERE scope=? AND task_id=? AND status='open'",
                      (scope, task_id)).fetchone():
        return None
    old = db.execute("SELECT request_id FROM commitment_research WHERE scope=? AND task_id=?",
                     (scope, task_id)).fetchone()
    if old and (len(old[0]), old[0]) >= (len(request_id), request_id):
        return None
    db.execute(
        "INSERT INTO commitment_research VALUES(?,?,?,?,'pending',NULL,NULL) "
        "ON CONFLICT(scope,task_id) DO UPDATE SET request_id=excluded.request_id,"
        "repository=excluded.repository,state='pending',evidence_json=NULL,evidence_sha256=NULL",
        (scope, task_id, request_id, repository),
    )
    return ResearchRequest(scope, task_id, request_id, repository)


def finish(db: sqlite3.Connection, request: ResearchRequest, raw: bytes | None,
           fetched_at: str) -> bool:
    evidence = None
    if raw is not None:
        try:
            evidence = extract(request, raw, fetched_at)
        except (ValueError, TypeError, KeyError, RecursionError):
            pass
    if not db.execute("SELECT 1 FROM commitments WHERE scope=? AND task_id=? AND status='open'",
                      (request.scope, request.task_id)).fetchone():
        state, evidence = "obsolete", None
    else:
        state = "ready" if evidence else "failed"
    serialized = _canonical(evidence) if evidence else None
    changed = db.execute(
        "UPDATE commitment_research SET state=?,evidence_json=?,evidence_sha256=? "
        "WHERE scope=? AND task_id=? AND request_id=? AND repository=? AND state='pending'",
        (state, serialized, _digest(serialized) if serialized else None,
         request.scope, request.task_id, request.request_id, request.repository),
    ).rowcount
    return changed == 1 and state == "ready"


def load(db: sqlite3.Connection, scope: str, task_id: str) -> dict | None:
    row = db.execute(
        "SELECT repository,evidence_json,evidence_sha256 FROM commitment_research "
        "WHERE scope=? AND task_id=? AND state='ready'", (scope, task_id)
    ).fetchone()
    if not row or not isinstance(row[1], str) or _digest(row[1]) != row[2]:
        return None
    try:
        evidence = json.loads(row[1])
        if not isinstance(evidence, dict) or evidence.get("source") != source_url(row[0]) or evidence.get("repository") != row[0]:
            return None
        return evidence
    except (ValueError, TypeError, RecursionError):
        return None


def render(db: sqlite3.Connection, scope: str, task_id: str) -> str:
    row = db.execute("SELECT state FROM commitment_research WHERE scope=? AND task_id=?",
                     (scope, task_id)).fetchone()
    if not row:
        return "No public repository evidence is recorded for this commitment."
    if row[0] != "ready":
        return f"Repository evidence: {row[0]}. No verified source snapshot is available."
    evidence = load(db, scope, task_id)
    if evidence is None:
        return "Stored repository evidence failed its integrity check."
    def literal(value: object) -> str:
        if value is None:
            return "Not reported"
        return re.sub(r"([\\*_~\x60|<>[\]()])", r"\\\1", str(value).replace("@", "@\u200b"))
    return (
        "Public GitHub repository metadata (source snapshot, not a code review):\n"
        f"Repository: {literal(evidence['repository'])}\n"
        f"Description: {literal(evidence['description'])}\n"
        f"Default branch: {literal(evidence['default_branch'])}\n"
        f"Last push: {literal(evidence['pushed_at'])}\n"
        f"License identifier: {literal(evidence['license'])}\n"
        f"Archived: {evidence['archived']}\n"
        f"Retrieved: {evidence['fetched_at']}\n"
        f"Source: <{evidence['source']}>"
    )
