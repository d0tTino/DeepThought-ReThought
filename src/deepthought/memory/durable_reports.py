"""Bounded, opt-in consolidation of explicit, source-backed personal reports.

Only the latest timestamp per slot survives; at most two distinct values at
that timestamp are needed to represent ambiguity. Raw chat is never summarized
by a model. This is not independent verification or a deletion mechanism.
"""
from __future__ import annotations

import unicodedata

from .scoped_recall import _explicit_report, _timestamp

SCHEMA = """
CREATE TABLE IF NOT EXISTS discord_durable_reports (
    scope TEXT NOT NULL,
    predicate TEXT NOT NULL,
    category TEXT NOT NULL,
    value_key TEXT NOT NULL,
    input_id TEXT NOT NULL,
    text TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    PRIMARY KEY(scope,predicate,category,value_key)
)
"""
MAX_SLOTS = 64
MAX_ROWS = MAX_SLOTS * 2

UPSERT = """
INSERT INTO discord_durable_reports(scope,predicate,category,value_key,input_id,text,observed_at)
SELECT ?,?,?,?,?,?,?
WHERE NOT EXISTS (
    SELECT 1 FROM discord_durable_reports
    WHERE scope=? AND predicate=? AND category=? AND observed_at>?
)
ON CONFLICT(scope,predicate,category,value_key) DO UPDATE SET
    input_id=excluded.input_id,text=excluded.text,observed_at=excluded.observed_at
WHERE excluded.observed_at>discord_durable_reports.observed_at
"""
PRUNE_SLOT = """
DELETE FROM discord_durable_reports WHERE scope=? AND predicate=? AND category=? AND (
    observed_at < (SELECT MAX(observed_at) FROM discord_durable_reports
                   WHERE scope=? AND predicate=? AND category=?)
    OR value_key NOT IN (SELECT value_key FROM discord_durable_reports
                         WHERE scope=? AND predicate=? AND category=?
                         ORDER BY observed_at DESC,value_key LIMIT 2)
)
"""
PRUNE_SCOPE = """
DELETE FROM discord_durable_reports WHERE scope=? AND (predicate,category) IN (
    SELECT predicate,category FROM discord_durable_reports WHERE scope=?
    GROUP BY predicate,category
    ORDER BY MAX(observed_at) DESC,predicate,category LIMIT -1 OFFSET ?
)
"""
SELECT = """
SELECT scope,input_id,text,observed_at,1.0 AS salience
FROM discord_durable_reports WHERE scope=?
ORDER BY observed_at DESC,predicate,category,value_key LIMIT ?
"""


def statements(scope: str, input_id: str, text: str, observed_at: str) -> list[tuple[str, tuple]]:
    """Return atomic SQL operations for one exact explicit report."""
    if not scope or not input_id or len(text) > 180 or any(
        unicodedata.category(c) in ("Cc","Cf","Cs") for c in text
    ):
        return []
    report, stamp = _explicit_report(text), _timestamp(observed_at)
    if report is None or stamp is None:
        return []
    (predicate, category), value = report
    key = (scope,predicate,category)
    normalized = stamp.isoformat(timespec="microseconds")
    return [
        (UPSERT, (*key,value.casefold(),input_id,text,normalized,*key,normalized)),
        (PRUNE_SLOT, (*key,*key,*key)),
        (PRUNE_SCOPE, (scope,scope,MAX_SLOTS)),
    ]
