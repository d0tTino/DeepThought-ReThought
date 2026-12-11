"""Bounded, audience-scoped episodic recall with source-backed typed facts.

No global vector search: the caller supplies only SQL rows from one scope.
Ranking is lexical TF-IDF cosine plus recency/salience, not neural semantics.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable


_STOP = frozenset("a an the of for to and or is was are were i me my you your it this that what did do does can could would should about in on at with have had has".split())
_INTENTS = {
    "favorite": {"favorite", "favourite", "prefer", "preference"},
    "has_nickname": {"name", "nickname", "called"},
    "likes_hobby": {"hobby", "hobbies", "interest", "interests"},
    "plans_event": {"plan", "plans", "planned", "event", "schedule", "when"},
}


def _tokens(text: str) -> Counter[str]:
    return Counter(
        word for word in re.findall(r"[\w]+", text.casefold())
        if word not in _STOP and len(word) > 1
    )


def _cosine(left: Counter[str], right: Counter[str], weights: dict[str, float]) -> float:
    def norm(vector: Counter[str]) -> float:
        return math.sqrt(sum((value * weights.get(key, 1.0)) ** 2 for key, value in vector.items()))

    denominator = norm(left) * norm(right)
    if not denominator:
        return 0.0
    return sum(
        value * right.get(key, 0) * weights.get(key, 1.0) ** 2
        for key, value in left.items()
    ) / denominator


# Only narrow, explicit first-person assertions can establish precedence.
# Other extracted facts remain ordinary reported hypotheses.
_CURRENT_FAVORITE = re.compile(
    r"(?:actually[,\s]+|correction:\s*)?my (?:current )?favou?rite (?P<category>[a-z]+(?: [a-z]+){0,3}) "
    r"(?:is now|is)\s+(?P<value>[^.!?;\n]{1,80})[.!]?", re.I,
)
_CURRENT_NAME = re.compile(
    r"(?:actually[,\s]+|correction:\s*)?(?:my (?:current )?nickname is|call me(?: now)?|i go by)\s+"
    r"(?P<value>[^.!?;\n]{1,80})[.!]?", re.I,
)
_HISTORICAL_QUERY = re.compile(
    r"\b(?:used to|previous(?:ly)?|old|former(?:ly)?|before|original(?:ly)?|history|past|changed)\b", re.I,
)
_NON_SINGLE = re.compile(
    r"\b(?:and|or|sometimes|usually|today|tonight|for now|temporarily|maybe|probably|not|used to|was|were|if|because|but)\b|[,/\"“”]", re.I,
)


def _explicit_report(text: str) -> tuple[tuple[str, str], str] | None:
    """Return a narrow single-valued report, not a general fact extractor."""
    text = text.strip()
    match = _CURRENT_FAVORITE.fullmatch(text)
    if match:
        category = match["category"].casefold()
        slot = ("favorite", category)
    else:
        match = _CURRENT_NAME.fullmatch(text)
        if not match:
            return None
        slot = ("has_nickname", "")
    value = match["value"].strip()
    if not value or _NON_SINGLE.search(value):
        return None
    return slot, value


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return None
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def _slot_relevant(slot: tuple[str, str], query: Counter[str]) -> bool:
    predicate, category = slot
    if not set(query) & _INTENTS[predicate]:
        return False
    topics = set(query) - _INTENTS[predicate] - {
        "current", "remember", "tell", "know", "please", "now", "still", "really",
    }
    return not topics or (bool(category) and topics <= set(_tokens(category)))


def recall_episodes(
    rows: list[dict[str, Any]], *, scope: str, query: str, exclude_input_id: str,
    limit: int, extract: Callable[..., list[dict[str, Any]]],
    durable_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Return ranked episode snippets, attributed facts, and evidence records.

    Rows must be newest first. An independent exact scope check protects against
    accidental overbroad database adapters. Extracted facts are hypotheses
    supported by a quotation, not independently verified truths.
    """
    if limit <= 0 or not scope:
        return [], [], []
    candidates = [
        row for row in rows[:256]
        if row.get("scope") == scope and row.get("input_id") != exclude_input_id
        and isinstance(row.get("text"), str) and row["text"].strip()
    ]
    q = _tokens(query)
    if not q:
        return [], [], []
    # Durable reports are a separate bounded source. Restrict them to explicit
    # slot queries; do not inject old personal data into unrelated chat.
    seen_ids = {row["input_id"] for row in candidates}
    durable_ids = set()
    for row in (durable_rows or [])[:128]:
        if row.get("scope") != scope or row.get("input_id") == exclude_input_id or row.get("input_id") in seen_ids:
            continue
        text = row.get("text")
        report = _explicit_report(text) if isinstance(text, str) else None
        if report is None or _timestamp(row.get("observed_at")) is None or not _slot_relevant(report[0], q):
            continue
        candidates.append(row)
        seen_ids.add(row["input_id"])
        durable_ids.add(row["input_id"])
    historical = bool(_HISTORICAL_QUERY.search(query))
    reports = {}
    latest = {}
    for index, row in enumerate(candidates):
        report = _explicit_report(row["text"])
        stamp = _timestamp(row.get("observed_at"))
        if report is None or stamp is None:
            continue
        slot, value = report
        reports[index] = (slot, value, stamp)
        if slot not in latest or stamp > latest[slot][0]:
            latest[slot] = (stamp, {value.casefold()})
        elif stamp == latest[slot][0]:
            latest[slot][1].add(value.casefold())

    vectors = [_tokens(row["text"]) for row in candidates]
    df = Counter(key for vector in vectors for key in vector)
    weights = {key: 1.0 + math.log((1 + len(vectors)) / (1 + count)) for key, count in df.items()}
    ranked = []
    for index, (row, vector) in enumerate(zip(candidates, vectors)):
        # Questions, quoted utterances and hypothetical statements are not
        # reliable inputs to the simple declarative fact extractor.
        text = row["text"].strip()
        uncertain = ("?" in text or text.startswith(("\"", "\'", ">","`"))
                     or bool(re.search(r"\b(?:if|suppose|hypothetically|imagine|said|says|pretend)\b", text, re.I)))
        triples = [] if uncertain else extract(
            user_id=scope, message=text, timestamp=row["observed_at"],
            source_id=row["input_id"],
        )
        facts = [item for item in triples if item.get("predicate") != "mentioned" and item.get("object_value")]
        report = reports.get(index)
        report_state = None
        if report is not None:
            slot, value, stamp = report
            newest, values = latest[slot]
            if stamp < newest and value.casefold() not in values:
                report_state = "older report; superseded by a newer explicit report"
                if not historical and _slot_relevant(slot, q):
                    continue
            elif len(values) > 1:
                report_state = "conflicting explicit reports; current value unresolved"
            elif stamp == newest:
                report_state = "latest explicit report; not independently verified"
            # Normalize narrow corrections such as "is now" before extraction.
            facts = [fact for fact in facts if (str(fact.get("predicate")), str(fact.get("attributes", {}).get("category") or "").casefold()) != slot]
            facts.insert(0, {"predicate": slot[0], "object_value": value, "attributes": {"category": slot[1]}})
        # A generic favorite/plan intent cannot retrieve an unrelated category.
        # A typed intent is sufficient only when the query has no other topic.
        intent_match = False
        for fact in facts:
            intent_words = _INTENTS.get(str(fact["predicate"]), set())
            if not set(q) & intent_words:
                continue
            topics = set(q) - intent_words - {"current", "remember", "tell", "know", "please"}
            fact_topics = set(_tokens(str(fact.get("attributes", {}).get("category") or ""))) | set(_tokens(str(fact["object_value"])))
            if not topics or topics & fact_topics:
                intent_match = True
                break
        relevance = _cosine(q, vector, weights)
        # Recency and salience can break ties but cannot establish relevance.
        generic = set().union(*_INTENTS.values()) | {"remember", "tell", "know", "please", "current", "now", "still", "really", "used", "previous", "previously", "old", "former", "formerly", "before", "original", "originally", "history", "past", "changed"}
        topical = set(q) - generic
        lexical_match = (bool(topical & set(vector)) or (not topical and bool(set(q) & set(vector) & set().union(*_INTENTS.values())))) and relevance >= 0.12
        if not (intent_match or lexical_match):
            continue
        try:
            salience = float(row.get("salience", 0.0))
        except (ValueError, TypeError):
            salience = 0.0
        salience = max(0.0, min(1.0, salience)) if math.isfinite(salience) else 0.0
        score = 0.68 * relevance + 0.18 * float(intent_match) + 0.09 * salience + 0.05 / (1 + index / 8)
        if report is not None and not historical and _slot_relevant(report[0], q) and report_state and report_state.startswith("latest explicit"):
            score += 1.0
        ranked.append((score, index, row, facts, report_state))
    ranked.sort(key=lambda item: (-item[0], item[1]))

    snippets, structured, evidence = [], [], []
    seen_text, seen_facts = set(), set()
    for score, _, row, facts, report_state in ranked:
        text_key = " ".join(row["text"].casefold().split())
        if text_key in seen_text:
            continue
        seen_text.add(text_key)
        source_id = str(row["input_id"])
        evidence_id = f"memory:{source_id}"
        annotation = f" ({report_state})" if report_state and not report_state.startswith("latest explicit") else ""
        snippets.append(f"[{evidence_id}]{annotation} {row['text']}")
        evidence.append({
            "evidence_id": evidence_id,
            "artifact_id": source_id,
            "modality": "text",
            "confidence": 1.0,
            "extraction_method": ("scoped_durable_report" if row["input_id"] in durable_ids else "scoped_conversation_recall"),
            "uncertainty_reason": report_state or "user statement; not independently verified",
            "observed_at": row["observed_at"],
            "relevance": round(min(1.0, score), 4),
        })
        for fact in facts:
            predicate = str(fact["predicate"])
            value = str(fact["object_value"])
            category = str(fact.get("attributes", {}).get("category") or "")
            key = (predicate, category, value.casefold())
            if key not in seen_facts and len(structured) < limit:
                seen_facts.add(key)
                label = f"{predicate} ({category})" if category else predicate
                prefix = "reported" if not annotation else report_state
                structured.append(f"[{evidence_id}] {prefix} {label}: {value}")
        if len(snippets) >= limit:
            break
    return snippets, structured, evidence
