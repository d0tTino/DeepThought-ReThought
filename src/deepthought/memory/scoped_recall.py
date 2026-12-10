"""Bounded, audience-scoped episodic recall with source-backed typed facts.

No global vector search: the caller supplies only SQL rows from one scope.
Ranking is lexical TF-IDF cosine plus recency/salience, not neural semantics.
"""
from __future__ import annotations

import math
import re
from collections import Counter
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


def recall_episodes(
    rows: list[dict[str, Any]], *, scope: str, query: str, exclude_input_id: str,
    limit: int, extract: Callable[..., list[dict[str, Any]]],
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
    vectors = [_tokens(row["text"]) for row in candidates]
    df = Counter(key for vector in vectors for key in vector)
    weights = {key: 1.0 + math.log((1 + len(vectors)) / (1 + count)) for key, count in df.items()}
    ranked = []
    for index, (row, vector) in enumerate(zip(candidates, vectors)):
        triples = extract(
            user_id=scope, message=row["text"], timestamp=row["observed_at"],
            source_id=row["input_id"],
        )
        facts = [item for item in triples if item.get("predicate") != "mentioned" and item.get("object_value")]
        intent_match = any(
            set(q) & _INTENTS.get(str(fact["predicate"]), set()) for fact in facts
        )
        relevance = _cosine(q, vector, weights)
        salience = max(0.0, min(1.0, float(row.get("salience", 0.0))))
        score = 0.68 * relevance + 0.18 * float(intent_match) + 0.09 * salience + 0.05 / (1 + index / 8)
        ranked.append((score, index, row, facts))
    ranked.sort(key=lambda item: (-item[0], item[1]))

    snippets, structured, evidence = [], [], []
    seen_text, seen_facts = set(), set()
    for score, _, row, facts in ranked:
        text_key = " ".join(row["text"].casefold().split())
        if text_key in seen_text:
            continue
        seen_text.add(text_key)
        source_id = str(row["input_id"])
        evidence_id = f"memory:{source_id}"
        snippets.append(f"[{evidence_id}] {row['text']}")
        evidence.append({
            "evidence_id": evidence_id,
            "artifact_id": source_id,
            "modality": "text",
            "confidence": 1.0,
            "extraction_method": "scoped_conversation_recall",
            "uncertainty_reason": "user statement; not independently verified",
            "observed_at": row["observed_at"],
            "relevance": round(score, 4),
        })
        for fact in facts:
            predicate = str(fact["predicate"])
            value = str(fact["object_value"])
            category = str(fact.get("attributes", {}).get("category") or "")
            key = (predicate, category, value.casefold())
            if key not in seen_facts and len(structured) < limit:
                seen_facts.add(key)
                label = f"{predicate} ({category})" if category else predicate
                structured.append(f"[{evidence_id}] reported {label}: {value}")
        if len(snippets) >= limit:
            break
    return snippets, structured, evidence
