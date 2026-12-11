"""Evidence-reference accounting, not a factual entailment checker."""
from __future__ import annotations

import re

# Canonical evidence IDs use these namespaces. Ordinary Markdown brackets
# such as [a link] are not citations.
_REFERENCE = re.compile(r"\[([A-Za-z][A-Za-z0-9_-]{0,31}:[A-Za-z0-9_.:/-]{1,160})\]")


def assess_references(text: str, evidence: list[dict], *, required: bool = False) -> tuple[dict, dict]:
    available = list(dict.fromkeys(
        ref for item in evidence if isinstance(item, dict)
        for ref in [item.get("evidence_id") or item.get("id")]
        if isinstance(ref, str) and ref
    ))
    known = set(available)
    cited = list(dict.fromkeys(_REFERENCE.findall(text)))
    matched = [ref for ref in cited if ref in known]
    unknown = [ref for ref in cited if ref not in known]
    concerns = []
    if unknown:
        concerns.append("unknown evidence reference")
    if required and not matched:
        concerns.append("required evidence reference missing")
    # Existence of a citation does not establish entailment. Neither an
    # uncited ordinary answer nor a cited answer is independently verified.
    grounding = {
        "supported_by_evidence": False if concerns else None,
        "citation_status": ("unknown_reference" if unknown else
                            "missing_required_reference" if required and not matched else
                            "known_references_unverified" if matched else "not_cited"),
        "unsupported_evidence_penalty": 0.2 if concerns else 0.0,
    }
    return grounding, {
        "available_evidence_ids": available,
        "cited_evidence_ids": matched,
        "unknown_evidence_ids": unknown,
        "cite_or_ask_required": required,
        "unsupported_claims": concerns,
    }
