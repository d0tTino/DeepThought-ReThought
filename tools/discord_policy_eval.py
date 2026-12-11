#!/usr/bin/env python3
"""Offline, deterministic Discord policy benchmark; not an LLM or NATS test."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Import the real policy modules without loading the heavyweight app package.
sys.path.insert(0, str(ROOT / "src" / "deepthought"))
from services.participation_policy import ParticipationPolicy  # noqa: E402
from services.conversation_intent import conversation_signals  # noqa: E402
from services.contribution_policy import abstention_reason, explicit_silence_request  # noqa: E402

DEFAULT_FIXTURE = ROOT / "tests/interaction_samples/discord_policy_scenarios.json"


def evaluate(scenarios: list[dict], *, legacy_all: bool = False) -> dict:
    records = []
    for scenario in scenarios:
        policy = ParticipationPolicy(
            ambient_channels=frozenset(scenario.get("ambient_channels", [])),
            legacy_all=legacy_all,
        )
        now = 0.0
        for index, turn in enumerate(scenario["turns"]):
            now = float(turn.get("now", now + 1))
            channel = turn.get("channel_id", "general")
            author = turn.get("author_id", "alice")
            text = turn["text"]
            admission = policy.decide(
                channel_id=channel, author_id=author, text=text, now=now,
                **{key: turn[key] for key in (
                    "direct_message", "mentioned", "reply_to_bot", "reply_to_other",
                    "mentions_other", "pace", "has_attachment",
                ) if key in turn},
            )
            intent = conversation_signals(text, participation_reason=admission.reason)
            intent["explicit_silence"] = explicit_silence_request(text)
            action = "observe"
            reason = admission.reason
            if admission.respond:
                abstain = abstention_reason(
                    {"conversation_intent": intent}, eligible=turn.get("eligible", True),
                    score=turn.get("score", 0.9),
                    unsupported_evidence=turn.get("unsupported_evidence", 0.0),
                )
                action = "abstain" if abstain else "respond"
                reason = abstain or reason
                if action == "respond":
                    policy.record_reply(channel, author, now)
            expected = turn["expect"]
            if expected not in {"respond", "observe", "abstain"}:
                raise ValueError(f"Invalid expected action: {expected}")
            records.append({
                "scenario": scenario["id"], "turn": index + 1,
                "expected": expected, "actual": action, "reason": reason,
                "expected_intent": turn.get("intent"), "actual_intent": intent["mode"],
                "admitted": admission.respond,
                "passed": action == expected and (
                    "intent" not in turn or turn["intent"] == intent["mode"]
                ),
            })
    expected_replies = sum(r["expected"] == "respond" for r in records)
    expected_silent = len(records) - expected_replies
    missed = sum(r["expected"] == "respond" and r["actual"] != "respond" for r in records)
    unwanted = sum(r["expected"] != "respond" and r["actual"] == "respond" for r in records)
    return {
        "turns": len(records), "passed": sum(r["passed"] for r in records),
        "expected_replies": expected_replies, "expected_silent": expected_silent,
        "missed_replies": missed, "unwanted_replies": unwanted,
        "admitted": sum(r["admitted"] for r in records),
        "actual_actions": dict(Counter(r["actual"] for r in records)),
        "failures": [r for r in records if not r["passed"]], "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--json", action="store_true", help="Print complete report")
    args = parser.parse_args()
    scenarios = json.loads(args.fixture.read_text(encoding="utf-8"))
    current = evaluate(scenarios)
    legacy = evaluate(scenarios, legacy_all=True)
    if args.json:
        print(json.dumps({"current": current, "legacy_admission": legacy}, indent=2))
    else:
        for name, report in (("current", current), ("legacy admission", legacy)):
            print(f"{name}: {report['passed']}/{report['turns']} passed; "
                  f"{report['unwanted_replies']} unwanted, {report['missed_replies']} missed, "
                  f"{report['admitted']} admitted")
        for failure in current["failures"]:
            print(json.dumps(failure))
    return int(current["passed"] != current["turns"] or not current["turns"])


if __name__ == "__main__":
    raise SystemExit(main())
