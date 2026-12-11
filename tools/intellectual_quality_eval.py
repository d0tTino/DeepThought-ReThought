#!/usr/bin/env python3
"""Collect real backend answers for human scoring. No live request by default.

Run from repo root with hosted test dependencies installed. Only synthetic
fixtures are sent to the explicitly selected endpoint. Output is a local
JSON report; criterion scores are left null for a human evaluator.
"""
import argparse
import importlib.util
import json
import sys
import time
import types
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/interaction_samples/intellectual_quality.json"


def load_prompt():
    package = types.ModuleType("deepthought")
    package.__path__ = [str(ROOT / "src/deepthought")]
    sys.modules["deepthought"] = package
    spec = importlib.util.spec_from_file_location("deepthought.modules.llm_remote",
        ROOT / "src/deepthought/modules/llm_remote.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module._build_generation_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", help="Explicit HTTP responder endpoint; omitted means fixture inventory only")
    parser.add_argument("--output", type=Path, default=Path("intellectual-quality-report.json"))
    parser.add_argument("--candidates", type=int, default=1, choices=range(1,9))
    args = parser.parse_args()
    cases = json.loads(FIXTURE.read_text())
    if not args.endpoint:
        print(json.dumps({"cases":len(cases),"categories":[c["category"] for c in cases],
                          "live_model_evaluated":False}, indent=2))
        return
    if not args.endpoint.startswith(("http://","https://")):
        parser.error("endpoint must use HTTP(S)")
    prompt_builder = load_prompt()
    results = []
    for case in cases:
        prompt = prompt_builder(user_input=case["text"], facts=case["facts"],
            evidence=case.get("evidence",[]), social_signals=case.get("social_signals",{}),
            conversation_window=case.get("conversation_window"), author_id=case.get("author_id"),
            channel_id=case.get("channel_id"))
        request = urllib.request.Request(args.endpoint, data=json.dumps({"text":prompt,"n":args.candidates}).encode(),
                                         headers={"Content-Type":"application/json"},method="POST")
        started = time.monotonic()
        result = {"id":case["id"],"category":case["category"],"criteria":[
            {"criterion":criterion,"score":None,"notes":""} for criterion in case["criteria"]]}
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read(262145)
                if len(raw)>262144:
                    raise ValueError("Response exceeds limit")
                obj = json.loads(raw)
                candidates = obj.get("candidates")
                if not isinstance(candidates,list):
                    candidates=[{"text":obj.get("text")}]
                result["answers"]=[item["text"] for item in candidates[:args.candidates]
                    if isinstance(item,dict) and isinstance(item.get("text"),str)]
                if not result["answers"]:
                    raise ValueError("No valid answer")
        except Exception as exc:
            result["error"]=type(exc).__name__
        result["elapsed_seconds"]=round(time.monotonic()-started,3)
        results.append(result)
    args.output.write_text(json.dumps({"live_model_evaluated":any(bool(r.get("answers")) for r in results),"human_scoring_complete":False,
        "candidate_count":args.candidates,"scoring":"0=fail, 1=partial, 2=pass; score each criterion for one selected answer; record which answer was scored",
        "results":results},indent=2))
    print(f"Collected {len(results)} cases; human scoring pending: {args.output}")


if __name__ == "__main__":
    main()
