"""Bounded critique, actual responder handler, deterministic fake backend."""
import json
import asyncio
import pytest

from deepthought.services import answer_review as review
from test_adaptive_inference import responder, Msg


DRAFT = "One successful test proves the program is bug-free."
REVISED = "One successful test establishes only that the tested case passed."


def critique(answer=REVISED, excerpt="proves the program is bug-free"):
    return json.dumps(dict(verdict="revise",excerpt=excerpt,
                           issue="The conclusion exceeds the test evidence.",answer=answer))


def remote(outcomes):
    r=responder(outcomes)
    r._answer_review_enabled=True
    r._backend_name="remote_http"
    return r


def msg(**changes):
    return Msg(text="Evaluate this claim about testing.",**changes)


def test_review_schema_is_exact_and_requires_a_real_excerpt():
    assert review.parse(critique(),DRAFT).answer==REVISED
    assert review.parse(critique(excerpt="not in draft"),DRAFT) is None
    assert review.parse(critique(answer=DRAFT),DRAFT) is None
    assert review.parse(critique(answer="x"*1901),DRAFT) is None
    assert review.parse(critique(answer="x\u202ey"),DRAFT) is None
    assert review.parse('{"verdict":"retain","verdict":"revise","excerpt":"","issue":"","answer":""}',DRAFT) is None
    assert review.parse('{"verdict":"retain","excerpt":"","issue":"","answer":""}',DRAFT).verdict=="retain"


@pytest.mark.asyncio
async def test_actual_handler_revises_one_draft_without_confidence_boost():
    r=remote([[{"text":DRAFT,"score":0.9},{"text":"A second answer","score":0.1}],
              [{"text":critique(),"score":1}]])
    m=msg()
    await r._handle_context_event(m)
    assert m.acked and not m.nacked
    assert r._backend.calls==[3,1]
    candidates=r._publisher.events[0]["candidates"]
    assert len(candidates)==2 and candidates[0]["text"]==REVISED
    assert candidates[1]["text"]=="A second answer"
    assert candidates[0]["confidence"]==r._calibrate_confidence({"score":0.9},DRAFT)[0]
    assert candidates[0]["source_metadata"]["answer_review"]=="revised_unverified"


@pytest.mark.asyncio
@pytest.mark.parametrize("result,status", [
    ("not JSON","invalid"),
    (critique(excerpt="invented quote"),"invalid"),
    (critique(answer="The answer is kill"),"rejected"),
    (critique(answer="The answer [memory:invented]"),"rejected"),
    ('{"verdict":"retain","excerpt":"","issue":"","answer":""}',"retained"),
])
async def test_malformed_rejected_and_retained_reviews_preserve_original(result,status):
    r=remote([[{"text":DRAFT}],[{"text":result}]])
    m=msg()
    await r._handle_context_event(m)
    assert m.acked and r._backend.calls==[3,1]
    candidate=r._publisher.events[0]["candidates"][0]
    assert candidate["text"]==DRAFT and candidate["source_metadata"]["answer_review"]==status


@pytest.mark.asyncio
async def test_review_failure_does_not_fail_the_original_generation():
    r=remote([[{"text":DRAFT}],TimeoutError("review service failed")])
    m=msg()
    await r._handle_context_event(m)
    assert m.acked and not m.nacked
    assert r._publisher.events[0]["candidates"][0]["source_metadata"]["answer_review"]=="unavailable"


@pytest.mark.asyncio
async def test_reviewer_cannot_remove_existing_valid_citation():
    original=DRAFT+" [memory:real]"
    r=remote([[{"text":original}],[{"text":critique()}]])
    m=msg(evidence=[{"evidence_id":"memory:real"}])
    await r._handle_context_event(m)
    assert m.acked
    candidate=r._publisher.events[0]["candidates"][0]
    assert candidate["text"]==original and candidate["source_metadata"]["answer_review"]=="rejected"


@pytest.mark.asyncio
@pytest.mark.parametrize("changes", [
    {"text":"Hello"},
    {"text":"Evaluate this claim","social":{"conversation_intent":{"mode":"listen","participation_reason":"direct_message"}}},
    {"text":"Evaluate this claim","social":{"conversation_intent":{"mode":"question","participation_reason":"opt_in_open_question"}}},
    {"text":"Evaluate this claim","confidence":{"qos_profile":"high_risk","requested_providers":["memory","social","perception"]}},
])
async def test_review_does_not_add_calls_to_excluded_paths(changes):
    r=remote([[{"text":"Hello!"}]])
    m=Msg(**changes)
    await r._handle_context_event(m)
    assert m.acked and len(r._backend.calls)==1


@pytest.mark.asyncio
async def test_review_deadline_preserves_original(monkeypatch):
    r=remote([[{"text":DRAFT}]])
    original=r._backend.generate_candidates
    async def slow(prompt,n):
        if n==1:
            await asyncio.sleep(1)
        return await original(prompt,n)
    r._backend.generate_candidates=slow
    monkeypatch.setattr(review,"TIMEOUT_SECONDS",0.01)
    m=msg()
    await r._handle_context_event(m)
    assert m.acked and r._publisher.events[0]["candidates"][0]["text"]==DRAFT
