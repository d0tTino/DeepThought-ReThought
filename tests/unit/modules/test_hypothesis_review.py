"""Competing explanations use the existing review call and real responder."""
import json
import pytest
from deepthought.services import hypothesis_review as h
from test_adaptive_inference import Msg, responder

TEXT="What could explain the service timeout?"
FACT="The build succeeded but runtime checks were not performed."
DRAFT="The service is definitely misconfigured."


def report(basis=FACT, second="A downstream service might be unavailable.", check="Inspect startup logs and downstream health; a startup error favors the first, a failed downstream probe favors the second."):
    return json.dumps({"verdict":"alternatives","hypotheses":[
        {"hypothesis":"The service may have failed during startup.","basis":basis},
        {"hypothesis":second,"basis":""}],"check":check})


def remote(outcomes, *, enabled=True):
    r=responder(outcomes)
    r._backend_name="remote_http"
    r._answer_review_enabled=True
    r._hypothesis_review_enabled=enabled
    return r


def test_compare_requires_two_distinct_hypotheses_and_literal_provenance():
    result=h.parse(report(),[TEXT,FACT])
    assert result and result[0]=="alternatives"
    assert "neither independently verified" in result[1]
    assert "No direct observation supplied" in result[1]
    assert "What could distinguish them" in result[1]
    assert h.parse(report(basis="fabricated observation"),[TEXT,FACT]) is None
    assert h.parse(report(second="The service may have failed during startup!"),[TEXT,FACT]) is None
    assert h.parse(report(check=""),[TEXT,FACT]) is None
    assert h.parse(report(check="a"*301),[TEXT,FACT]) is None
    assert h.parse('{"verdict":"retain","hypotheses":[],"check":""}',[])==("retain","")


@pytest.mark.asyncio
async def test_compare_replaces_one_draft_without_extra_review_call():
    r=remote([[{"text":DRAFT,"score":0.8},{"text":"Check the logs.","score":0.2}],
              [{"text":report(),"score":1}]])
    m=Msg(text=TEXT,facts=[FACT])
    await r._handle_context_event(m)
    assert m.acked and r._backend.calls==[3,1]
    items=r._publisher.events[0]["candidates"]
    assert len(items)==2 and "downstream service" in items[0]["text"]
    assert items[1]["text"]=="Check the logs."
    assert items[0]["confidence"]==r._calibrate_confidence({"score":0.8},DRAFT)[0]
    assert items[0]["source_metadata"]["answer_review_mode"]=="hypothesis_comparison"
    assert items[0]["source_metadata"]["answer_review"]=="alternatives_unverified"


@pytest.mark.asyncio
@pytest.mark.parametrize("raw,status",[
    (report(basis="invented observation"),"invalid"),
    (report(second="A downstream service failed [memory:invented]"),"rejected"),
    (report(second="kill"),"rejected"),
    ('{"verdict":"retain","hypotheses":[],"check":""}',"retained"),
])
async def test_invalid_or_unnecessary_comparison_preserves_draft(raw,status):
    r=remote([[{"text":DRAFT}],[{"text":raw}]])
    m=Msg(text=TEXT,facts=[FACT])
    await r._handle_context_event(m)
    assert m.acked and r._backend.calls==[3,1]
    item=r._publisher.events[0]["candidates"][0]
    assert item["text"]==DRAFT and item["source_metadata"]["answer_review"]==status


@pytest.mark.asyncio
async def test_compare_is_opt_in_and_not_used_for_ambient_requests():
    for enabled,social in [(False,{"conversation_intent":{"mode":"question","participation_reason":"direct_message"}}),
                           (True,{"conversation_intent":{"mode":"question","participation_reason":"opt_in_open_question"}})]:
        r=remote([[{"text":DRAFT}]],enabled=enabled)
        m=Msg(text=TEXT,facts=[FACT],social=social)
        await r._handle_context_event(m)
        assert m.acked and r._backend.calls==[3]


@pytest.mark.asyncio
async def test_comparison_transport_failure_keeps_original():
    r=remote([[{"text":DRAFT}],TimeoutError("backend timeout")])
    m=Msg(text=TEXT,facts=[FACT])
    await r._handle_context_event(m)
    assert m.acked and r._publisher.events[0]["candidates"][0]["text"]==DRAFT
