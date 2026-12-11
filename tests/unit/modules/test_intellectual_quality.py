"""Evidence accounting and intellectual policy, using the real responder."""
import json
import pytest
from deepthought.services.evidence_accounting import assess_references
from test_adaptive_inference import llm, responder, Msg


def test_reference_existence_is_not_entailment():
    evidence=[{"evidence_id":"memory:one"}]
    grounding, refs=assess_references("An assertion [memory:one]",evidence)
    assert grounding["supported_by_evidence"] is None
    assert grounding["citation_status"]=="known_references_unverified"
    assert refs["cited_evidence_ids"]==["memory:one"]


def test_available_but_unused_reference_is_not_grounding():
    grounding, refs=assess_references("An assertion",[{"evidence_id":"memory:one"}])
    assert grounding["supported_by_evidence"] is None
    assert refs["cited_evidence_ids"]==[]
    assert grounding["unsupported_evidence_penalty"]==0


def test_unknown_and_missing_required_references_are_flagged():
    grounding, refs=assess_references("Claim [memory:fake] [memory:fake]",[{"evidence_id":"memory:one"}],required=True)
    assert refs["unknown_evidence_ids"]==["memory:fake"]
    assert grounding["supported_by_evidence"] is False
    assert len(refs["unsupported_claims"])==2
    assert assess_references("No citation",[],required=True)[0]["citation_status"]=="missing_required_reference"


def test_plain_chat_and_markdown_are_not_penalized():
    grounding, refs=assess_references("Hello [example](https://example.com)",[])
    assert refs["unsupported_claims"]==[]
    assert grounding["unsupported_evidence_penalty"]==0


def test_prompt_has_intellectual_independence_and_appropriate_uncertainty():
    prompt=llm._build_generation_prompt(user_input="Surely I am right?",facts=[])
    for phrase in ("do not agree merely to please", "Check material premises",
                   "strongest relevant counterargument", "acknowledge and revise",
                   "without endorsing unsupported claims", "Ordinary conversation"):
        assert phrase in prompt


@pytest.mark.asyncio
async def test_real_responder_marks_unknown_references_without_claiming_truth():
    remote=responder([[{"text":"I think so [memory:fake]."}]])
    msg=Msg(text="What do you remember?",evidence=[{"evidence_id":"memory:real"}])
    await remote._handle_context_event(msg)
    assert msg.acked
    metadata=remote._publisher.events[0]["candidates"][0]["source_metadata"]
    assert metadata["grounding"]["supported_by_evidence"] is False
    assert metadata["evidence"]["unknown_evidence_ids"]==["memory:fake"]


@pytest.mark.asyncio
async def test_ambient_contribution_retains_missing_evidence_penalty():
    remote=responder([[{"text":"An unsolicited contribution."}]])
    msg=Msg(text="What do people think?",social={"conversation_intent":{
        "mode":"question","participation_reason":"opt_in_open_question"}})
    await remote._handle_context_event(msg)
    assert msg.acked
    metadata=remote._publisher.events[0]["candidates"][0]["source_metadata"]
    assert metadata["grounding"]["unsupported_evidence_penalty"] > 0
    assert metadata["evidence"]["cite_or_ask_required"] is True
