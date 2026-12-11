from deepthought.services.contribution_policy import abstention_reason, explicit_silence_request


def test_explicit_silence_not_quoted():
    assert explicit_silence_request("<@123> Please stop replying.")
    assert explicit_silence_request("no need to reply")
    assert not explicit_silence_request('They said "stop replying" yesterday')
    assert not explicit_silence_request("What does stop replying mean?")


def test_ambient_contribution_requires_quality():
    hints = {"conversation_intent": {"participation_reason": "opt_in_open_question"}}
    assert abstention_reason(hints, eligible=False, score=0) == "no_eligible_contribution"
    assert abstention_reason(hints, eligible=True, score=0.5) == "insufficient_contribution_score"
    assert abstention_reason(hints, eligible=True, score=0.99, unsupported_evidence=0.1) == "unsupported_evidence"
    assert abstention_reason(hints, eligible=True, score=0.8) is None


def test_direct_request_keeps_existing_fallback():
    hints = {"conversation_intent": {"participation_reason": "addressed"}}
    assert abstention_reason(hints, eligible=False, score=0) is None
    hints["conversation_intent"]["explicit_silence"] = True
    assert abstention_reason(hints, eligible=True, score=1) == "explicit_boundary"
