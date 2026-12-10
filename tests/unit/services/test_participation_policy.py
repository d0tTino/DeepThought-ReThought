from deepthought.services.participation_policy import ParticipationPolicy


def decide(policy, **kwargs):
    return policy.decide(**({"channel_id": "general", "author_id": "alice",
                             "text": "hello", "now": 100.0} | kwargs))


def test_direct_address_and_unaddressed_conversation():
    p = ParticipationPolicy()
    assert not decide(p).respond
    assert decide(p, mentioned=True).respond
    assert decide(p, direct_message=True).respond
    assert decide(p, reply_to_bot=True).respond
    assert not decide(p, reply_to_other=True).respond
    assert not decide(p, mentions_other=True).respond
    assert not decide(p, author_id=None).respond


def test_followup_expires_and_is_interrupted():
    p = ParticipationPolicy()
    p.record_reply("general", "alice", 100)
    assert decide(p, now=101).reason == "active_followup"
    assert not decide(p, channel_id="different", now=102).respond
    assert not decide(p, author_id="bob", now=103).respond
    assert not decide(p, now=104).respond
    p.record_reply("general", "alice", 100)
    assert not decide(p, now=191).respond


def test_opt_in_ambient_questions_are_rate_limited():
    p = ParticipationPolicy(ambient_channels=frozenset({"general"}))
    assert not decide(p, text="Does anyone know?", pace=9).respond
    assert not decide(p, text="Does anyone know?", channel_id="other").respond
    assert not decide(p, text="Does anyone know?", reply_to_other=True).respond
    assert decide(p, text="Does anyone know?").reason == "opt_in_open_question"
    assert not decide(p, text="Anyone know?", now=101).respond
    assert decide(p, text="Anyone know?", now=220).respond


def test_bounded_focus_and_attachment_only():
    p = ParticipationPolicy(max_channels=1)
    p.record_reply("general", "alice", 100)
    p.record_reply("other", "alice", 100)
    assert not decide(p).respond
    assert not decide(p, text="", mentioned=True).respond
    assert decide(p, text="", mentioned=True, has_attachment=True).respond
