from deepthought.services.conversation_intent import conversation_signals, is_discord_request


def test_explicit_venting_takes_precedence_over_questions():
    assert conversation_signals("I'm just venting, what should I do?")["mode"] == "listen"
    assert conversation_signals("<@123> can you help me?")["mode"] == "help"


def test_conversational_boundaries_and_acknowledgments():
    assert conversation_signals("Please stop replying")["mode"] == "respect_boundary"
    assert conversation_signals("Thanks!")["mode"] == "acknowledgment"
    assert conversation_signals("That is interesting")["mode"] == "conversation"


def test_no_hidden_personality_inference():
    signals = conversation_signals("I disagree", participation_reason="addressed")
    assert signals == {
        "mode": "conversation", "participation_reason": "addressed",
        "basis": "explicit wording and turn-local cues",
    }


def test_discord_origin_is_preserved_without_channel():
    assert is_discord_request({"discord_origin": True})
    assert is_discord_request({"message_id": "123"})
    assert not is_discord_request({"user_id": "legacy"})
