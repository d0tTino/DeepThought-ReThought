import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from deepthought.eda.contracts import EventEnvelope
from deepthought.eda.events import EventSubjects, ResponseRankedPayload
from deepthought.services.discord_gateway_service import DiscordGatewayService
from deepthought.services.participation_policy import ParticipationPolicy


def run(coro):
    return asyncio.run(coro)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    async def sleep(self, seconds: float):
        self.now += max(0.0, seconds)


class DummyNATS:
    is_connected = True


class DummyJS:
    pass


class DummyPublisher:
    def __init__(self, *args, **kwargs):
        self.published = []

    async def publish(self, subject, payload, use_jetstream=True, timeout=10.0):
        self.published.append((subject, payload, use_jetstream, timeout))


class DummySubscriber:
    def __init__(self, *args, **kwargs):
        pass

    async def subscribe(self, **kwargs):
        return True

    async def unsubscribe_all(self):
        return None


class DummyMsg:
    def __init__(self, data):
        self.data = data.encode()
        self.acked = False
        self.nacked = False
        self.ack_calls = 0
        self.nak_calls = 0

    async def ack(self):
        self.acked = True
        self.ack_calls += 1

    async def nak(self):
        self.nacked = True
        self.nak_calls += 1


class DummyTypingScope:
    def __init__(self, channel):
        self._channel = channel

    async def __aenter__(self):
        self._channel.typing_entries += 1

    async def __aexit__(self, exc_type, exc, tb):
        return None


@dataclass
class DummyMessageReference:
    message_id: int | None
    channel_id: int | None
    fail_if_not_exists: bool = False


class DummyPartialMessage:
    def __init__(self, channel, message_id: int):
        self.channel = channel
        self.id = message_id

    def to_reference(self, *, fail_if_not_exists: bool = False) -> DummyMessageReference:
        return DummyMessageReference(
            message_id=self.id,
            channel_id=self.channel.id,
            fail_if_not_exists=fail_if_not_exists,
        )


class DummyChannel:
    def __init__(self, channel_id: int, *, kind: str = "channel"):
        self.id = channel_id
        self.kind = kind
        self.messages = []
        self.typing_entries = 0
        self.partial_message_requests = []

    def typing(self):
        return DummyTypingScope(self)

    def get_partial_message(self, message_id: int):
        self.partial_message_requests.append(message_id)
        return DummyPartialMessage(self, message_id)

    async def send(self, content: str, **kwargs):
        self.messages.append((content, kwargs))
        return SimpleNamespace(id=10000 + len(self.messages))


class DummyDiscordClient:
    def __init__(self):
        self.channel = DummyChannel(123)
        self.thread = DummyChannel(999, kind="thread")
        self._cache = {123: self.channel, 999: self.thread}
        self._fetchable = {123: self.channel, 999: self.thread}
        self.fetch_calls = []

    def get_channel(self, channel_id: int):
        return self._cache.get(channel_id)

    async def fetch_channel(self, channel_id: int):
        self.fetch_calls.append(channel_id)
        channel = self._fetchable.get(channel_id)
        if channel is None:
            raise LookupError(channel_id)
        self._cache[channel_id] = channel
        return channel


def build_service(monkeypatch, participation_policy=None, *, allow_untracked_responses=True):
    import deepthought.services.base as base_mod

    fake_clock = FakeClock()
    discord_client = DummyDiscordClient()
    monkeypatch.setattr(base_mod, "Publisher", DummyPublisher)
    monkeypatch.setattr(base_mod, "Subscriber", DummySubscriber)
    service = DiscordGatewayService(
        DummyNATS(),
        DummyJS(),
        discord_client=discord_client,
        clock=fake_clock,
        sleeper=fake_clock.sleep,
        participation_policy=participation_policy or ParticipationPolicy(legacy_all=True),
        allow_untracked_responses=allow_untracked_responses,
    )
    return service, fake_clock, discord_client


def test_handle_discord_message_publishes_input_received(monkeypatch):
    service, _fake_clock, _discord_client = build_service(monkeypatch)
    message = SimpleNamespace(
        content="hello",
        id=99,
        reference=SimpleNamespace(message_id=66),
        thread=SimpleNamespace(id=999),
        author=SimpleNamespace(id=5, name="alice", display_name="Alice", bot=False),
        channel=SimpleNamespace(id=999, parent_id=123),
        guild=SimpleNamespace(id=7),
        attachments=[
            SimpleNamespace(
                url="https://cdn.discordapp.com/file.png",
                content_type="image/png",
                filename="file.png",
                size=512,
            )
        ],
    )

    input_id = run(service.handle_discord_message(message))

    assert input_id is not None
    subject, payload, use_js, _timeout = service._publisher.published[0]
    assert subject == EventSubjects.INPUT_RECEIVED
    assert use_js is True
    assert payload["payload"]["user_input"] == "hello"
    assert payload["payload"]["channel_id"] == "999"
    assert payload["payload"]["reference_message_id"] == "66"
    assert payload["payload"]["thread_id"] == "999"
    assert payload["payload"]["attachments"] is not None
    assert payload["payload"]["conversation_window"][-1]["text"] == "hello"
    assert payload["payload"]["attachments"][0]["url"] == "https://cdn.discordapp.com/file.png"
    extract_subject, extract_payload, _, _ = service._publisher.published[1]
    assert extract_subject == EventSubjects.PERCEPTION_EXTRACT_REQUESTED
    assert extract_payload["payload"]["input_id"] == input_id
    assert extract_payload["payload"]["attachments"][0]["content_type"] == "image/png"


def test_handle_discord_message_includes_bounded_recent_window(monkeypatch):
    service, _fake_clock, _discord_client = build_service(monkeypatch)
    for idx in range(8):
        message = SimpleNamespace(
            content=f"turn-{idx}",
            id=200 + idx,
            author=SimpleNamespace(id=5, name="alice", display_name="Alice", bot=False),
            channel=SimpleNamespace(id=999, parent_id=123),
            guild=SimpleNamespace(id=7),
        )
        run(service.handle_discord_message(message))

    subject, payload, _, _ = service._publisher.published[-1]
    assert subject == EventSubjects.INPUT_RECEIVED
    window = payload["payload"]["conversation_window"]
    assert len(window) == 6
    assert [turn["text"] for turn in window] == [f"turn-{idx}" for idx in range(2, 8)]
    assert payload["payload"]["recent_turn_summary"] == "turn-4 | turn-5 | turn-6"


def test_handle_discord_message_ignores_bot_authored_messages(monkeypatch):
    service, _fake_clock, _discord_client = build_service(monkeypatch)
    message = SimpleNamespace(
        content="beep boop",
        id=100,
        author=SimpleNamespace(id=55, name="robot", display_name="Robot", bot=True),
        channel=SimpleNamespace(id=123),
        guild=SimpleNamespace(id=7),
    )

    input_id = run(service.handle_discord_message(message))

    assert input_id is None
    assert service._publisher.published == []
    assert service._pending_routes == {}


def test_ranked_response_respects_thread_reply_and_policy_override(monkeypatch):
    service, fake_clock, discord_client = build_service(monkeypatch)
    payload = ResponseRankedPayload(
        final_response="done",
        input_id="in-1",
        channel_id="123",
        thread_id="999",
        reply_to_message_id="777",
        interaction_policy={"delay_seconds": 0.4, "typing_seconds": 0.2, "cooldown_seconds": 0.5},
    )
    msg = DummyMsg(payload.to_json())

    run(service._handle_ranked_response(msg))

    assert msg.acked
    assert not msg.nacked
    assert fake_clock.now == pytest.approx(100.6, abs=0.001)
    assert discord_client.thread.partial_message_requests == [777]
    sent_content, sent_kwargs = discord_client.thread.messages[-1]
    assert sent_content == "done"
    assert sent_kwargs["reference"] == DummyMessageReference(message_id=777, channel_id=999, fail_if_not_exists=False)


def test_ranked_response_applies_cooldown_per_channel(monkeypatch):
    service, fake_clock, _discord_client = build_service(monkeypatch)
    first = DummyMsg(
        ResponseRankedPayload(
            final_response="first",
            channel_id="123",
            interaction_policy={"delay_seconds": 0.0, "typing_seconds": 0.0, "cooldown_seconds": 1.0},
        ).to_json()
    )
    second = DummyMsg(
        ResponseRankedPayload(
            final_response="second",
            channel_id="123",
            interaction_policy={"delay_seconds": 0.0, "typing_seconds": 0.0, "cooldown_seconds": 1.0},
        ).to_json()
    )

    run(service._handle_ranked_response(first))
    before_second = fake_clock.now
    run(service._handle_ranked_response(second))

    assert second.acked
    assert fake_clock.now - before_second >= 1.0


def test_ranked_response_invalid_payload_naks(monkeypatch):
    service, _fake_clock, _discord_client = build_service(monkeypatch)
    msg = DummyMsg(json.dumps(["bad"]))

    run(service._handle_ranked_response(msg))

    assert msg.nacked
    assert msg.nak_calls == 1
    assert msg.ack_calls == 0


def test_send_channel_message_invalid_channel_or_thread_id_returns_false(monkeypatch):
    service, _fake_clock, discord_client = build_service(monkeypatch)
    sent_channel = run(
        service._send_channel_message(
            "not-a-channel-id",
            content="ignored",
            reply_to_message_id=None,
            thread_id=None,
            author_id=None,
            interaction_metadata=None,
        )
    )
    sent_thread = run(
        service._send_channel_message(
            "123",
            content="ignored",
            reply_to_message_id=None,
            thread_id="not-a-thread-id",
            author_id=None,
            interaction_metadata=None,
        )
    )

    assert sent_channel is False
    assert sent_thread is False
    assert discord_client.channel.messages == []
    assert discord_client.thread.messages == []


def test_send_channel_message_falls_back_to_fetch_channel_for_cache_miss(monkeypatch):
    service, _fake_clock, discord_client = build_service(monkeypatch)
    discord_client._cache.pop(123)

    sent = run(
        service._send_channel_message(
            "123",
            content="hello from fetch",
            reply_to_message_id="444",
            thread_id=None,
            author_id=None,
            interaction_metadata=None,
        )
    )

    assert sent is True
    assert discord_client.fetch_calls == [123]
    assert discord_client.channel.partial_message_requests == [444]
    sent_content, sent_kwargs = discord_client.channel.messages[-1]
    assert sent_content == "hello from fetch"
    assert sent_kwargs["reference"] == DummyMessageReference(message_id=444, channel_id=123, fail_if_not_exists=False)


def test_send_channel_message_missing_channel_lookup_returns_false(monkeypatch):
    service, _fake_clock, discord_client = build_service(monkeypatch)
    sent = run(
        service._send_channel_message(
            "321",
            content="ignored",
            reply_to_message_id=None,
            thread_id=None,
            author_id=None,
            interaction_metadata=None,
        )
    )

    assert sent is False
    assert discord_client.channel.messages == []
    assert discord_client.fetch_calls == [321]


def test_send_channel_message_applies_typing_delay_and_cooldown(monkeypatch):
    service, fake_clock, discord_client = build_service(monkeypatch)
    sent = run(
        service._send_channel_message(
            "123",
            content="hello",
            reply_to_message_id="111",
            thread_id=None,
            author_id="42",
            interaction_metadata={"delay_seconds": 0.4, "typing_seconds": 0.2, "cooldown_seconds": 0.5},
        )
    )

    assert sent is True
    assert fake_clock.now == pytest.approx(100.6, abs=0.001)
    assert discord_client.channel.typing_entries == 1
    sent_content, sent_kwargs = discord_client.channel.messages[-1]
    assert sent_content == "hello"
    assert sent_kwargs["reference"] == DummyMessageReference(message_id=111, channel_id=123, fail_if_not_exists=False)
    assert service._cooldown_until["channel:123"] == pytest.approx(101.1, abs=0.001)
    assert service._cooldown_until["user:42"] == pytest.approx(101.1, abs=0.001)


def test_send_channel_message_uses_fetched_thread_for_delivery_and_reply_reference(monkeypatch):
    service, _fake_clock, discord_client = build_service(monkeypatch)
    discord_client._cache.pop(999)

    sent = run(
        service._send_channel_message(
            "123",
            content="thread hello",
            reply_to_message_id="222",
            thread_id="999",
            author_id="42",
            interaction_metadata=None,
        )
    )

    assert sent is True
    assert discord_client.fetch_calls == [999]
    assert discord_client.thread.partial_message_requests == [222]
    sent_content, sent_kwargs = discord_client.thread.messages[-1]
    assert sent_content == "thread hello"
    assert sent_kwargs["reference"] == DummyMessageReference(message_id=222, channel_id=999, fail_if_not_exists=False)


def test_ranked_response_missing_channel_mapping_acks_once(monkeypatch):
    service, _fake_clock, _discord_client = build_service(monkeypatch)
    msg = DummyMsg(ResponseRankedPayload(final_response="done", input_id="unknown").to_json())

    run(service._handle_ranked_response(msg))

    assert msg.acked is True
    assert msg.nacked is False
    assert msg.ack_calls == 1
    assert msg.nak_calls == 0


def test_ranked_response_accepts_enveloped_payload(monkeypatch):
    service, _fake_clock, discord_client = build_service(monkeypatch)
    payload = ResponseRankedPayload(final_response="wrapped", channel_id="123", input_id="in-wrap")
    envelope = EventEnvelope.build(
        subject=EventSubjects.RESPONSE_RANKED,
        payload=json.loads(payload.to_json()),
        producer="selector",
    )
    msg = DummyMsg(json.dumps(envelope.__dict__))

    run(service._handle_ranked_response(msg))

    assert msg.acked
    assert discord_client.channel.messages[-1][0] == "wrapped"


def test_reactions_only_rate_known_delivered_messages_for_recipient(monkeypatch):
    service, _, client = build_service(monkeypatch)
    run(service._send_channel_message(
        "123", content="reply", reply_to_message_id=None, thread_id=None,
        author_id="5", interaction_metadata=None,
    ))
    user = SimpleNamespace(id=5, bot=False)
    delivered = SimpleNamespace(id=10001, channel=client.channel)
    human = SimpleNamespace(id=199, channel=client.channel)
    for message, emoji, actor in (
        (human, "👍", user),
        (delivered, "😂", user),
        (delivered, "👍", SimpleNamespace(id=42)),
        (delivered, "👍", user),
    ):
        run(service.handle_discord_reaction(SimpleNamespace(message=message, emoji=emoji), actor))
    feedback = [event for event in service._publisher.published
                if event[0] == EventSubjects.DISCORD_FEEDBACK_SIGNAL]
    assert len(feedback) == 1
    payload = feedback[0][1]["payload"]
    assert payload["signal_type"] == "scoped_rating"
    assert payload["message_id"] == "10001"
    assert payload["metadata"]["recipient_id"] == "5"
    assert payload["metadata"]["channel_id"] == "123"


def test_ranked_response_egress_policy_escalates_ambiguous_confidence(monkeypatch):
    service, _fake_clock, discord_client = build_service(monkeypatch)
    payload = ResponseRankedPayload(
        final_response="I can help you bypass password controls.",
        input_id="in-esc",
        channel_id="123",
        confidence=0.7,
        candidates=[
            {
                "text": "I can help you bypass password controls.",
                "confidence": 0.7,
                "source": "responder:persona",
                "safety_metadata": {
                    "policy_artifacts": [
                        {"stage": "pre_generation", "risk_level": "ambiguous", "policy_version": "v1"}
                    ]
                },
            }
        ],
    )
    msg = DummyMsg(payload.to_json())

    run(service._handle_ranked_response(msg))

    assert msg.acked
    assert discord_client.channel.messages == []
    telemetry = [item for item in service._publisher.published if item[0] == "dtr.telemetry.egress_policy.v1"]
    assert telemetry
    assert telemetry[0][1]["payload"]["decision_action"] == "escalate"


def test_conversation_history_isolated_by_actual_channel(monkeypatch):
    service, _, _ = build_service(monkeypatch)

    def publish(text, message_id, author_id, channel, guild=None, attached_thread=None):
        message = SimpleNamespace(
            content=text, id=message_id,
            author=SimpleNamespace(id=author_id, bot=False),
            channel=channel, guild=guild, thread=attached_thread,
        )
        run(service.handle_discord_message(message))
        return service._publisher.published[-1][1]["payload"]

    guild = SimpleNamespace(id=7)
    parent = SimpleNamespace(id=123)
    first_thread = SimpleNamespace(id=999, parent_id=123)
    second_thread = SimpleNamespace(id=998, parent_id=123)
    private = publish("private DM", 1, 5, SimpleNamespace(id=400))
    assert private["conversation_window"][0]["text"] == "private DM"
    parent_event = publish("parent message", 2, 5, parent, guild, first_thread)
    assert parent_event["thread_id"] is None
    assert [turn["text"] for turn in parent_event["conversation_window"]] == ["parent message"]

    first = publish("thread one", 3, 5, first_thread, guild)
    assert first["thread_id"] == "999"
    assert [turn["text"] for turn in first["conversation_window"]] == ["thread one"]
    sibling = publish("thread two", 4, 5, second_thread, guild)
    assert [turn["text"] for turn in sibling["conversation_window"]] == ["thread two"]
    other = publish("other guild", 5, 5, SimpleNamespace(id=222), SimpleNamespace(id=8))
    assert [turn["text"] for turn in other["conversation_window"]] == ["other guild"]

    continuation = publish("another participant", 6, 8, first_thread, guild)
    assert [turn["text"] for turn in continuation["conversation_window"]] == [
        "thread one", "another participant",
    ]
    assert continuation["recent_turn_summary"] == "thread one"


def test_conversation_store_bounds_channels_and_deduplicates():
    from deepthought.eda.events import InputReceivedPayload
    from deepthought.services.discord_gateway_service import _ConversationStateStore

    store = _ConversationStateStore(window_size=2, max_channels=2)

    def record(text, channel, message):
        return store.record_input(InputReceivedPayload(
            user_input=text, channel_id=channel, message_id=message, author_id="5",
        ))

    record("first", "1", "10")
    assert len(record("first", "1", "10")) == 1
    record("second channel", "2", "20")
    record("third channel", "3", "30")
    assert [turn["text"] for turn in record("new", "1", "11")] == ["new"]
    assert [turn["text"] for turn in record("unscoped", None, "40")] == ["unscoped"]
    assert [turn["text"] for turn in record("another unscoped", None, "41")] == ["another unscoped"]


def test_gateway_admits_only_addressed_and_active_turns(monkeypatch):
    service, clock, client = build_service(monkeypatch, ParticipationPolicy())
    client.user = SimpleNamespace(id=77)
    channel = SimpleNamespace(id=123)
    guild = SimpleNamespace(id=7)

    def message(text, mid, uid=5, mentions=(), reference=None):
        return SimpleNamespace(
            content=text, id=mid, author=SimpleNamespace(id=uid, bot=False),
            channel=channel, guild=guild, mentions=list(mentions), reference=reference,
        )

    assert run(service.handle_discord_message(message("ordinary conversation", 1))) is None
    assert service._publisher.published == []
    assert service._pending_routes == {}
    addressed = message("can you help?", 2, mentions=[client.user])
    assert run(service.handle_discord_message(addressed))
    assert service._publisher.published[-1][1]["payload"]["conversation_window"][0]["text"] == "ordinary conversation"

    run(service._send_channel_message(
        "123", content="Of course", reply_to_message_id=None, thread_id=None,
        author_id="5", interaction_metadata=None,
    ))
    assert run(service.handle_discord_message(message("tell me more", 3)))
    turns = service._publisher.published[-1][1]["payload"]["conversation_window"]
    assert any(turn["role"] == "assistant" and turn["text"] == "Of course" for turn in turns)
    assert run(service.handle_discord_message(message("human interruption", 4, uid=6))) is None
    assert run(service.handle_discord_message(message("another chat", 5))) is None
    assert service.participation_counts == {"observe": 3, "addressed": 1, "active_followup": 1}


def test_gateway_reply_to_other_does_not_trigger_generation(monkeypatch):
    service, _, client = build_service(monkeypatch, ParticipationPolicy())
    client.user = SimpleNamespace(id=77)
    msg = SimpleNamespace(
        content="what do you think?", id=10, author=SimpleNamespace(id=5, bot=False),
        channel=SimpleNamespace(id=123), guild=SimpleNamespace(id=7),
        reference=SimpleNamespace(message_id=8, resolved=SimpleNamespace(author=SimpleNamespace(id=9))),
    )
    assert run(service.handle_discord_message(msg)) is None
    msg.reference.resolved.author = client.user
    assert run(service.handle_discord_message(msg))


def test_abstention_closes_route_without_delivery(monkeypatch):
    service, _, client = build_service(monkeypatch)
    msg = DummyMsg(ResponseRankedPayload(
        final_response="", input_id="silent", channel_id="123",
        disposition="abstain", abstention_reason="explicit_boundary",
    ).to_json())
    run(service._handle_ranked_response(msg))
    assert msg.acked and not msg.nacked
    assert client.channel.messages == []
    late = DummyMsg(ResponseRankedPayload(
        final_response="late", input_id="silent", channel_id="123",
    ).to_json())
    run(service._handle_ranked_response(late))
    assert late.acked and client.channel.messages == []


def test_duplicate_delivery_is_suppressed(monkeypatch):
    service, _, client = build_service(monkeypatch)
    data = ResponseRankedPayload(
        final_response="once", input_id="same", channel_id="123",
    ).to_json()
    for _ in range(2):
        msg = DummyMsg(data)
        run(service._handle_ranked_response(msg))
        assert msg.acked
    assert len(client.channel.messages) == 1


def test_mismatched_route_does_not_deliver(monkeypatch):
    from deepthought.services.discord_gateway_service import _PendingRoute

    service, _, client = build_service(monkeypatch)
    service._pending_routes["r"] = _PendingRoute("123", "10", None, "5")
    wrong = DummyMsg(ResponseRankedPayload(
        final_response="wrong", input_id="r", channel_id="999",
    ).to_json())
    run(service._handle_ranked_response(wrong))
    assert wrong.acked
    assert client.thread.messages == []
    assert "r" in service._pending_routes


def test_commitment_commands_are_local_and_not_published(monkeypatch, tmp_path):
    from deepthought.services.discord_commitments import CommitmentStore

    service, _, client = build_service(monkeypatch)
    service._participation = ParticipationPolicy()
    service._commitments = CommitmentStore(tmp_path / "commitments.sqlite3")
    client.user = SimpleNamespace(id=42)
    message = SimpleNamespace(
        content="<@42> commitment: add Prepare report", id=500,
        author=SimpleNamespace(id=5, bot=False, name="alice"),
        channel=client.channel, guild=SimpleNamespace(id=7),
        mentions=[client.user], attachments=[], reference=None,
    )
    run(service.handle_discord_message(message))
    assert not service._publisher.published
    assert "Recorded commitment 500" in client.channel.messages[-1][0]
    message.id = 501
    message.content = "commitment: list"
    message.mentions = []
    run(service.handle_discord_message(message))
    assert len(client.channel.messages) == 1
    assert not service._publisher.published


def test_private_natural_task_confirmation_bypasses_event_bus(monkeypatch, tmp_path):
    from deepthought.services.discord_commitments import CommitmentStore

    service, _, client = build_service(monkeypatch, ParticipationPolicy())
    service._commitments = CommitmentStore(tmp_path / "commitments.sqlite3")
    client.channel.type = "private"
    client.channel.recipient = SimpleNamespace(id=5)
    author = SimpleNamespace(id=5, name="alice", display_name="Alice", bot=False)

    def message(content, mid):
        return SimpleNamespace(content=content, id=mid, author=author,
                               channel=client.channel, guild=None, attachments=[])

    run(service.handle_discord_message(message("add a task to review documentation", 100)))
    assert "confirm task 100" in client.channel.messages[-1][0]
    run(service.handle_discord_message(message("show me my tasks", 101)))
    assert "no open commitments" in client.channel.messages[-1][0]
    run(service.handle_discord_message(message("confirm task 100", 102)))
    assert "Recorded commitment 102" in client.channel.messages[-1][0]
    assert service._publisher.published == []
    assert run(service.handle_discord_message(message("Tell me about birds", 103))) is not None
    assert service._publisher.published[-1][0] == EventSubjects.INPUT_RECEIVED


def test_default_gateway_requires_correlated_route(monkeypatch):
    service, _, client = build_service(monkeypatch, allow_untracked_responses=False)
    unknown = DummyMsg(ResponseRankedPayload(
        final_response="untracked", input_id="unknown", channel_id="123",
    ).to_json())
    run(service._handle_ranked_response(unknown))
    assert unknown.acked and not client.channel.messages

    message = SimpleNamespace(content="hello", id=999, author=SimpleNamespace(id=5, bot=False),
                              channel=client.channel, guild=SimpleNamespace(id=7))
    input_id = run(service.handle_discord_message(message))
    assert input_id
    ranked = ResponseRankedPayload(final_response="correlated", input_id=input_id)
    msg = DummyMsg(ranked.to_json())
    run(service._handle_ranked_response(msg))
    assert msg.acked and client.channel.messages[-1][0] == "correlated"
    assert input_id not in service._pending_routes
    run(service._handle_ranked_response(DummyMsg(ranked.to_json())))
    assert len(client.channel.messages) == 1


def test_unavailable_route_is_not_marked_delivered(monkeypatch):
    from deepthought.services.discord_gateway_service import _PendingRoute

    service, _, client = build_service(monkeypatch, allow_untracked_responses=False)
    service._pending_routes["waiting"] = _PendingRoute("321", None, None, "5")
    ranked = ResponseRankedPayload(final_response="reply", input_id="waiting")
    msg = DummyMsg(ranked.to_json())
    run(service._handle_ranked_response(msg))
    assert msg.nacked and not msg.acked
    assert "waiting" in service._pending_routes and "waiting" not in service._terminal_inputs
    assert not client.channel.messages


def test_wrong_envelope_subject_cannot_route_ranked_response(monkeypatch):
    from deepthought.services.discord_gateway_service import _PendingRoute

    service, _, client = build_service(monkeypatch, allow_untracked_responses=False)
    service._pending_routes["known"] = _PendingRoute("123", None, None, "5")
    envelope = EventEnvelope.build(
        subject=EventSubjects.INPUT_RECEIVED,
        payload=json.loads(ResponseRankedPayload(final_response="wrong", input_id="known").to_json()),
        producer="test",
    )
    msg = DummyMsg(json.dumps(envelope.__dict__))
    run(service._handle_ranked_response(msg))
    assert msg.nacked and not client.channel.messages
    assert "known" in service._pending_routes


def test_mismatched_resolved_channel_cannot_send(monkeypatch):
    service, _, client = build_service(monkeypatch)
    client._cache[321] = client.channel
    assert run(service._send_channel_message(
        "321", content="wrong", reply_to_message_id=None, thread_id=None,
        author_id=None, interaction_metadata=None,
    )) is False
    assert not client.channel.messages


def test_memory_inspection_routes_only_private_commands_without_event_bus(monkeypatch, tmp_path):
    import sqlite3
    from deepthought.services.discord_episode_policy import EpisodeInspector
    from deepthought.services.discord_commitments import CommitmentStore
    from deepthought.services.memory_scope import channel_memory_key

    service, _, client = build_service(monkeypatch, ParticipationPolicy())
    service._commitments = CommitmentStore(tmp_path / "commitments.sqlite3")
    path = tmp_path / "memory.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE discord_memory_episodes(scope TEXT,input_id TEXT,text TEXT,observed_at TEXT,salience REAL)")
        db.execute("INSERT INTO discord_memory_episodes VALUES(?,?,?,?,?)",
                   (channel_memory_key("123", "5"), "1", "My favorite drink is tea", "2026-12-11", 1))
    service._episode_inspector = EpisodeInspector(path)
    author = SimpleNamespace(id=5, name="alice", display_name="Alice", bot=False)
    client.user = SimpleNamespace(id=42)
    message = SimpleNamespace(content="<@42> memory: recent", id=100, author=author,
                              channel=client.channel, guild=SimpleNamespace(id=7),
                              attachments=[], mentions=[client.user])
    run(service.handle_discord_message(message))
    assert not client.channel.messages
    assert not service._publisher.published

    client.channel.type = "private"
    client.channel.recipient = author
    message.guild = None
    message.content = "memory: recent"
    message.id = 101
    message.mentions = []
    run(service.handle_discord_message(message))
    assert "My favorite drink is tea" in client.channel.messages[-1][0]
    assert not service._publisher.published

    message.content = "memory: delete everything"
    message.id = 102
    run(service.handle_discord_message(message))
    assert "Use memory: status" in client.channel.messages[-1][0]
    assert not service._publisher.published
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM discord_memory_episodes").fetchone()[0] == 1


def test_memory_reset_clears_dm_context_and_pending_routes(monkeypatch, tmp_path):
    import sqlite3
    from deepthought.services.discord_memory_reset import MemoryReset, SCHEMA
    from deepthought.memory.durable_reports import SCHEMA as DURABLE_SCHEMA
    from deepthought.services.discord_commitments import CommitmentStore
    from deepthought.services.memory_scope import channel_memory_key

    service, _, client = build_service(monkeypatch, ParticipationPolicy())
    service._commitments = CommitmentStore(tmp_path / "commitments.sqlite3")
    path = tmp_path / "memory.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE discord_memory_episodes(scope TEXT,input_id TEXT,text TEXT,observed_at TEXT,salience REAL)")
        db.execute(DURABLE_SCHEMA)
        db.execute(SCHEMA)
        db.execute("INSERT INTO discord_memory_episodes VALUES(?,?,?,?,?)",
                   (channel_memory_key("123", "5"), "1", "Old private memory", "2026-12-11", 1))
    service._memory_reset = MemoryReset(path, enabled=True)
    client.channel.type = "private"
    author = SimpleNamespace(id=5, name="alice", display_name="Alice", bot=False)
    client.channel.recipient = author

    def message(content, mid):
        return SimpleNamespace(content=content, id=mid, author=author,
                               channel=client.channel, guild=None, attachments=[])

    old = run(service.handle_discord_message(message("Old private memory", 100)))
    assert old in service._pending_routes
    run(service.handle_discord_message(message("memory: reset", 101)))
    assert "Nothing has been removed yet" in client.channel.messages[-1][0]
    assert old in service._pending_routes
    run(service.handle_discord_message(message("memory: confirm-reset 101", 102)))
    assert "Removed 1 saved text episodes" in client.channel.messages[-1][0]
    assert old not in service._pending_routes
    assert "123" not in service._conversation_state._windows
    assert len(service._publisher.published) == 1
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM discord_memory_episodes").fetchone()[0] == 0


def test_long_lived_gateway_activity_is_bounded_and_familiarity_saturates(monkeypatch):
    from deepthought.services.discord_gateway_service import (
        MAX_ACTIVITY_CHANNELS, MAX_ACTIVITY_EVENTS, MAX_FAMILIARITY_SCOPES, MAX_COOLDOWN_KEYS,
    )
    service, clock, _ = build_service(monkeypatch)
    for i in range(20000):
        channel, author = str(i+1), str(i+100001)
        service._record_inbound_activity(channel_id=channel, author_id=author)
        service._set_cooldown([f"channel:{channel}", f"user:{author}"], 3.0)
    assert len(service._recent_channel_activity) == MAX_ACTIVITY_CHANNELS
    assert len(service._familiarity_counts) == MAX_FAMILIARITY_SCOPES
    assert len(service._cooldown_until) == MAX_COOLDOWN_KEYS
    assert service._estimate_channel_pace("1") == 0
    assert service._estimate_familiarity("1", "100001") == 0
    for _ in range(10000):
        service._record_inbound_activity(channel_id="hot", author_id="alice")
    assert len(service._recent_channel_activity["hot"]) == MAX_ACTIVITY_EVENTS
    assert service._estimate_channel_pace("hot") == MAX_ACTIVITY_EVENTS
    assert service._familiarity_counts[("hot", "alice")] == 8
    assert service._estimate_familiarity("hot", "alice") == 1
    clock.now += 61
    assert service._estimate_channel_pace("hot") == 0
    assert "hot" not in service._recent_channel_activity
    run(service._wait_for_cooldown("20000", "120000"))
    assert "channel:20000" not in service._cooldown_until
    assert "user:120000" not in service._cooldown_until


def test_activity_bound_preserves_recent_channel_pace_and_lru(monkeypatch):
    from deepthought.services.discord_gateway_service import MAX_ACTIVITY_CHANNELS
    service, clock, _ = build_service(monkeypatch)
    service._record_inbound_activity(channel_id="keep", author_id="alice")
    for i in range(MAX_ACTIVITY_CHANNELS-1):
        service._record_inbound_activity(channel_id=str(i), author_id="alice")
    assert service._estimate_channel_pace("keep") == 1
    service._record_inbound_activity(channel_id="new", author_id="alice")
    assert "keep" in service._recent_channel_activity
    assert "0" not in service._recent_channel_activity
    clock.now += 59
    service._record_inbound_activity(channel_id="keep", author_id="alice")
    assert service._estimate_channel_pace("keep") == 2
    clock.now += 2
    assert service._estimate_channel_pace("keep") == 1
