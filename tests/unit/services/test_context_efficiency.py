"""Actual context assembler with transport fakes: demand-driven provider work."""
import asyncio
import json

import pytest
from deepthought.eda.events import EventSubjects
from deepthought.services.context_assembler_service import ContextAssemblerService


class NATS:
    is_connected = True


class DB:
    async def get_discord_preference(self, scope):
        return "concise"

    async def get_adaptation_state(self, **kwargs):
        return {}


class Publisher:
    def __init__(self):
        self.calls = []

    async def publish(self, subject, envelope, **kwargs):
        self.calls.append((subject, envelope["payload"]))


class Message:
    def __init__(self, data):
        self.data = json.dumps(data).encode()
        self.acked = False
        self.nacked = False

    async def ack(self):
        self.acked = True

    async def nak(self):
        self.nacked = True


def service():
    svc = ContextAssemblerService(NATS(), object(), db_manager=DB(), wait_window_seconds=0.025)
    svc._publisher = Publisher()
    return svc


def request(text="Hello", **changes):
    payload = dict(input_id="input", user_input=text, author_id="123",
                   channel_id="456", message_id="789", discord_origin=True)
    payload.update(changes)
    return Message(payload)


@pytest.mark.asyncio
async def test_discord_text_requests_only_memory_and_no_visual_clarification():
    svc = service()
    msg = request("Can you explain this?")
    await svc._handle_input_received(msg)
    assert not msg.acked
    assert [subject for subject, _ in svc._publisher.calls] == [EventSubjects.MEMORY_RETRIEVAL_REQUESTED]
    unsolicited = Message({"input_id":"input","social_signals":{"persona_state":"untrusted"}})
    await svc._handle_provider_response(unsolicited,"social")
    assert unsolicited.acked
    await svc._handle_provider_response(Message({"input_id":"input","retrieved_knowledge":{"facts":["relevant"]}}),"memory")
    await asyncio.sleep(0.04)
    assert msg.acked
    context = svc._publisher.calls[-1][1]
    assert svc._publisher.calls[-1][0] == EventSubjects.CONTEXT_ASSEMBLED
    assert context["confidence"]["required_providers"] == ["memory"]
    assert context["confidence"]["requested_providers"] == ["memory"]
    assert context["confidence"]["provider_timings"]["perception"]["requested"] is False
    assert context["multimodal_interpretations"]["confidence"]["low_confidence"] is False
    assert context["multimodal_interpretations"]["fallback"]["ask_clarifying_question"] is False
    assert context["social_signals"]["discord_preference"] == "concise"
    assert "persona_state" not in context["social_signals"]


@pytest.mark.asyncio
async def test_attachment_and_risk_paths_retain_full_fanout():
    for msg in (request("Describe the image",attachments=[{"url":"https://example.com/image.png"}]),
                request("This is an emergency")):
        svc = service()
        await svc._handle_input_received(msg)
        assert not msg.acked
        assert {subject for subject, _ in svc._publisher.calls} == {
            EventSubjects.MEMORY_RETRIEVAL_REQUESTED, EventSubjects.SOCIAL_SIGNALS_REQUESTED,
            EventSubjects.PERCEPTION_INTERPRET_REQUESTED}
        await asyncio.sleep(0.07)
        assert msg.acked


@pytest.mark.asyncio
async def test_text_fact_check_keeps_memory_and_legacy_keeps_all_providers():
    svc = service()
    await svc._handle_input_received(request("Can you verify the source?"))
    assert len(svc._publisher.calls) == 1
    assert svc._pending["input"].request["qos_profile"] == "fact_check"
    await asyncio.sleep(0.07)
    svc = service()
    await svc._handle_input_received(Message({"input_id":"legacy","user_input":"hello","author_id":"123"}))
    assert len(svc._publisher.calls) == 3
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_fanout_publications_are_concurrent():
    svc = service()
    all_started = asyncio.Event()
    seen = []
    async def publish(subject, envelope, **kwargs):
        seen.append(subject)
        if len(seen) == 3:
            all_started.set()
        await asyncio.wait_for(all_started.wait(), timeout=0.2)
    svc._publisher.publish = publish
    await svc._publish_fanout_requests({"input_id":"parallel","user_input":"test"},
                                      trace_id=None,causation_id=None)
    assert len(seen) == 3


@pytest.mark.asyncio
async def test_context_publish_failure_releases_input_for_redelivery():
    svc = service()
    original = svc._publisher.publish
    async def fail(subject, envelope, **kwargs):
        if subject == EventSubjects.CONTEXT_ASSEMBLED:
            raise RuntimeError("broker unavailable")
        await original(subject, envelope, **kwargs)
    svc._publisher.publish = fail
    msg = request()
    await svc._handle_input_received(msg)
    assert not msg.acked
    await asyncio.sleep(0.06)
    assert msg.nacked and not msg.acked
    assert not svc._pending and not svc._recently_published
    svc._publisher.publish = original
    retry = request()
    await svc._handle_input_received(retry)
    await asyncio.sleep(0.06)
    assert retry.acked and not retry.nacked
    assert sum(subject == EventSubjects.CONTEXT_ASSEMBLED for subject, _ in svc._publisher.calls) == 1
    duplicate = request()
    await svc._handle_input_received(duplicate)
    assert duplicate.acked
    assert sum(subject == EventSubjects.MEMORY_RETRIEVAL_REQUESTED for subject, _ in svc._publisher.calls) == 2


@pytest.mark.asyncio
async def test_fanout_failure_cleans_pending_and_naks():
    svc = service()
    async def fail(*args, **kwargs):
        raise RuntimeError("broker unavailable")
    svc._publisher.publish = fail
    msg = request()
    await svc._handle_input_received(msg)
    assert msg.nacked and not msg.acked
    assert not svc._pending and not svc._assembly_tasks


@pytest.mark.asyncio
async def test_inflight_duplicate_cannot_replace_original_assembly():
    svc = service()
    original = request("original")
    await svc._handle_input_received(original)
    duplicate = request("different content")
    await svc._handle_input_received(duplicate)
    assert duplicate.nacked and not duplicate.acked
    assert svc._pending["input"].request["user_input"] == "original"
    await asyncio.sleep(0.06)
    assert original.acked
    assert svc._publisher.calls[-1][1]["user_input"] == "original"


@pytest.mark.asyncio
async def test_input_ack_waits_for_publication_and_shutdown_naks_pending():
    svc = service()
    started = asyncio.Event()
    release = asyncio.Event()
    original = svc._publisher.publish
    async def delayed(subject, envelope, **kwargs):
        if subject == EventSubjects.CONTEXT_ASSEMBLED:
            started.set()
            await release.wait()
        await original(subject, envelope, **kwargs)
    svc._publisher.publish = delayed
    msg = request()
    await svc._handle_input_received(msg)
    await asyncio.wait_for(started.wait(), timeout=0.2)
    assert not msg.acked and not msg.nacked
    assert "input" in svc._pending
    assert "input" not in svc._recently_published
    await svc.stop()
    assert msg.nacked and not msg.acked
    assert not svc._pending
