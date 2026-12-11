"""Adaptive candidate sampling against the actual remote responder."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from deepthought.services.inference_budget import choose

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("deepthought.modules.llm_remote",
    ROOT / "src/deepthought/modules/llm_remote.py")
llm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = llm
spec.loader.exec_module(llm)


def inputs(**changes):
    args = dict(enabled=True, configured=3, text="Hello!",
        social={"conversation_intent":{"mode":"conversation","participation_reason":"direct_message"}},
        confidence={"qos_profile":"fast_chat","requested_providers":["memory"]},
        facts=[], evidence=[], multimodal={"confidence":{"low_confidence":False},
            "fallback":{"ask_clarifying_question":False}},
        recent_summary=None, channel_id="123", author_id="456")
    args.update(changes)
    return args


@pytest.mark.parametrize("text", ["Hello!","thanks","good morning","<@123> hey","got it"])
def test_unambiguous_social_turn_reduces_sampling(text):
    assert choose(**inputs(text=text)).candidates == 1


@pytest.mark.parametrize("changes", [
    {"text":"Help"}, {"text":"Continue"}, {"text":"Why?"}, {"text":"hello, I need help"},
    {"text":"Explain the architecture"}, {"text":"I want to die"},
    {"text":"Thanks?"}, {"enabled":False}, {"channel_id":None},
    {"facts":["prior fact"]}, {"evidence":[{"evidence_id":"1"}]}, {"recent_summary":"previous turn"},
    {"conversation_window":[{"role":"assistant","text":"earlier"},{"role":"user","text":"Hello!"}]},
    {"confidence":{"qos_profile":"fact_check","requested_providers":["memory"]}},
    {"confidence":{"qos_profile":"fast_chat","requested_providers":["memory","perception"]}},
    {"social":{"conversation_intent":{"mode":"conversation","participation_reason":"opt_in_open_question"}}},
    {"social":{"discord_preference":"detailed","conversation_intent":{"mode":"conversation","participation_reason":"direct_message"}}},
    {"multimodal":{}}, {"multimodal":{"attachments":[{}],"confidence":{"low_confidence":False},"fallback":{"ask_clarifying_question":False}}},
])
def test_default_budget_preserved(changes):
    assert choose(**inputs(**changes)).candidates == 3


class Backend:
    def __init__(self, outcomes):
        self.calls = []
        self.outcomes = iter(outcomes)

    async def generate_candidates(self, prompt, n):
        self.calls.append(n)
        result = next(self.outcomes)
        if isinstance(result, Exception):
            raise result
        return result


class Publisher:
    def __init__(self):
        self.events = []

    async def publish(self, subject, event, **kwargs):
        self.events.append(event["payload"])


class Msg:
    def __init__(self, **changes):
        args = inputs(**changes)
        self.data = json.dumps({
            "input_id":"one","user_input":args["text"],"author_id":args["author_id"],
            "channel_id":args["channel_id"],"social_signals":args["social"],
            "confidence":args["confidence"],"retrieved_facts":args["facts"],
            "multimodal_interpretations":args["multimodal"],"evidence":args["evidence"],
        }).encode()
        self.acked = self.nacked = False

    async def ack(self):
        self.acked = True

    async def nak(self):
        self.nacked = True


def responder(outcomes):
    # Exercise the real handler/generator, with no model, sockets or startup.
    remote = llm.RemoteLLM.__new__(llm.RemoteLLM)
    remote._num_candidates = 3
    remote._adaptive_candidates = True
    remote._use_dspy = False
    remote._qa_pipeline = None
    remote._source_name = "test"
    remote._backend_name = "fake"
    remote._backend = Backend(outcomes)
    remote._publisher = Publisher()
    return remote


@pytest.mark.asyncio
async def test_real_handler_reduces_budget_and_reports_actual_count():
    remote = responder([[{"text":"Hi!"}]])
    msg = Msg()
    await remote._handle_context_event(msg)
    assert msg.acked and not msg.nacked
    assert remote._backend.calls == [1]
    candidate = remote._publisher.events[0]["candidates"][0]
    assert candidate["source_metadata"]["calibration_metadata"]["candidate_count"] == 1
    assert candidate["source_metadata"]["inference_budget"] == "standalone_social_turn"


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [[], [{"text":"kill"}], [{"text":"  "}]])
async def test_rejected_reduced_output_retries_full_budget_once(first):
    remote = responder([first,[{"text":"Hello!"}]])
    msg = Msg()
    await remote._handle_context_event(msg)
    assert msg.acked and remote._backend.calls == [1,3]
    candidate = remote._publisher.events[0]["candidates"][0]
    assert candidate["text"] == "Hello!"
    assert candidate["source_metadata"]["calibration_metadata"]["candidate_count"] == 3
    assert candidate["source_metadata"]["inference_budget"] == "full_budget_recovery"


@pytest.mark.asyncio
async def test_network_failure_is_not_retried_inside_generation():
    remote = responder([TimeoutError("unavailable")])
    msg = Msg()
    await remote._handle_context_event(msg)
    assert msg.nacked and not msg.acked
    assert remote._backend.calls == [1] and not remote._publisher.events


@pytest.mark.asyncio
async def test_complex_request_uses_original_budget():
    remote = responder([[{"text":"An explanation"}]])
    msg = Msg(text="Explain the architecture")
    await remote._handle_context_event(msg)
    assert msg.acked and remote._backend.calls == [3]


def test_core_bookkeeping_is_not_mistaken_for_historical_knowledge():
    facts = ["[recent_episodic_turns] user: Hello!",
             "[channel_thread_continuity] channel focus: channel:123",
             "[channel_thread_continuity] active participants: 456"]
    window = [{"role":"user","text":"Hello!","author_id":"456"}]
    assert choose(**inputs(facts=facts, conversation_window=window)).candidates == 1
    assert choose(**inputs(facts=[*facts,"[durable_user_facts] a prior preference"],
                           conversation_window=window)).candidates == 3
    assert choose(**inputs(facts=facts, conversation_window=[{"role":"user","text":None}])).candidates == 3


@pytest.mark.asyncio
async def test_real_handler_accepts_canonical_current_turn_bookkeeping():
    remote = responder([[{"text":"Hello!"}]])
    msg = Msg(facts=["[recent_episodic_turns] user: Hello!",
                     "[channel_thread_continuity] channel focus: channel:123",
                     "[channel_thread_continuity] active participants: 456"])
    data = json.loads(msg.data)
    data["conversation_window"] = [{"role":"user","text":"Hello!","author_id":"456"}]
    msg.data = json.dumps(data).encode()
    await remote._handle_context_event(msg)
    assert msg.acked and remote._backend.calls == [1]
