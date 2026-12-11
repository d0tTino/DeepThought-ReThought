"""Finite remote-backend recovery and real responder failure routing."""
from types import SimpleNamespace
import asyncio
import pytest
import aiohttp

from deepthought.services.model_resilience import ModelUnavailable, ResilientBackend, retry_delay
from deepthought.services.contribution_policy import abstention_reason
from test_adaptive_inference import Backend, Msg, responder


class Delivery(Msg):
    def __init__(self, attempt, **kwargs):
        super().__init__(**kwargs)
        self.metadata = SimpleNamespace(num_delivered=attempt)
        self.delay = None

    async def nak(self, delay=None):
        self.nacked = True
        self.delay = delay


@pytest.mark.asyncio
async def test_circuit_rejects_calls_during_open_interval_and_recovers():
    now=[0.0]
    backend=Backend([TimeoutError(),TimeoutError(),[{"text":"Recovered"}]])
    wrapped=ResilientBackend(backend,clock=lambda:now[0])
    for _ in range(2):
        with pytest.raises(ModelUnavailable):
            await wrapped.generate_candidates("test",3)
    with pytest.raises(ModelUnavailable):
        await wrapped.generate_candidates("another",3)
    assert backend.calls==[3,3]
    now[0]=2.1
    assert await wrapped.generate_candidates("test",3)==[{"text":"Recovered"}]
    assert backend.calls==[3,3,3] and wrapped.failures==0


@pytest.mark.asyncio
async def test_timeout_is_bounded_and_empty_response_counts_as_failure():
    class Slow:
        async def generate_candidates(self,*args):
            await asyncio.sleep(1)
    wrapped=ResilientBackend(Slow(),timeout=.01)
    with pytest.raises(ModelUnavailable):
        await wrapped.generate_candidates("test",1)
    empty=ResilientBackend(Backend([[]]))
    with pytest.raises(ModelUnavailable):
        await empty.generate_candidates("test",1)


@pytest.mark.asyncio
@pytest.mark.parametrize("attempt,delay",[(1,1.0),(2,2.0)])
async def test_actual_handler_delays_broker_retry(attempt,delay):
    r=responder([ModelUnavailable()])
    msg=Delivery(attempt)
    await r._handle_context_event(msg)
    assert msg.nacked and not msg.acked and msg.delay==delay
    assert not r._publisher.events


@pytest.mark.asyncio
async def test_exhausted_retries_publish_one_explicit_availability_notice():
    r=responder([ModelUnavailable()])
    msg=Delivery(3)
    await r._handle_context_event(msg)
    assert msg.acked and not msg.nacked
    event=r._publisher.events[0]
    assert len(event["candidates"])==1
    candidate=event["candidates"][0]
    assert "currently unavailable" in candidate["text"]
    assert candidate["source_metadata"]["response_mode"]=="availability_notice"
    assert "evidence" not in candidate["source_metadata"]
    assert event["social_intent_hints"]["conversation_intent"]["model_unavailable"] is True


@pytest.mark.asyncio
async def test_exhausted_ambient_turn_abstains():
    r=responder([ModelUnavailable()])
    msg=Delivery(3,social={"conversation_intent":{"mode":"question","participation_reason":"opt_in_open_question"}})
    await r._handle_context_event(msg)
    event=r._publisher.events[0]
    assert msg.acked and not event["candidates"]
    assert abstention_reason(event["social_intent_hints"],eligible=False,score=0)=="model_unavailable"


def test_bad_credentials_and_unknown_delivery_count_do_not_retry():
    assert retry_delay(Delivery(1),ModelUnavailable(permanent=True)) is None
    assert retry_delay(Msg(),ModelUnavailable()) is None
    assert retry_delay(Delivery(3),ModelUnavailable()) is None
