"""Cross-service conversation contract tests with serialized envelopes.

Real gateway, assembler, remote responder and selector; deterministic memory
provider, model, Discord client and in-process transport. No service startup,
real broker, or real inference is exercised.
"""
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepthought.eda.contracts import EventEnvelope
from deepthought.eda.events import EventSubjects as E
from deepthought.services.context_assembler_service import ContextAssemblerService
from deepthought.services.selector_service import SelectorService
from deepthought.services.participation_policy import ParticipationPolicy
from deepthought.services.discord_commitments import CommitmentStore

# Explicit fixture loading works regardless of pytest package import mode.
ROOT=Path(__file__).resolve().parents[3]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

gateway_fakes=load("_pipeline_gateway_fakes","tests/unit/services/test_discord_gateway_service.py")
# Reuse the actual remote module if the isolated test runner loaded it already.
llm=sys.modules.get("deepthought.modules.llm_remote") or load(
    "deepthought.modules.llm_remote","src/deepthought/modules/llm_remote.py")


class Message:
    def __init__(self,envelope):
        self.data=json.dumps(envelope).encode()
        self.acked=self.nacked=False

    async def ack(self):
        self.acked=True

    async def nak(self):
        self.nacked=True


class DB:
    async def get_discord_preference(self,scope):
        return None


class Model:
    def __init__(self):
        self.prompts=[]
        self.answers=[]
        self.counts=[]

    async def generate_candidates(self,prompt,n):
        self.prompts.append(prompt)
        self.counts.append(n)
        return [{"text":self.answers.pop(0),"score":0.99,"avg_logprob":3.0}]


class Bus:
    def __init__(self):
        self.queue=asyncio.Queue()
        self.events=[]
        self.receipts=[]
        self.handlers={}
        self.fail_once=None

    async def publish(self,subject,envelope,**kwargs):
        if subject==self.fail_once:
            self.fail_once=None
            raise RuntimeError("injected broker failure")
        # JSON round trip prevents accidental sharing/mutation of payloads.
        copy=json.loads(json.dumps(envelope))
        self.events.append((subject,copy))
        if subject in self.handlers:
            self.queue.put_nowait((subject,copy))

    async def step(self):
        subject,event=await asyncio.wait_for(self.queue.get(),timeout=1)
        msg=Message(event)
        self.receipts.append((subject,msg))
        await self.handlers[subject](msg)
        return subject,msg

    async def through_ranked(self):
        # Each supported text turn needs five routed messages.
        for _ in range(12):
            subject,msg=await self.step()
            if subject==E.RESPONSE_RANKED:
                return msg
        raise AssertionError("No ranked result reached the gateway")

    def of(self,subject):
        return [event for name,event in self.events if name==subject]


class Pipeline:
    def __init__(self,monkeypatch,tmp_path,*,ambient=False):
        self.gateway,_,self.discord=gateway_fakes.build_service(
            monkeypatch,ParticipationPolicy(ambient_channels=frozenset({"123"}) if ambient else frozenset()),
            allow_untracked_responses=False)
        self.gateway._commitments=CommitmentStore(tmp_path/"commitments.sqlite")
        self.discord.user=SimpleNamespace(id=42)
        self.author=SimpleNamespace(id=5,name="alice",display_name="Alice",bot=False)
        self.discord.channel.type="private"
        self.discord.channel.recipient=self.author
        self.bus=Bus()
        nc=SimpleNamespace(is_connected=True)
        self.assembler=ContextAssemblerService(nc,object(),db_manager=DB(),
                                               wait_window_seconds=0.1)
        self.selector=SelectorService(nc,object(),window_seconds=0.0,
                                      early_exit_confidence=0.0)
        self.remote=llm.RemoteLLM.__new__(llm.RemoteLLM)
        self.remote._num_candidates=3
        self.remote._adaptive_candidates=True
        self.remote._use_dspy=False
        self.remote._qa_pipeline=None
        self.remote._source_name="test"
        self.remote._backend_name="fake"
        self.model=Model()
        self.remote._backend=self.model
        for component in (self.gateway,self.assembler,self.remote,self.selector):
            component._publisher=self.bus
        self.bus.handlers={
            E.INPUT_RECEIVED:self.assembler._handle_input_received,
            E.MEMORY_RETRIEVAL_REQUESTED:self.memory,
            E.MEMORY_RETRIEVED:lambda msg:self.assembler._handle_provider_response(msg,"memory"),
            E.CONTEXT_ASSEMBLED:self.remote._handle_context_event,
            E.RESPONSE_CANDIDATES:self.selector._handle_candidates_event,
            E.RESPONSE_RANKED:self.gateway._handle_ranked_response,
        }

    async def memory(self,msg):
        event=json.loads(msg.data)
        payload=event["payload"]
        reply=EventEnvelope.build(subject=E.MEMORY_RETRIEVED,
            payload={"input_id":payload["input_id"],"retrieved_knowledge":{"facts":[]}},
            producer="simulated_memory",trace_id=event["trace_id"],causation_id=event["event_id"])
        await self.bus.publish(E.MEMORY_RETRIEVED,reply.__dict__)
        await msg.ack()

    async def input(self,text,mid,*,channel=None,author=None,guild=None,mention=False):
        return await self.gateway.handle_discord_message(SimpleNamespace(
            content=text,id=mid,author=author or self.author,channel=channel or self.discord.channel,
            guild=guild,attachments=[],mentions=[self.discord.user] if mention else []))

    async def finish(self):
        await self.assembler.stop()
        await self.selector.stop()


@pytest.mark.asyncio
async def test_full_pipeline_continuity_and_correlation(monkeypatch,tmp_path):
    p=Pipeline(monkeypatch,tmp_path)
    try:
        p.model.answers=["Hello!","That changes the assumption."]
        first=await p.input("Hello",101)
        assert first
        delivery=await p.bus.through_ranked()
        assert delivery.acked and not delivery.nacked
        assert p.discord.channel.messages[-1][0]=="Hello!"
        assert first not in p.gateway._pending_routes
        assert p.model.counts==[1]
        second=await p.input("Does that change your conclusion?",102)
        assert second and second!=first
        await p.bus.through_ranked()
        assert p.discord.channel.messages[-1][0]=="That changes the assumption."
        assert '"speaker": "DeepThought"' in p.model.prompts[-1]
        assert "Hello!" in p.model.prompts[-1]
        assert p.model.counts==[1,3]
        for ident in (first,second):
            chain=[e for subject,e in p.bus.events if e.get("payload",{}).get("input_id")==ident
                   and subject in (E.INPUT_RECEIVED,E.MEMORY_RETRIEVAL_REQUESTED,E.MEMORY_RETRIEVED,
                                   E.CONTEXT_ASSEMBLED,E.RESPONSE_CANDIDATES,E.RESPONSE_RANKED)]
            assert len(chain)==6
            assert len({e["trace_id"] for e in chain})==1
        assert all(m.acked and not m.nacked for _,m in p.bus.receipts)
        assert len(p.bus.of(E.MEMORY_RETRIEVAL_REQUESTED))==2
        assert not p.bus.of(E.PERCEPTION_INTERPRET_REQUESTED)
    finally:
        await p.finish()


@pytest.mark.asyncio
async def test_complete_pipeline_recovers_after_context_publish_failure(monkeypatch,tmp_path):
    p=Pipeline(monkeypatch,tmp_path)
    try:
        p.model.answers=["Recovered answer."]
        p.bus.fail_once=E.CONTEXT_ASSEMBLED
        ident=await p.input("Explain the system",101)
        for _ in range(3):
            await p.bus.step()
        receipt=p.bus.receipts[0][1]
        await asyncio.gather(*list(p.assembler._assembly_tasks))
        assert receipt.nacked and not receipt.acked
        assert not p.model.prompts and not p.discord.channel.messages
        assert ident in p.gateway._pending_routes
        await p.bus.publish(E.INPUT_RECEIVED,p.bus.of(E.INPUT_RECEIVED)[0])
        await p.bus.through_ranked()
        assert p.discord.channel.messages[-1][0]=="Recovered answer."
        assert len(p.model.prompts)==1 and len(p.bus.of(E.RESPONSE_RANKED))==1
        await p.bus.publish(E.RESPONSE_RANKED,p.bus.of(E.RESPONSE_RANKED)[0])
        _,duplicate=await p.bus.step()
        assert duplicate.acked and len(p.discord.channel.messages)==1
    finally:
        await p.finish()


@pytest.mark.asyncio
async def test_boundary_and_unsupported_ambient_contribution_do_not_deliver(monkeypatch,tmp_path):
    p=Pipeline(monkeypatch,tmp_path,ambient=True)
    try:
        assert await p.input("Please stop replying",101) is None
        assert not p.bus.events and not p.model.prompts
        p.discord.channel.type="text"
        p.model.answers=["It might be a configuration problem."]
        ident=await p.input("Anyone know what happened?",102,guild=SimpleNamespace(id=7))
        assert ident
        await p.bus.through_ranked()
        ranked=p.bus.of(E.RESPONSE_RANKED)[0]["payload"]
        assert ranked["disposition"]=="abstain"
        assert not p.discord.channel.messages
        assert ident not in p.gateway._pending_routes
    finally:
        await p.finish()


@pytest.mark.asyncio
async def test_concurrent_channels_preserve_scope_and_destination(monkeypatch,tmp_path):
    p=Pipeline(monkeypatch,tmp_path)
    try:
        other=gateway_fakes.DummyChannel(456)
        other.type="private"
        other.recipient=p.author
        p.discord._cache[456]=other
        p.discord._fetchable[456]=other
        p.model.answers=["First answer","Second answer"]
        first=await p.input("PRIVATE_FIRST_DISCUSSION",101)
        second=await p.input("PRIVATE_SECOND_DISCUSSION",102,channel=other)
        assert first and second
        await p.bus.through_ranked()
        await p.bus.through_ranked()
        assert len(p.discord.channel.messages)==len(other.messages)==1
        for prompt in p.model.prompts:
            assert ("PRIVATE_FIRST_DISCUSSION" in prompt) != ("PRIVATE_SECOND_DISCUSSION" in prompt)
        by_id={e["payload"]["input_id"]:e["payload"] for e in p.bus.of(E.RESPONSE_RANKED)}
        assert p.discord.channel.messages[0][0]==by_id[first]["final_response"]
        assert other.messages[0][0]==by_id[second]["final_response"]
    finally:
        await p.finish()


@pytest.mark.asyncio
async def test_real_jetstream_http_smoke(monkeypatch,tmp_path):
    """Opt-in hosted test: actual broker, subscriptions, publishers and HTTP transport."""
    import os
    if os.environ.get("DTR_REAL_BROKER_SMOKE") != "1":
        pytest.skip("Requires a disposable JetStream broker")
    import nats
    import aiohttp
    from aiohttp import web
    from deepthought.eda.publisher import Publisher
    from deepthought.eda.subscriber import Subscriber
    from deepthought.eda.contracts.subject_registry import SUBJECT_REGISTRY
    import setup_jetstream

    url=os.environ.get("NATS_URL","nats://localhost:4222")
    nc=await nats.connect(url)
    gateway_nc=await nats.connect(url)
    js=nc.jetstream()
    p=Pipeline(monkeypatch,tmp_path)
    calls=[]
    async def generate(request):
        body=await request.json()
        calls.append(body)
        return web.json_response({"candidates":[{"text":"Real transport answer.","score":0.99,"avg_logprob":3.0}]})
    app=web.Application()
    app.router.add_post("/generate",generate)
    runner=web.AppRunner(app)
    await runner.setup()
    site=web.TCPSite(runner,"127.0.0.1",0)
    await site.start()
    port=site._server.sockets[0].getsockname()[1]
    session=aiohttp.ClientSession()
    p.remote._session=session
    p.remote._backend=llm.HTTPResponderBackend(f"http://127.0.0.1:{port}/generate",session)
    p.remote._backend_name="remote_http"
    memory=Subscriber(nc,js)
    publisher=Publisher(nc,js)
    p.bus=publisher
    for component in (p.assembler,p.selector,p.remote):
        component._publisher=publisher
        component._subscriber=Subscriber(nc,js)
    p.gateway._nc=gateway_nc
    p.gateway._js=gateway_nc.jetstream()
    p.gateway._publisher=Publisher(gateway_nc,p.gateway._js)
    p.gateway._subscriber=Subscriber(gateway_nc,p.gateway._js)
    try:
        # Confirm the actual bootstrap covers all registered subjects, without overlap.
        general=await js.stream_info("deepthought_events")
        perception=await js.stream_info("PERCEPTION")
        assert general.config.subjects==setup_jetstream.GENERAL_SUBJECTS
        assert perception.config.subjects==["dtr.perception.>"]
        # Publisher canonicalizes legacy aliases (including chat.raw).
        for subject in {metadata.canonical for metadata in SUBJECT_REGISTRY.values()}:
            def matches(pattern):
                return subject.startswith(pattern[:-1]) if pattern.endswith(">") else subject==pattern
            assert sum(matches(pattern) for pattern in general.config.subjects+perception.config.subjects)==1, subject
        assert await memory.subscribe(subject=E.MEMORY_RETRIEVAL_REQUESTED,
            handler=p.memory,use_jetstream=True,durable="smoke_memory")
        assert await p.assembler.start()
        assert await p.remote.start_listening(durable_name="llm_remote_service")
        assert await p.selector.start()
        assert await p.gateway.start()
        await nc.flush()
        await gateway_nc.flush()
        ident=await p.input("Hello",101)
        assert ident
        async def wait_for_delivery():
            while not p.discord.channel.messages:
                await asyncio.sleep(0.02)
        await asyncio.wait_for(wait_for_delivery(),timeout=10)
        assert p.discord.channel.messages[0][0]=="Real transport answer."
        assert len(calls)==1 and calls[0]["n"]==1
        assert ident not in p.gateway._pending_routes
        await asyncio.sleep(0.2)
        assert len(p.discord.channel.messages)==1
    finally:
        await p.gateway.stop()
        await p.assembler.stop()
        await p.selector.stop()
        await p.remote.stop_listening()
        await memory.unsubscribe_all()
        await session.close()
        await runner.cleanup()
        await nc.close()
        if not gateway_nc.is_closed:
            await gateway_nc.close()


@pytest.mark.asyncio
async def test_subscription_failures_are_reported(monkeypatch,tmp_path):
    p=Pipeline(monkeypatch,tmp_path)
    class Reject:
        def __init__(self):
            self.cleaned=False
        async def subscribe(self,**kwargs):
            return False
        async def unsubscribe_all(self):
            self.cleaned=True
    for component in (p.assembler,p.selector,p.remote):
        component._subscriber=Reject()
    assert not await p.assembler.start()
    assert p.assembler._subscriber.cleaned
    assert not await p.selector.start()
    assert not await p.remote.start_listening()
