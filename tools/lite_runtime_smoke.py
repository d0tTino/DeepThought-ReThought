"""Real Lite startup, broker, HTTP and SQLite; simulated Discord network."""
import asyncio
import os
import tempfile
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web

from deepthought.runtime.discord_lite import lite_services
from deepthought.services.discord_gateway_service import DiscordGatewayService
from deepthought.services.db_manager import DBManager
from deepthought.services.memory_scope import channel_memory_key
from deepthought.services.human_interaction_policy import HumanInteractionPolicy


class Channel:
    type = "private"
    def __init__(self, ident, recipient):
        self.id = ident
        self.recipient = recipient
        self.messages = []

    async def send(self, content, **kwargs):
        self.messages.append(content)
        return SimpleNamespace(id=10000+self.id+len(self.messages))


class Client:
    user = SimpleNamespace(id=42)
    def __init__(self, *channels):
        self.channels = {c.id:c for c in channels}

    def get_channel(self, ident):
        return self.channels.get(ident)

    async def fetch_channel(self, ident):
        return self.get_channel(ident)


async def main():
    url = os.environ["NATS_URL"]
    prompts = []
    failures = {"remaining": 0, "calls": 0, "persistent": False}
    async def generate(request):
        payload = await request.json()
        prompts.append(payload["text"])
        if failures["remaining"] or failures["persistent"]:
            failures["remaining"] = max(0, failures["remaining"]-1)
            failures["calls"] += 1
            return web.Response(status=503)
        return web.json_response({"candidates":[{"text":"Received.","score":0.99,"avg_logprob":3.0}]})
    app = web.Application()
    app.router.add_post("/generate", generate)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner,"127.0.0.1",0)
    await site.start()
    endpoint = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/generate"
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory)/"memory.sqlite")
            os.environ["DISCORD_MEMORY_CONSOLIDATION"] = "1"
            os.environ["LLM_RESILIENCE"] = "1"
            os.environ["DISCORD_MEMORY_RESET_ENABLED"] = "1"
            os.environ["DISCORD_COMMITMENTS_DB"] = str(Path(directory)/"tasks.sqlite")
            user = SimpleNamespace(id=5,name="alice",display_name="Alice",bot=False)
            one,two = Channel(123,user),Channel(456,user)
            # Separate channels from the two isolation/reset fixtures.
            load_channels = [Channel(1000+i, SimpleNamespace(id=2000+i,name=f"user{i}",display_name=f"User{i}",bot=False)) for i in range(16)]
            async with lite_services(nats_url=url,endpoint=endpoint,memory_path=path):
                gateway = DiscordGatewayService(
                    nats_url=url,discord_client=Client(one,two,*load_channels),
                    interaction_policy=HumanInteractionPolicy(min_delay_seconds=0,max_delay_seconds=0,max_typing_seconds=0),
                    sleeper=lambda _: asyncio.sleep(0))
                try:
                    assert await gateway.start()
                    async def send(channel, text, mid):
                        count=len(channel.messages)
                        result=await gateway.handle_discord_message(SimpleNamespace(
                            content=text,id=mid,author=channel.recipient,channel=channel,guild=None,attachments=[]))
                        async def wait():
                            while len(channel.messages)==count:
                                await asyncio.sleep(.02)
                        await asyncio.wait_for(wait(),10)
                        return result
                    assert await send(one,"My favorite drink is hibiscus tea.",101)
                    assert await send(two,"What is my favorite drink?",102)
                    assert "hibiscus" not in prompts[-1]
                    assert await send(one,"What is my favorite drink?",103)
                    assert "hibiscus" in prompts[-1] and "[memory:" in prompts[-1]
                    assert await send(one,"preference: concise",104)
                    assert "Saved your concise" in one.messages[-1]
                    await send(one,"memory: reset",105)
                    assert "Nothing has been removed yet" in one.messages[-1]
                    await send(one,"memory: confirm-reset 105",106)
                    assert "Removed" in one.messages[-1]
                    assert await send(one,"What is my favorite drink?",107)
                    assert "hibiscus" not in prompts[-1]
                    # Three interleaved waves through actual JetStream, HTTP and SQLite.
                    # One outstanding request per channel, distinct marker per scope.
                    durations = []
                    started = time.monotonic()
                    for wave in range(3):
                        async def load_one(i, channel):
                            begin = time.monotonic()
                            result = await send(channel, f"Load marker SCOPE_{i:03d}_TOKEN round {wave}", 20000+wave*16+i)
                            assert result
                            durations.append(time.monotonic()-begin)
                        await asyncio.gather(*(load_one(i,c) for i,c in enumerate(load_channels)))
                    elapsed = time.monotonic()-started
                    assert len(durations)==48
                    assert all(len(c.messages)==3 for c in load_channels)
                    load_prompts=prompts[-48:]
                    for prompt in load_prompts:
                        markers=[i for i in range(16) if f"SCOPE_{i:03d}_TOKEN" in prompt]
                        assert len(markers)==1, markers
                    ordered=sorted(durations)
                    p95=ordered[max(0, int(len(ordered)*.95+.999)-1)]
                    print(f"Lite load: turns={len(durations)} channels={len(load_channels)} elapsed_s={elapsed:.3f} throughput_tps={len(durations)/elapsed:.2f} p50_ms={statistics.median(durations)*1000:.1f} p95_ms={p95*1000:.1f}")
                    # A context deadline can allow delivery before the memory
                    # provider finishes. Wait for committed rows independently
                    # of reply delivery, before unsubscribing the provider.
                    verify = DBManager(path)
                    drain_start = time.monotonic()
                    try:
                        async def wait_for_memory():
                            while True:
                                counts = []
                                for channel in load_channels:
                                    rows = await verify.recall_discord_episodes(
                                        channel_memory_key(str(channel.id),str(channel.recipient.id)))
                                    counts.append(len(rows))
                                if counts == [3] * len(load_channels):
                                    return
                                assert all(count <= 3 for count in counts), counts
                                if time.monotonic()-drain_start > 5:
                                    raise AssertionError(f"Memory backlog did not settle: {counts}")
                                await asyncio.sleep(.02)
                        await asyncio.wait_for(wait_for_memory(), timeout=6)
                    finally:
                        await verify.close()
                    print(f"Lite persistence completion: {len(load_channels)*3} rows verified, extra_wait_ms={(time.monotonic()-drain_start)*1000:.1f}")
                    # Actual HTTP 503s followed by recovery, then a persistent
                    # outage and explicit fallback. Keep the original gateway route.
                    failures["remaining"] = 2
                    before = len(two.messages)
                    assert await send(two,"My favorite fruit is mangosteen.",30001)
                    assert failures["calls"]==2 and len(two.messages)==before+1
                    assert two.messages[-1]=="Received."
                    failures["persistent"]=True
                    before=len(two.messages)
                    assert await send(two,"Can you explain this?",30002)
                    assert "currently unavailable" in two.messages[-1]
                    assert len(two.messages)==before+1 and 1 <= failures["calls"]-2 <= 3
                    failures["persistent"]=False
                    await asyncio.sleep(2.1)
                    assert await send(two,"Are you available now?",30003)
                    assert two.messages[-1]=="Received."
                    print(f"Lite outage recovery passed: failed_http_requests={failures['calls']}")
                finally:
                    await gateway.stop()
            db=DBManager(path)
            try:
                assert len(await db.recall_discord_episodes(channel_memory_key("123","5")))==1
                assert len(await db.recall_discord_episodes(channel_memory_key("456","5")))==4
                assert await db.get_discord_preference(channel_memory_key("123","5"))=="concise"
                for channel in load_channels:
                    rows = await db.recall_discord_episodes(channel_memory_key(str(channel.id),str(channel.recipient.id)))
                    assert len(rows)==3
            finally:
                await db.close()
            # Reopen actual services and gateway with the same broker and DB.
            # Prior in-memory conversation windows are gone; only SQL recall
            # can supply the previously reported fruit.
            restarted=Channel(456,user)
            async with lite_services(nats_url=url,endpoint=endpoint,memory_path=path):
                gateway=DiscordGatewayService(nats_url=url,discord_client=Client(restarted),
                    interaction_policy=HumanInteractionPolicy(min_delay_seconds=0,max_delay_seconds=0,max_typing_seconds=0),
                    sleeper=lambda _: asyncio.sleep(0))
                try:
                    assert await gateway.start()
                    assert await gateway.handle_discord_message(SimpleNamespace(
                        content="What is my favorite fruit?",id=30004,author=user,channel=restarted,guild=None,attachments=[]))
                    async def wait_restart():
                        while not restarted.messages:
                            await asyncio.sleep(.02)
                    await asyncio.wait_for(wait_restart(),10)
                    assert restarted.messages==["Received."]
                    assert "mangosteen" in prompts[-1] and "[memory:" in prompts[-1]
                    print("Lite restart: persisted scoped memory recalled by newly started services.")
                finally:
                    await gateway.stop()
    finally:
        await runner.cleanup()
    print("Lite real transport, scoped recall, isolation, preference and reset passed.")


if __name__ == "__main__":
    asyncio.run(main())
