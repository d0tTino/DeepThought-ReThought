"""Real Lite startup, broker, HTTP and SQLite; simulated Discord network."""
import asyncio
import os
import tempfile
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
    async def generate(request):
        payload = await request.json()
        prompts.append(payload["text"])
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
            os.environ["DISCORD_MEMORY_RESET_ENABLED"] = "1"
            os.environ["DISCORD_COMMITMENTS_DB"] = str(Path(directory)/"tasks.sqlite")
            user = SimpleNamespace(id=5,name="alice",display_name="Alice",bot=False)
            one,two = Channel(123,user),Channel(456,user)
            async with lite_services(nats_url=url,endpoint=endpoint,memory_path=path):
                gateway = DiscordGatewayService(
                    nats_url=url,discord_client=Client(one,two),
                    interaction_policy=HumanInteractionPolicy(min_delay_seconds=0,max_delay_seconds=0,max_typing_seconds=0),
                    sleeper=lambda _: asyncio.sleep(0))
                try:
                    assert await gateway.start()
                    async def send(channel, text, mid):
                        count=len(channel.messages)
                        result=await gateway.handle_discord_message(SimpleNamespace(
                            content=text,id=mid,author=user,channel=channel,guild=None,attachments=[]))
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
                finally:
                    await gateway.stop()
            db=DBManager(path)
            try:
                assert len(await db.recall_discord_episodes(channel_memory_key("123","5")))==1
                assert len(await db.recall_discord_episodes(channel_memory_key("456","5")))==1
                assert await db.get_discord_preference(channel_memory_key("123","5"))=="concise"
            finally:
                await db.close()
    finally:
        await runner.cleanup()
    print("Lite real transport, scoped recall, isolation, preference and reset passed.")


if __name__ == "__main__":
    asyncio.run(main())
