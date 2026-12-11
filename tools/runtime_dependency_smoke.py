"""Verify normal package imports and real SQLite memory in a minimal venv."""
import asyncio
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

assert os.environ.get("DEEPTHOUGHT_RUNTIME_ONLY") == "1"

import deepthought
from deepthought.runtime.discord_gateway_app import DiscordGatewayRuntime
from deepthought.services.context_assembler_service import ContextAssemblerService
from deepthought.services.selector_service import SelectorService
from deepthought.services.llm_remote_service import LLMRemoteService
from deepthought.modules import RemoteLLM
from deepthought.services.db_manager import DBManager
from deepthought.services.memory_scope import channel_memory_key
from deepthought.services.discord_memory_reset import MemoryReset

assert deepthought.__file__, "Must use real package initializer"
for package in ("torch", "transformers", "datasets", "sentence_transformers", "faiss", "chromadb"):
    assert importlib.util.find_spec(package) is None, package
    assert package not in sys.modules, package


async def main():
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "memory.sqlite")
        os.environ["DISCORD_MEMORY_CONSOLIDATION"] = "1"
        db = DBManager(path)
        scope = channel_memory_key("123", "456")
        other = channel_memory_key("789", "456")
        async def add(s, ident, message):
            await db.store_discord_episode(scope=s, input_id=ident,
                text="My favorite drink is tea", observed_at="2026-12-11T00:00:00Z",
                salience=1.0, source_message_id=message)
        try:
            await add(scope,"one","100")
            await add(other,"other","100")
            assert len(await db.recall_discord_episodes(scope)) == 1
            assert len(await db.recall_discord_reports(scope)) == 1
            reset = MemoryReset(path, enabled=True)
            args = dict(channel_id="123",author_id="456",private_dm=True,
                        participation_reason="direct_message")
            assert not reset.execute(**args,action="reset",message_id="101").cleared
            assert reset.execute(**args,action="confirm-reset 101",message_id="102").cleared
            await add(scope,"replayed","100")
            assert not await db.recall_discord_episodes(scope)
            assert not await db.recall_discord_reports(scope)
            assert len(await db.recall_discord_episodes(other)) == 1
            await add(scope,"fresh","103")
            assert len(await db.recall_discord_episodes(scope)) == 1
            assert len(await db.recall_discord_reports(scope)) == 1
        finally:
            await db.close()
    print("Runtime imports and actual scoped SQLite write/recall/reset/replay passed without ML dependencies.")


if __name__ == "__main__":
    asyncio.run(main())
