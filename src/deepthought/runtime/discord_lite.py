"""Dedicated text-first Discord deployment using the remote HTTP backend.

Start with DEEPTHOUGHT_RUNTIME_ONLY=1 in a minimal source checkout.
A dedicated initialized JetStream broker is required. Do not combine this
profile with the full cognitive core on the same broker.
"""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager, AsyncExitStack
from pathlib import Path
from urllib.parse import urlsplit

import nats

from ..modules.llm_remote import RemoteLLM
from ..services.context_assembler_service import ContextAssemblerService
from ..services.db_manager import DBManager
from ..services.scoped_memory_service import ScopedMemoryService
from ..services.selector_service import SelectorService
from .discord_gateway_app import run_discord_gateway


def configure_memory(path: str) -> str:
    path = str(Path(path).expanduser().resolve())
    existing = os.getenv("DISCORD_MEMORY_INSPECTION_DB")
    if existing and Path(existing).expanduser().resolve() != Path(path):
        raise ValueError("Inspection database must be the same as the Lite memory database")
    os.environ["DISCORD_MEMORY_INSPECTION_DB"] = path
    return path


@asynccontextmanager
async def lite_services(*, nats_url: str, endpoint: str, memory_path: str):
    """Own service lifetime; callers start their Discord gateway last."""
    if urlsplit(endpoint).scheme not in {"http","https"} or not urlsplit(endpoint).hostname:
        raise ValueError("LLM_ENDPOINT must be an HTTP(S) responder URL")
    if (os.getenv("LLM_BACKEND") or os.getenv("DT_LLM_BACKEND") or "remote_http") != "remote_http":
        raise ValueError("Lite supports only the remote_http backend")
    if os.getenv("USE_DSPY","").lower() in {"1","true","yes","on"}:
        raise ValueError("Lite does not support DSPy")
    os.environ["LLM_BACKEND"] = "remote_http"
    os.environ.setdefault("LLM_RESILIENCE", "1")
    path = configure_memory(memory_path)
    async with AsyncExitStack() as stack:
        nc = await nats.connect(nats_url, connect_timeout=2, max_reconnect_attempts=3)
        stack.push_async_callback(nc.close)
        js = nc.jetstream()
        # Separate SQLite connections avoid concurrent transaction interleaving
        # between preference writes and episode/rating writes.
        memory_db, preference_db = DBManager(path), DBManager(path)
        for db in (memory_db, preference_db):
            stack.push_async_callback(db.close)
            await db.connect()

        memory = ScopedMemoryService(nc, js, memory_db)
        assembler = ContextAssemblerService(nc, js, db_manager=preference_db)
        responder = RemoteLLM(nc, js, endpoint=endpoint)
        selector = SelectorService(nc, js)
        # Register cleanup before starting any subscribers, so partial startup
        # does not leave sessions or subscriptions open.
        for stop in (responder.stop_listening, memory.stop, assembler.stop, selector.stop):
            stack.push_async_callback(stop)
        for name, start in (
            ("memory", memory.start),
            ("selector", selector.start),
            ("responder", responder.start_listening),
            ("assembler", assembler.start),
        ):
            if not await start():
                raise RuntimeError(f"Lite {name} failed to start")
        await nc.flush()
        yield


async def run() -> None:
    token = os.getenv("DISCORD_BOT_TOKEN","").strip()
    endpoint = os.getenv("LLM_ENDPOINT","").strip()
    if not token or not endpoint:
        raise SystemExit("DISCORD_BOT_TOKEN and LLM_ENDPOINT are required")
    url = os.getenv("NATS_URL","nats://localhost:4222")
    path = os.getenv("DISCORD_LITE_MEMORY_DB","data/discord_lite_memory.sqlite3")
    async with lite_services(nats_url=url, endpoint=endpoint, memory_path=path):
        await run_discord_gateway(token=token, nats_url=url)


def main() -> int:
    if os.getenv("DEEPTHOUGHT_RUNTIME_ONLY") != "1":
        raise SystemExit("Set DEEPTHOUGHT_RUNTIME_ONLY=1 before starting Lite")
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
