"""SQLite-only provider for the canonical Discord memory event contract."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from ..eda.contracts import EventEnvelope, decode_payload_or_envelope
from ..eda.events import EventSubjects as E, DiscordFeedbackSignalPayload
from ..eda.publisher import Publisher
from ..eda.subscriber import Subscriber
from ..memory.fact_extractor import extract_typed_fact_triples_from_turn
from ..memory.memory_lifecycle_policy import MemoryLifecyclePolicy
from ..memory.scoped_recall import recall_episodes
from .discord_preferences import preference_command, rating_scope
from .memory_scope import channel_memory_key

logger = logging.getLogger(__name__)


class ScopedMemoryService:
    """Deliberately no unscoped, multimodal, graph or vector memory."""

    def __init__(self, nc, js, db):
        self._publisher = Publisher(nc, js)
        self._subscriber = Subscriber(nc, js)
        self._db = db
        self._lifecycle = MemoryLifecyclePolicy()

    async def start(self) -> bool:
        # Use the same durable names within the dedicated Lite broker; never
        # deploy this alongside the full core/feedback service on one stream.
        for subject, handler, durable in (
            (E.MEMORY_RETRIEVAL_REQUESTED, self._memory, "lite_memory"),
            (E.DISCORD_FEEDBACK_SIGNAL, self._feedback, "lite_feedback"),
        ):
            if not await self._subscriber.subscribe(subject=subject, handler=handler,
                                                     durable=durable, use_jetstream=True):
                await self.stop()
                return False
        return True

    async def stop(self) -> None:
        await self._subscriber.unsubscribe_all()

    async def _memory(self, msg) -> None:
        try:
            payload, meta = decode_payload_or_envelope(E.MEMORY_RETRIEVAL_REQUESTED, json.loads(msg.data))
        except (ValueError, TypeError, KeyError):
            await msg.ack()
            return
        scope = channel_memory_key(payload.get("channel_id"), payload.get("author_id"))
        ident, text = payload.get("input_id"), payload.get("user_input")
        if (payload.get("discord_origin") is not True or not scope
                or not isinstance(ident, str) or not ident or not isinstance(text, str)):
            await msg.ack()
            return
        try:
            stamp = payload.get("timestamp") or meta.get("created_at")
            try:
                parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    raise ValueError("Missing timezone")
                observed = parsed.astimezone(timezone.utc).isoformat()
            except (ValueError, AttributeError, OverflowError):
                observed = datetime.now(timezone.utc).isoformat()
            if text.strip() and preference_command(text) is None:
                await self._db.store_discord_episode(
                    scope=scope, input_id=ident, text=text, observed_at=observed,
                    salience=self._lifecycle.score_event(text).salience,
                    source_message_id=payload.get("message_id"))
            rows = await self._db.recall_discord_episodes(scope)
            durable = await self._db.recall_discord_reports(scope)
            snippets, facts, evidence = recall_episodes(
                rows, scope=scope, query=text, exclude_input_id=ident, limit=8,
                extract=extract_typed_fact_triples_from_turn, durable_rows=durable)
            reply = EventEnvelope.build(
                subject=E.MEMORY_RETRIEVED, producer="ScopedMemoryService",
                trace_id=meta.get("trace_id"), causation_id=meta.get("event_id"),
                payload={"input_id":ident, "user_input":text,
                         "channel_id":payload["channel_id"], "author_id":payload["author_id"],
                         "retrieved_knowledge":{"facts":[*snippets,*facts], "evidence":evidence,
                                                "source":"scoped_sqlite"}})
            await self._publisher.publish(E.MEMORY_RETRIEVED, reply.__dict__, use_jetstream=True, timeout=10.0)
            await msg.ack()
        except Exception as exc:
            logger.warning("Scoped memory request failed: %s", type(exc).__name__)
            await msg.nak()

    async def _feedback(self, msg) -> None:
        try:
            payload, _ = decode_payload_or_envelope(E.DISCORD_FEEDBACK_SIGNAL, json.loads(msg.data))
            signal = DiscordFeedbackSignalPayload.from_dict(payload)
        except (ValueError, TypeError, KeyError):
            await msg.ack()
            return
        try:
            if signal.signal_type == "scoped_rating":
                scope = rating_scope(signal.metadata, signal.author_id)
                if scope and signal.message_id and signal.signal in {"positive","negative"} and signal.confidence == 1.0:
                    await self._db.record_discord_rating(scope, signal.message_id, signal.signal)
            await msg.ack()
        except Exception as exc:
            logger.warning("Scoped rating write failed: %s", type(exc).__name__)
            await msg.nak()
