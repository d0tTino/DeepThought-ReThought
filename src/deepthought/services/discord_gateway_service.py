from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from time import monotonic
from typing import Any, Awaitable, Callable, Protocol

from nats.aio.client import Client as NATS
from nats.aio.msg import Msg
from nats.js.client import JetStreamContext

from ..eda.contracts import EventEnvelope, decode_payload_or_envelope
from ..eda.events import DiscordFeedbackSignalPayload, EventSubjects, InputReceivedPayload, ResponseRankedPayload
from ..eda.publisher import publish_enveloped
from .base import BaseService
from .human_interaction_policy import HumanInteractionPolicy
from .participation_policy import ParticipationPolicy
from .discord_preferences import rating_for_emoji
from .discord_commitments import CommitmentStore, is_commitment_command
from .commitment_notifications import verified_private_channel
from . import commitment_semantic_planning as semantic
from . import commitment_research as research
from . import commitment_investigation as investigation
from . import commitment_followup as followup
from . import commitment_conversation as commitment_conversation
from .discord_episode_policy import EpisodeInspector, command as memory_command
from .discord_memory_reset import MemoryReset
from .policy_engine import VersionedPolicyEngine

logger = logging.getLogger(__name__)

MAX_ACTIVITY_CHANNELS = 1024
MAX_ACTIVITY_EVENTS = 256
MAX_FAMILIARITY_SCOPES = 4096
MAX_COOLDOWN_KEYS = 8192


def _remember_bounded(mapping: OrderedDict, key: Any, value: Any, limit: int) -> None:
    mapping[key] = value
    mapping.move_to_end(key)
    while len(mapping) > limit:
        mapping.popitem(last=False)


class _MessageReferenceLike(Protocol):
    message_id: int | None


class _PartialMessageLike(Protocol):
    def to_reference(self, *, fail_if_not_exists: bool = False) -> _MessageReferenceLike:
        ...


class _Channel(Protocol):
    id: int

    async def send(self, content: str, **kwargs: Any) -> Any:
        ...

    def get_partial_message(self, message_id: int) -> _PartialMessageLike:
        ...


class _DiscordClient(Protocol):
    def get_channel(self, channel_id: int) -> _Channel | None:
        ...

    async def fetch_channel(self, channel_id: int) -> _Channel:
        ...


@dataclass
class _PendingRoute:
    channel_id: str
    source_message_id: str | None
    thread_id: str | None
    author_id: str | None




@dataclass(frozen=True)
class _ConversationTurn:
    role: str
    text: str
    author_id: str | None
    channel_id: str | None
    thread_id: str | None
    message_id: str | None
    timestamp: str

    def as_payload(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "text": self.text,
            "author_id": self.author_id,
            "channel_id": self.channel_id,
            "thread_id": self.thread_id,
            "message_id": self.message_id,
            "timestamp": self.timestamp,
        }


class _ConversationStateStore:
    """Recent conversation history, confined to the actual Discord channel.

    Discord thread and DM channels have their own unique channel IDs. Never
    merge history by author ID: being the same author does not grant the
    current audience access to a different channel's conversation.
    """

    def __init__(self, *, window_size: int = 6, max_channels: int = 1024) -> None:
        self._window_size = max(1, window_size)
        self._max_channels = max(1, max_channels)
        self._windows: OrderedDict[str, deque[_ConversationTurn]] = OrderedDict()

    def clear(self, channel_id: str) -> None:
        self._windows.pop(channel_id, None)

    def record_input(self, payload: InputReceivedPayload) -> list[dict[str, Any]]:
        turn = _ConversationTurn(
            role="user",
            text=payload.user_input,
            author_id=payload.author_id,
            channel_id=payload.channel_id,
            thread_id=payload.thread_id,
            message_id=payload.message_id,
            timestamp=payload.timestamp or datetime.now(timezone.utc).isoformat(),
        )
        return self._record_turn(turn)

    def record_assistant(self, *, channel_id: str, text: str, message_id: str | None,
                         author_id: str | None, thread_id: str | None) -> None:
        self._record_turn(_ConversationTurn(
            role="assistant", text=text, author_id=author_id, channel_id=channel_id,
            thread_id=thread_id, message_id=message_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
        ))

    def _record_turn(self, turn: _ConversationTurn) -> list[dict[str, Any]]:
        # A missing channel ID is not permission to share a fallback history.
        if not turn.channel_id:
            return [turn.as_payload()]
        key = turn.channel_id
        window = self._windows.setdefault(key, deque(maxlen=self._window_size))
        if turn.message_id is None or not any(
            previous.message_id == turn.message_id for previous in window
        ):
            window.append(turn)
        self._windows.move_to_end(key)
        while len(self._windows) > self._max_channels:
            self._windows.popitem(last=False)
        return [item.as_payload() for item in window]


class DiscordGatewayService(BaseService):
    """Bridge Discord messages to and from the DeepThought event bus."""

    def __init__(
        self,
        nats_client: NATS | None = None,
        js_context: JetStreamContext | None = None,
        *,
        discord_client: _DiscordClient | None = None,
        response_subject: str = EventSubjects.RESPONSE_RANKED,
        durable_name: str = "discord_gateway_response_ranked",
        nats_url: str | None = None,
        connect_retries: int = 1,
        connect_timeout: float = 2.0,
        interaction_policy: HumanInteractionPolicy | None = None,
        participation_policy: ParticipationPolicy | None = None,
        commitment_store: CommitmentStore | None = None,
        allow_untracked_responses: bool = False,
        clock: Callable[[], float] = monotonic,
        sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        super().__init__(
            nats_client,
            js_context,
            nats_url=nats_url,
            connect_retries=connect_retries,
            connect_timeout=connect_timeout,
        )
        self._discord_client = discord_client
        self._commitments = commitment_store or CommitmentStore(
            os.getenv("DISCORD_COMMITMENTS_DB", "data/discord_commitments.sqlite3")
        )
        self._episode_inspector = EpisodeInspector(os.getenv("DISCORD_MEMORY_INSPECTION_DB", ""))
        self._memory_reset = MemoryReset(os.getenv("DISCORD_MEMORY_INSPECTION_DB", ""),
                                        enabled=os.getenv("DISCORD_MEMORY_RESET_ENABLED", "0") == "1")
        self._semantic_planner_endpoint = os.getenv("DISCORD_PLANNER_ENDPOINT", "").strip()
        self._semantic_planner_slots = asyncio.Semaphore(2)
        self._research_enabled = os.getenv("DISCORD_RESEARCH_ENABLED", "") == "1"
        self._research_slots = asyncio.Semaphore(1)
        self._commitment_worker_task: asyncio.Task[None] | None = None
        self._commitment_worker_stop = asyncio.Event()
        self._allow_untracked_responses = allow_untracked_responses
        self._pending_routes: OrderedDict[str, _PendingRoute] = OrderedDict()
        self._message_input_index: OrderedDict[str, str] = OrderedDict()
        self._interaction_policy = interaction_policy or HumanInteractionPolicy()
        ambient_channels = frozenset(
            item.strip() for item in os.getenv("DISCORD_AMBIENT_CHANNEL_IDS", "").split(",")
            if item.strip()
        )
        self._participation = participation_policy or ParticipationPolicy(
            ambient_channels=ambient_channels,
            legacy_all=os.getenv("DISCORD_PARTICIPATION_MODE", "").lower() == "all",
        )
        self._participation_counts: Counter[str] = Counter()
        self._sent_message_ids: OrderedDict[str, str] = OrderedDict()
        self._rating_recipients: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._terminal_inputs: OrderedDict[str, None] = OrderedDict()
        self._delivery_inflight: set[str] = set()
        self._clock = clock
        self._sleep = sleeper
        self._recent_channel_activity: OrderedDict[str, deque[float]] = OrderedDict()
        self._familiarity_counts: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._cooldown_until: OrderedDict[str, float] = OrderedDict()
        self._policy_engine = VersionedPolicyEngine()
        self._conversation_state = _ConversationStateStore()
        self.add_subscription(
            response_subject,
            self._handle_ranked_response,
            durable=durable_name,
            use_jetstream=True,
        )

    async def start(self) -> bool:
        started = await super().start()
        if started and (self._commitment_worker_task is None or self._commitment_worker_task.done()):
            self._commitment_worker_stop.clear()
            self._commitment_worker_task = asyncio.create_task(self._run_commitment_worker())
        return started

    async def stop(self) -> None:
        self._commitment_worker_stop.set()
        try:
            if self._commitment_worker_task is not None:
                await self._commitment_worker_task
                self._commitment_worker_task = None
        finally:
            await super().stop()

    async def _run_commitment_worker(self) -> None:
        # Only atomic, local jobs are supported. Await the current transaction
        # during shutdown; never interrupt a thread and assume it stopped.
        while not self._commitment_worker_stop.is_set():
            try:
                await asyncio.to_thread(self._commitments.work_once)
                if not self._commitment_worker_stop.is_set():
                    await asyncio.to_thread(self._commitments.discover_once)
                if not self._commitment_worker_stop.is_set():
                    await self._deliver_commitment_notice()
            except Exception:
                logger.exception("Commitment worker iteration failed")
            try:
                await asyncio.wait_for(self._commitment_worker_stop.wait(), timeout=2.0)
            except TimeoutError:
                pass

    async def _deliver_commitment_notice(self) -> None:
        client = self._discord_client
        if client is None or not getattr(client, "is_ready", lambda: False)():
            return
        notice = await asyncio.to_thread(self._commitments.claim_notice)
        if notice is None:
            return
        sent_id = None
        try:
            channel = client.get_channel(int(notice.channel_id))
            if channel is None:
                channel = await asyncio.wait_for(client.fetch_channel(int(notice.channel_id)), timeout=5)
            if verified_private_channel(channel, notice.channel_id, notice.recipient_id):
                sent = await asyncio.wait_for(channel.send(notice.content), timeout=10)
                raw_id = getattr(sent, "id", None)
                sent_id = str(raw_id) if raw_id is not None else None
        except Exception:
            logger.warning("Commitment notification delivery unconfirmed", exc_info=True)
        finally:
            await asyncio.to_thread(self._commitments.finish_notice, notice, sent_id)

    @staticmethod
    def build_input_payload(message: Any, text: str | None = None) -> InputReceivedPayload:
        """Create a reusable INPUT_RECEIVED payload from a Discord message-like object."""

        user_text = text if text is not None else str(getattr(message, "content", ""))
        author = getattr(message, "author", None)
        channel = getattr(message, "channel", None)
        guild = getattr(message, "guild", None)
        raw_attachments = getattr(message, "attachments", None)
        reference = getattr(message, "reference", None)
        # message.thread is a thread attached to a parent-channel message,
        # not necessarily the channel where that message was sent.
        thread_id = getattr(channel, "id", None) if getattr(channel, "parent_id", None) is not None else None
        attachments = []
        if isinstance(raw_attachments, (list, tuple)):
            for attachment in raw_attachments:
                descriptor = InputReceivedPayload.AttachmentDescriptor.from_dict(
                    {
                        "url": getattr(attachment, "url", None),
                        "content_type": getattr(attachment, "content_type", None),
                        "filename": getattr(attachment, "filename", None),
                        "size": getattr(attachment, "size", None),
                    }
                )
                if descriptor is not None:
                    attachments.append(descriptor)

        return InputReceivedPayload(
            user_input=user_text,
            discord_origin=True,
            input_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            message_id=(str(getattr(message, "id", "")) if getattr(message, "id", None) is not None else None),
            channel_id=(str(getattr(channel, "id", "")) if getattr(channel, "id", None) is not None else None),
            guild_id=(str(getattr(guild, "id", "")) if getattr(guild, "id", None) is not None else None),
            author_id=(str(getattr(author, "id", "")) if getattr(author, "id", None) is not None else None),
            author_name=(getattr(author, "display_name", None) or getattr(author, "name", None)),
            author_is_bot=bool(getattr(author, "bot", False)) if author is not None else None,
            reference_message_id=(
                str(getattr(reference, "message_id", "")) if getattr(reference, "message_id", None) is not None else None
            ),
            thread_id=str(thread_id) if thread_id is not None else None,
            attachments=attachments or None,
        )

    def _record_inbound_activity(self, *, channel_id: str | None, author_id: str | None) -> None:
        now = self._clock()
        if channel_id:
            window = self._recent_channel_activity.get(channel_id)
            if window is None:
                window = deque(maxlen=MAX_ACTIVITY_EVENTS)
            while window and now - window[0] > 60.0:
                window.popleft()
            window.append(now)
            _remember_bounded(self._recent_channel_activity, channel_id, window, MAX_ACTIVITY_CHANNELS)
            if author_id:
                key = (channel_id, author_id)
                # Familiarity is saturated at eight turns by the policy.
                _remember_bounded(self._familiarity_counts, key,
                                  min(8, self._familiarity_counts.get(key, 0) + 1), MAX_FAMILIARITY_SCOPES)

    def _estimate_channel_pace(self, channel_id: str | None) -> float:
        if not channel_id:
            return 0.0
        now = self._clock()
        active = self._recent_channel_activity.get(channel_id)
        if active is None:
            return 0.0
        while active and now - active[0] > 60.0:
            active.popleft()
        if not active:
            self._recent_channel_activity.pop(channel_id, None)
            return 0.0
        self._recent_channel_activity.move_to_end(channel_id)
        # Saturation is well above the policy\'s ambient limit and pace clamp.
        return float(len(active))

    def _estimate_familiarity(self, channel_id: str | None, author_id: str | None) -> float:
        if not channel_id or not author_id:
            return 0.0
        key = (channel_id, author_id)
        count = self._familiarity_counts.get(key, 0)
        if count:
            self._familiarity_counts.move_to_end(key)
        return min(count / 8.0, 1.0)

    @property
    def participation_counts(self) -> dict[str, int]:
        return dict(self._participation_counts)

    def _participation_decision(self, message: Any, payload: InputReceivedPayload):
        bot = getattr(self._discord_client, "user", None)
        bot_id = str(bot.id) if getattr(bot, "id", None) is not None else None
        mentions = {
            str(user.id) for user in (getattr(message, "mentions", None) or [])
            if getattr(user, "id", None) is not None
        }
        reference = getattr(message, "reference", None)
        resolved_author = getattr(getattr(reference, "resolved", None), "author", None)
        resolved_id = getattr(resolved_author, "id", None)
        reference_id = payload.reference_message_id
        reply_to_bot = bool(reference_id and (
            (bot_id is not None and resolved_id is not None and str(resolved_id) == bot_id)
            or self._sent_message_ids.get(reference_id) == payload.channel_id
        ))
        # An unresolved reply is not permission to interrupt another person.
        return self._participation.decide(
            channel_id=payload.channel_id, author_id=payload.author_id,
            text=payload.user_input, now=self._clock(),
            direct_message=payload.guild_id is None,
            mentioned=bot_id is not None and bot_id in mentions,
            reply_to_bot=reply_to_bot,
            reply_to_other=bool(reference_id and not reply_to_bot),
            mentions_other=bool(mentions - ({bot_id} if bot_id else set())),
            pace=self._estimate_channel_pace(payload.channel_id),
            has_attachment=bool(payload.attachments),
        )

    async def _investigate_file(self, payload: InputReceivedPayload, reason: str,
                                private_dm: bool) -> str:
        if not private_dm or not self._research_enabled or not self._semantic_planner_endpoint:
            return "File investigation requires a verified private DM and enabled research and planning."
        if self._research_slots.locked() or self._semantic_planner_slots.locked():
            return "The investigation tools are busy. Retry with a new command."
        async with self._research_slots, self._semantic_planner_slots:
            is_followup = followup.parse(payload.user_input) is not None
            pending = await asyncio.to_thread(
                self._commitments.begin_followup if is_followup else self._commitments.begin_investigation,
                channel_id=payload.channel_id,
                author_id=payload.author_id, message_id=payload.message_id,
                text=payload.user_input, private_dm=private_dm, participation_reason=reason,
            )
            if pending is None:
                return "No new investigation request recorded. Follow-ups require an initial result, a new path and at most two rounds."
            request = pending.request if is_followup else pending
            raw = None
            analysis = None
            try:
                import aiohttp

                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15),
                                                  trust_env=False) as session:
                    headers = {"Accept": "application/vnd.github+json", "User-Agent": "DeepThought-ReThought",
                               "X-GitHub-Api-Version": "2022-11-28"}
                    async def get(url: str) -> bytes:
                        async with session.get(url, headers=headers, allow_redirects=False) as response:
                            if response.status != 200:
                                raise ValueError("GitHub source unavailable")
                            body = bytearray()
                            async for chunk in response.content.iter_chunked(4096):
                                body.extend(chunk)
                                if len(body) > 65536:
                                    raise ValueError("GitHub response exceeds limit")
                            return bytes(body)
                    # Confirm current public identity before fetching the explicitly pinned file.
                    identity = research.ResearchRequest(request.scope, request.task_id, request.request_id,
                                                        request.repository)
                    research.extract(identity, await get(identity.url), datetime.now(timezone.utc).isoformat())
                    raw = await get(request.url)
                snapshot = investigation.extract(request, raw)
                model_prompt = (followup.prompt(pending, [*pending.sources, snapshot]) if is_followup
                                else investigation.prompt(request, snapshot))
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)) as session:
                    async with session.post(self._semantic_planner_endpoint,
                                            json={"text": model_prompt, "n": 1},
                                            allow_redirects=False) as response:
                        if response.status != 200:
                            raise ValueError("Investigation model unavailable")
                        body = bytearray()
                        async for chunk in response.content.iter_chunked(4096):
                            body.extend(chunk)
                            if len(body) > 65536:
                                raise ValueError("Model response exceeds limit")
                        analysis = semantic.extract_response(bytes(body))
            except Exception:
                logger.warning("File investigation did not produce a complete assessment")
            if is_followup:
                state = await asyncio.to_thread(self._commitments.finish_followup, pending, raw, analysis)
                return f"Follow-up: {state}. Use commitment: followups {request.task_id} to inspect the result."
            state = await asyncio.to_thread(self._commitments.finish_investigation, request, raw, analysis)
            return f"Investigation: {state}. Use commitment: investigation {request.task_id} to inspect the result."

    async def _repository_research(self, payload: InputReceivedPayload, reason: str,
                                   private_dm: bool) -> str:
        if not private_dm:
            return "Repository research is available only in a verified one-to-one DM."
        if not self._research_enabled:
            return "Public repository research is disabled by the operator."
        if self._research_slots.locked():
            return "The research tool is busy. Retry with a new command."
        async with self._research_slots:
            request = await asyncio.to_thread(
                self._commitments.begin_research, channel_id=payload.channel_id,
                author_id=payload.author_id, message_id=payload.message_id,
                text=payload.user_input, private_dm=private_dm, participation_reason=reason,
            )
            if request is None:
                return "No new research request was recorded for an open commitment in this DM."
            raw = None
            try:
                import aiohttp
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15),
                                                  trust_env=False) as session:
                    async with session.get(request.url, allow_redirects=False, headers={
                        "Accept": "application/vnd.github+json",
                        "X-GitHub-Api-Version": "2022-11-28",
                        "User-Agent": "DeepThought-ReThought",
                    }) as response:
                        if response.status != 200:
                            raise ValueError("Public repository source unavailable")
                        body = bytearray()
                        async for chunk in response.content.iter_chunked(4096):
                            body.extend(chunk)
                            if len(body) > 65536:
                                raise ValueError("Source response exceeds limit")
                        raw = bytes(body)
            except Exception:
                logger.warning("Public repository research failed")
            ready = await asyncio.to_thread(
                self._commitments.finish_research, request, raw, datetime.now(timezone.utc).isoformat(),
            )
            if ready:
                return (f"Public repository snapshot saved. Use commitment: evidence {request.task_id} "
                        f"or commitment: propose {request.task_id} evidence to include it in planning.")
            return "No valid current public repository evidence was saved."

    async def _semantic_proposal(self, payload: InputReceivedPayload, reason: str,
                                 private_dm: bool) -> str:
        if not private_dm:
            return "Semantic planning is available only in a verified one-to-one DM."
        if not self._semantic_planner_endpoint:
            return "Semantic planning is disabled; an operator must configure DISCORD_PLANNER_ENDPOINT."
        if self._semantic_planner_slots.locked():
            return "The planner is busy. Please retry with a new command."
        async with self._semantic_planner_slots:
            request = await asyncio.to_thread(
                self._commitments.begin_proposal,
                channel_id=payload.channel_id, author_id=payload.author_id,
                message_id=payload.message_id, text=payload.user_input,
                participation_reason=reason, private_dm=private_dm,
            )
            if request is None:
                return "No new proposal request was recorded for an open commitment in this DM."
            async def generate(prompt: str) -> str:
                import aiohttp

                timeout = aiohttp.ClientTimeout(total=25)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(
                        self._semantic_planner_endpoint,
                        json={"text": prompt, "n": 1},
                        allow_redirects=False,
                    ) as response:
                        if response.status != 200:
                            raise ValueError("Planner backend rejected request")
                        body = bytearray()
                        async for chunk in response.content.iter_chunked(4096):
                            body.extend(chunk)
                            if len(body) > 65536:
                                raise ValueError("Planner response exceeds limit")
                        return semantic.extract_response(bytes(body))

            raw, review = await semantic.generate_reviewed(request, generate)
            ready = await asyncio.to_thread(self._commitments.finish_proposal, request, raw, review)
            if ready:
                status = "Critique saved." if review else "Critique unavailable; draft is unreviewed."
                return (f"Advisory draft saved. {status} Use commitment: proposal {request.task_id} "
                        f"or commitment: critique {request.task_id}. No execution authorized.")
            return "No valid current proposal was saved. No execution authorized."

    async def _handle_commitment_command(
        self, message: Any, payload: InputReceivedPayload, reason: str,
    ) -> None:
        # The inbound Discord channel is the only authorized destination.
        channel = getattr(message, "channel", None)
        if str(getattr(channel, "id", None)) != payload.channel_id or not callable(getattr(channel, "send", None)):
            return
        try:
            private_dm = verified_private_channel(channel, payload.channel_id, payload.author_id)
            if investigation.parse(payload.user_input) or followup.parse(payload.user_input):
                response = await self._investigate_file(payload, reason, private_dm)
                await channel.send(response)
                return
            if research.parse_command(payload.user_input):
                response = await self._repository_research(payload, reason, private_dm)
                await channel.send(response)
                return
            if semantic.parse_command(payload.user_input):
                response = await self._semantic_proposal(payload, reason, private_dm)
                if response:
                    await channel.send(response)
                return
            response = await asyncio.to_thread(
                self._commitments.execute,
                channel_id=payload.channel_id, author_id=payload.author_id,
                message_id=payload.message_id, text=payload.user_input,
                participation_reason=reason,
                private_dm=verified_private_channel(channel, payload.channel_id, payload.author_id),
            )
        except Exception:
            logger.exception("Commitment command could not be verified")
            response = "I couldn't verify that the commitment command succeeded."
        if response is not None:
            await channel.send(response)

    async def handle_discord_message(self, message: Any) -> str | None:
        """Publish human-authored Discord messages as INPUT_RECEIVED events."""

        payload = self.build_input_payload(message)
        if payload.author_is_bot:
            logger.debug("Ignoring bot-authored Discord message", extra={"author_id": payload.author_id})
            return None

        self._record_inbound_activity(channel_id=payload.channel_id, author_id=payload.author_id)
        decision = self._participation_decision(message, payload)
        self._participation_counts[decision.reason] += 1
        logger.debug("Discord participation decision: %s", decision.reason)
        channel = getattr(message, "channel", None)
        private_dm = verified_private_channel(channel, payload.channel_id, payload.author_id)
        natural_route = commitment_conversation.route(payload.user_input) if private_dm and not payload.attachments else None
        if private_dm and (natural_route is None or is_commitment_command(payload.user_input)):
            # Unrelated turns and explicit commands end the previous task focus.
            # Version ordering prevents delayed turns from clearing newer focus.
            try:
                await asyncio.to_thread(
                    self._commitments.clear_conversation_focus, channel_id=payload.channel_id,
                    author_id=payload.author_id, message_id=payload.message_id,
                )
            except Exception:
                logger.warning("Could not clear conversational task focus", exc_info=True)
        memory_action = memory_command(payload.user_input)
        if memory_action is not None:
            # Never forward inspection commands to memory/model providers.
            if decision.respond and decision.reason in ("addressed", "direct_message") and private_dm and not payload.attachments:
                if memory_action == "reset" or memory_action.startswith("confirm-reset "):
                    result = await asyncio.to_thread(
                        self._memory_reset.execute, channel_id=payload.channel_id, author_id=payload.author_id,
                        message_id=payload.message_id, action=memory_action, private_dm=True,
                        participation_reason=decision.reason,
                    )
                    response = result.text
                    if result.cleared:
                        self._conversation_state.clear(payload.channel_id)
                        for input_id, route in list(self._pending_routes.items()):
                            if route.channel_id == payload.channel_id and route.author_id == payload.author_id:
                                self._pending_routes.pop(input_id, None)
                else:
                    response = await asyncio.to_thread(
                        self._episode_inspector.inspect, channel_id=payload.channel_id,
                        author_id=payload.author_id, action=memory_action, private_dm=True,
                        participation_reason=decision.reason,
                    )
                await channel.send(response)
            return None
        if is_commitment_command(payload.user_input):
            # Commands are never forwarded to the model or memory providers.
            if decision.respond and decision.reason in ("addressed", "direct_message"):
                await self._handle_commitment_command(message, payload, decision.reason)
            return None
        if (decision.respond and decision.reason in ("addressed", "direct_message")
                and private_dm and natural_route is not None):
            try:
                response = await asyncio.to_thread(
                    self._commitments.converse, channel_id=payload.channel_id, author_id=payload.author_id,
                    message_id=payload.message_id, text=payload.user_input, private_dm=True,
                    participation_reason=decision.reason,
                )
            except Exception:
                logger.exception("Conversational commitment request failed")
                response = "I could not verify that the task request succeeded."
            if response is not None:
                await channel.send(response)
                return None
        if not self._publisher:
            logger.warning("DiscordGatewayService publisher unavailable; dropping conversation")
            return None
        payload.conversation_window = self._conversation_state.record_input(payload)
        if not decision.respond:
            return None
        payload.participation_reason = decision.reason
        if payload.conversation_window:
            recent_user_turns = [
                turn.get("text", "")
                for turn in payload.conversation_window[:-1]
                if turn.get("role") == "user" and isinstance(turn.get("text"), str)
            ]
            if recent_user_turns:
                payload.recent_turn_summary = " | ".join(recent_user_turns[-3:])
        if payload.input_id and payload.message_id:
            self._message_input_index[payload.message_id] = payload.input_id
            self._message_input_index.move_to_end(payload.message_id)
            while len(self._message_input_index) > 4096:
                self._message_input_index.popitem(last=False)

        if payload.input_id and payload.channel_id:
            self._pending_routes[payload.input_id] = _PendingRoute(
                channel_id=payload.channel_id,
                source_message_id=payload.message_id,
                thread_id=payload.thread_id,
                author_id=payload.author_id,
            )
            self._pending_routes.move_to_end(payload.input_id)
            while len(self._pending_routes) > 4096:
                self._pending_routes.popitem(last=False)

        envelope = EventEnvelope.build(
            subject=EventSubjects.INPUT_RECEIVED,
            payload=json.loads(payload.to_json()),
            producer=self.__class__.__name__,
            trace_id=str(uuid.uuid4()),
            causation_id=payload.input_id,
        )
        await self._publisher.publish(
            EventSubjects.INPUT_RECEIVED,
            envelope.__dict__,
            use_jetstream=True,
            timeout=10.0,
        )

        if payload.attachments:
            extract_payload = {
                "message_id": payload.message_id or payload.input_id or "",
                "user_id": payload.author_id or "unknown",
                "input_id": payload.input_id,
                "author_id": payload.author_id,
                "channel_id": payload.channel_id,
                "text": payload.user_input,
                "attachments": [attachment.__dict__ for attachment in payload.attachments],
            }
            extract_envelope = EventEnvelope.build(
                subject=EventSubjects.PERCEPTION_EXTRACT_REQUESTED,
                payload=extract_payload,
                producer=self.__class__.__name__,
                trace_id=str(uuid.uuid4()),
                causation_id=payload.input_id,
            )
            await self._publisher.publish(
                EventSubjects.PERCEPTION_EXTRACT_REQUESTED,
                extract_envelope.__dict__,
                use_jetstream=True,
                timeout=10.0,
            )
        return payload.input_id


    def _resolve_input_id(self, *, input_id: str | None = None, message_id: str | None = None) -> str | None:
        if input_id:
            return input_id
        if message_id:
            return self._message_input_index.get(message_id)
        return None

    async def _publish_discord_feedback(
        self,
        *,
        signal_type: str,
        signal: str,
        input_id: str | None = None,
        message_id: str | None = None,
        author_id: str | None = None,
        confidence: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self._publisher:
            return
        resolved_input_id = self._resolve_input_id(input_id=input_id, message_id=message_id)
        payload = DiscordFeedbackSignalPayload(
            signal_type=signal_type,
            signal=signal,
            input_id=resolved_input_id,
            message_id=message_id,
            author_id=author_id,
            confidence=max(0.0, min(1.0, float(confidence))),
            metadata=metadata or {},
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        envelope = EventEnvelope.build(
            subject=EventSubjects.DISCORD_FEEDBACK_SIGNAL,
            payload=json.loads(payload.to_json()),
            producer=self.__class__.__name__,
            trace_id=str(uuid.uuid4()),
            causation_id=resolved_input_id,
        )
        await self._publisher.publish(
            EventSubjects.DISCORD_FEEDBACK_SIGNAL,
            envelope.__dict__,
            use_jetstream=True,
            timeout=10.0,
        )

    async def handle_discord_reaction(self, reaction: Any, user: Any) -> None:
        message = getattr(reaction, "message", None)
        emoji = str(getattr(reaction, "emoji", ""))
        message_id = str(getattr(message, "id", "")) if message is not None and getattr(message, "id", None) is not None else None
        signal = rating_for_emoji(emoji)
        recipient = self._rating_recipients.get(message_id or "")
        actor_id = str(user.id) if getattr(user, "id", None) is not None else None
        channel_id = getattr(getattr(message, "channel", None), "id", None)
        if not signal or not recipient or recipient != (str(channel_id), actor_id):
            return
        await self._publish_discord_feedback(
            signal_type="scoped_rating",
            signal=signal,
            message_id=message_id,
            author_id=actor_id,
            confidence=1.0,
            metadata={"channel_id": recipient[0], "recipient_id": recipient[1],
                      "delivery_verified": True, "emoji": emoji},
        )

    async def handle_discord_message_edit(self, before: Any, after: Any) -> None:
        before_text = str(getattr(before, "content", ""))
        after_text = str(getattr(after, "content", ""))
        if before_text == after_text:
            return
        message_id = str(getattr(after, "id", "")) if getattr(after, "id", None) is not None else None
        await self._publish_discord_feedback(
            signal_type="message_edit",
            signal="edited",
            message_id=message_id,
            author_id=str(getattr(getattr(after, "author", None), "id", "")) if getattr(getattr(after, "author", None), "id", None) is not None else None,
            confidence=0.4,
            metadata={"before": before_text[:280], "after": after_text[:280]},
        )

    async def handle_discord_correction(self, message: Any, *, input_id: str | None = None) -> None:
        text = str(getattr(message, "content", "")).strip()
        if not text:
            return
        message_id = str(getattr(message, "id", "")) if getattr(message, "id", None) is not None else None
        await self._publish_discord_feedback(
            signal_type="explicit_correction",
            signal="corrected",
            input_id=input_id,
            message_id=message_id,
            author_id=str(getattr(getattr(message, "author", None), "id", "")) if getattr(getattr(message, "author", None), "id", None) is not None else None,
            confidence=0.9,
            metadata={"correction": text[:500]},
        )

    @asynccontextmanager
    async def _typing_scope(self, channel: _Channel, typing_seconds: float):
        if typing_seconds <= 0:
            yield
            return
        typing = getattr(channel, "typing", None)
        if callable(typing):
            async with typing():
                await self._sleep(typing_seconds)
                yield
            return
        await self._sleep(typing_seconds)
        yield

    async def _wait_for_cooldown(self, channel_id: str, author_id: str | None) -> list[str]:
        now = self._clock()
        keys = [f"channel:{channel_id}"]
        if author_id:
            keys.append(f"user:{author_id}")
        wait = 0.0
        for key in keys:
            deadline = self._cooldown_until.get(key, 0.0)
            if deadline <= now:
                self._cooldown_until.pop(key, None)
            else:
                self._cooldown_until.move_to_end(key)
                wait = max(wait, deadline - now)
        if wait > 0:
            await self._sleep(wait)
        return keys

    def _set_cooldown(self, keys: list[str], cooldown_seconds: float) -> None:
        until = self._clock() + cooldown_seconds
        for key in keys:
            _remember_bounded(self._cooldown_until, key, until, MAX_COOLDOWN_KEYS)

    @staticmethod
    def _parse_snowflake(value: str | None, *, label: str) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except TypeError:
            logger.warning("Invalid %s type: %s", label, value)
        except ValueError:
            logger.warning("Invalid %s: %s", label, value)
        return None

    async def _resolve_channel(self, channel_id: str, thread_id: str | None) -> _Channel | None:
        if self._discord_client is None:
            return None

        target_id = thread_id or channel_id
        target_snowflake = self._parse_snowflake(target_id, label="channel id")
        if target_snowflake is None:
            return None

        channel = self._discord_client.get_channel(target_snowflake)
        if channel is not None:
            return channel

        fetch_channel = getattr(self._discord_client, "fetch_channel", None)
        if callable(fetch_channel):
            try:
                return await fetch_channel(target_snowflake)
            except Exception:
                logger.warning("Channel %s not found via fetch_channel", target_id, exc_info=True)
                return None

        logger.warning("Channel %s not found", target_id)
        return None

    def _build_message_reference(
        self,
        *,
        reply_to_message_id: str | None,
        channel: _Channel,
        channel_id: str,
        thread_id: str | None,
    ) -> _MessageReferenceLike | None:
        reply_snowflake = self._parse_snowflake(reply_to_message_id, label="message id")
        if reply_snowflake is None:
            return None

        reference_channel = channel
        reference_target = thread_id or channel_id
        if thread_id and str(getattr(channel, "id", "")) != thread_id:
            resolved_channel_id = self._parse_snowflake(thread_id, label="thread id")
            if resolved_channel_id is not None:
                cached_thread = self._discord_client.get_channel(resolved_channel_id) if self._discord_client else None
                if cached_thread is not None:
                    reference_channel = cached_thread
        elif thread_id is None and str(getattr(channel, "id", "")) != channel_id:
            resolved_channel_id = self._parse_snowflake(channel_id, label="channel id")
            if resolved_channel_id is not None:
                cached_channel = self._discord_client.get_channel(resolved_channel_id) if self._discord_client else None
                if cached_channel is not None:
                    reference_channel = cached_channel

        get_partial_message = getattr(reference_channel, "get_partial_message", None)
        if not callable(get_partial_message):
            logger.warning("Channel %s cannot build partial message references", reference_target)
            return None

        partial_message = get_partial_message(reply_snowflake)
        to_reference = getattr(partial_message, "to_reference", None)
        if not callable(to_reference):
            logger.warning("Partial message for %s cannot create a message reference", reply_to_message_id)
            return None
        return to_reference(fail_if_not_exists=False)

    async def _send_channel_message(
        self,
        channel_id: str,
        *,
        content: str,
        reply_to_message_id: str | None,
        thread_id: str | None,
        author_id: str | None,
        interaction_metadata: dict[str, Any] | None,
    ) -> bool:
        if self._discord_client is None:
            logger.warning("Discord client unavailable; cannot forward ranked response")
            return False

        channel = await self._resolve_channel(channel_id, thread_id)
        if channel is None or str(getattr(channel, "id", "")) != (thread_id or channel_id):
            logger.warning("Discord destination unavailable or mismatched; no message sent")
            return False

        decision = self._interaction_policy.decide(
            message_text=content,
            channel_pace=self._estimate_channel_pace(channel_id),
            familiarity=self._estimate_familiarity(channel_id, author_id),
            metadata=interaction_metadata,
        )
        cooldown_keys = await self._wait_for_cooldown(channel_id, author_id)
        if decision.delay_seconds > 0:
            await self._sleep(decision.delay_seconds)

        send_kwargs: dict[str, Any] = {}
        reference = self._build_message_reference(
            reply_to_message_id=reply_to_message_id,
            channel=channel,
            channel_id=channel_id,
            thread_id=thread_id,
        )
        if reference is not None:
            send_kwargs["reference"] = reference
        async with self._typing_scope(channel, decision.typing_seconds):
            sent_message = await channel.send(content, **send_kwargs)
        actual_channel_id = str(channel.id)
        sent_id = getattr(sent_message, "id", None)
        bot_id = getattr(getattr(self._discord_client, "user", None), "id", None)
        if sent_id is not None:
            self._sent_message_ids[str(sent_id)] = actual_channel_id
            self._sent_message_ids.move_to_end(str(sent_id))
            while len(self._sent_message_ids) > 4096:
                self._sent_message_ids.popitem(last=False)
            if author_id:
                self._rating_recipients[str(sent_id)] = (actual_channel_id, author_id)
                self._rating_recipients.move_to_end(str(sent_id))
                while len(self._rating_recipients) > 4096:
                    self._rating_recipients.popitem(last=False)
        self._conversation_state.record_assistant(
            channel_id=actual_channel_id, text=content,
            message_id=str(sent_id) if sent_id is not None else None,
            author_id=str(bot_id) if bot_id is not None else None,
            thread_id=thread_id,
        )
        self._participation.record_reply(actual_channel_id, author_id, self._clock())
        self._set_cooldown(cooldown_keys, decision.cooldown_seconds)
        return True


    def _collect_policy_artifacts(self, payload: ResponseRankedPayload) -> list[dict[str, Any]]:
        artifacts: list[dict[str, Any]] = []
        for candidate in payload.candidates or []:
            metadata = candidate.safety_metadata if isinstance(candidate.safety_metadata, dict) else {}
            cand_artifacts = metadata.get("policy_artifacts")
            if isinstance(cand_artifacts, list):
                artifacts.extend(item for item in cand_artifacts if isinstance(item, dict))
        return artifacts

    async def _publish_egress_escalation(
        self,
        *,
        payload: ResponseRankedPayload,
        decision_reason: str,
        decision_action: str,
    ) -> None:
        if not self._publisher:
            return
        escalation_payload = {
            "input_id": payload.input_id,
            "channel_id": payload.channel_id,
            "author_id": payload.author_id,
            "response_source": payload.source,
            "confidence": payload.confidence,
            "decision_action": decision_action,
            "decision_reason": decision_reason,
            "policy_version": self._policy_engine.VERSION,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        await publish_enveloped(
            self._publisher,
            subject="dtr.telemetry.egress_policy.v1",
            payload=escalation_payload,
            producer=self.__class__.__name__,
            use_jetstream=True,
            timeout=10.0,
        )

    def _complete_input(self, input_id: str | None) -> None:
        if input_id:
            self._pending_routes.pop(input_id, None)
            self._terminal_inputs[input_id] = None
            self._terminal_inputs.move_to_end(input_id)
            while len(self._terminal_inputs) > 4096:
                self._terminal_inputs.popitem(last=False)

    async def _handle_ranked_response(self, msg: Msg) -> None:
        action = "ack"
        inflight_id = None
        try:
            data = json.loads(msg.data.decode())
            if not isinstance(data, dict):
                raise ValueError("ResponseRanked payload must be a dict")
            decoded_payload, _meta = decode_payload_or_envelope(EventSubjects.RESPONSE_RANKED, data)
            payload = ResponseRankedPayload.from_dict(decoded_payload)
            input_id = payload.input_id
            if input_id and input_id in self._terminal_inputs:
                return await msg.ack()
            if input_id and input_id in self._delivery_inflight:
                return await msg.nak()
            route = self._pending_routes.get(input_id or "")
            if route is None and not self._allow_untracked_responses:
                logger.warning("Discarding ranked response without a pending Discord route")
                return await msg.ack()
            if route and (
                (payload.channel_id is not None and payload.channel_id != route.channel_id)
                or (payload.thread_id is not None and payload.thread_id != route.thread_id)
                or (payload.author_id is not None and payload.author_id != route.author_id)
                or (payload.reply_to_message_id is not None and payload.reply_to_message_id != route.source_message_id)
            ):
                logger.warning("Rejecting mismatched ranked response route for %s", input_id)
                return await msg.ack()
            if payload.disposition == "abstain":
                self._complete_input(input_id)
                return await msg.ack()
            if not payload.final_response:
                raise ValueError("final_response is required")
            if input_id:
                self._delivery_inflight.add(input_id)
                inflight_id = input_id

            policy_artifacts = self._collect_policy_artifacts(payload)
            egress_decision = self._policy_engine.evaluate_egress(
                content=payload.final_response,
                confidence=payload.confidence,
                policy_artifacts=policy_artifacts,
            )
            if not egress_decision.allowed:
                await self._publish_egress_escalation(
                    payload=payload,
                    decision_reason=egress_decision.reason,
                    decision_action=egress_decision.action,
                )
                self._complete_input(input_id)
                action = "ack"
                return await msg.ack()

            route = self._pending_routes.get(payload.input_id or "") if payload.input_id else None
            channel_id = route.channel_id if route else payload.channel_id
            reply_to_message_id = route.source_message_id if route else payload.reply_to_message_id
            thread_id = route.thread_id if route else payload.thread_id
            author_id = route.author_id if route else payload.author_id
            if not channel_id:
                logger.warning("No channel mapping found for ranked response input_id=%s", payload.input_id)
            else:
                sent = await self._send_channel_message(
                    channel_id,
                    content=payload.final_response,
                    reply_to_message_id=reply_to_message_id,
                    thread_id=thread_id,
                    author_id=author_id,
                    interaction_metadata=payload.interaction_policy,
                )
                if sent:
                    self._complete_input(payload.input_id)
                elif hasattr(msg, "nak") and callable(msg.nak):
                    action = "nak"
                else:
                    action = "ack"
        except json.JSONDecodeError:
            logger.error("Invalid ranked response payload", exc_info=True)
            action = "nak"
        except ValueError:
            logger.error("Invalid ranked response payload", exc_info=True)
            action = "nak"
        except Exception:
            logger.error("Failed to handle ranked response", exc_info=True)
            action = "nak"

        finally:
            if inflight_id:
                self._delivery_inflight.discard(inflight_id)

        if action == "nak" and hasattr(msg, "nak") and callable(msg.nak):
            await msg.nak()
        elif hasattr(msg, "ack") and callable(msg.ack):
            await msg.ack()
