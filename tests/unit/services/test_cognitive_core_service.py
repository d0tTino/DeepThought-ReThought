#! /usr/bin/env python
# ruff: noqa: E402

import importlib.machinery
import sys
import types
from types import SimpleNamespace

import pytest

pytest.importorskip("aiosqlite")

fake_pyd = types.ModuleType("pydantic")
fake_pyd.AnyUrl = str
fake_pyd.ValidationError = Exception
fake_pyd.Field = lambda default=None, **kwargs: default
fake_pyd.__spec__ = importlib.machinery.ModuleSpec("pydantic", loader=None)
sys.modules.setdefault("pydantic", fake_pyd)
fake_ps = types.ModuleType("pydantic_settings")


fake_prom = types.ModuleType("prometheus_client")


class _Metric:
    def labels(self, **kwargs):
        return self

    def inc(self, *args, **kwargs):
        pass

    def observe(self, *args, **kwargs):
        pass


fake_prom.Counter = lambda *a, **k: _Metric()
fake_prom.Histogram = lambda *a, **k: _Metric()
fake_prom.REGISTRY = SimpleNamespace(_names_to_collectors={})
sys.modules.setdefault("prometheus_client", fake_prom)
sys.modules.setdefault("faiss", types.ModuleType("faiss"))
sys.modules.setdefault("numpy", types.ModuleType("numpy"))
torch_mod = types.ModuleType("torch")


class _NoGrad:
    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc, tb):
        pass


torch_mod.no_grad = lambda: _NoGrad()
torch_mod.softmax = lambda t, dim=-1: t
sys.modules.setdefault("torch", torch_mod)
tb_mod = types.ModuleType("textblob")
tb_mod.TextBlob = lambda text: types.SimpleNamespace(sentiment=types.SimpleNamespace(polarity=0.0))
sys.modules.setdefault("textblob", tb_mod)
tf_mod = types.ModuleType("transformers")
tf_mod.AutoTokenizer = type("AutoTokenizer", (), {"from_pretrained": classmethod(lambda cls, p: cls())})
tf_mod.AutoModelForSequenceClassification = type(
    "AutoModelForSequenceClassification",
    (),
    {
        "from_pretrained": classmethod(lambda cls, p: cls()),
        "__call__": lambda self, **k: types.SimpleNamespace(logits=[[0, 0, 0]]),
    },
)
sys.modules.setdefault("transformers", tf_mod)
fake_nats = types.ModuleType("nats")
fake_nats.__spec__ = importlib.machinery.ModuleSpec("nats", loader=None)
fake_nats.aio = types.ModuleType("aio")
client_mod = types.ModuleType("client")
setattr(client_mod, "Client", object)
fake_nats.aio.client = client_mod
msg_mod = types.ModuleType("msg")
setattr(msg_mod, "Msg", object)
fake_nats.aio.msg = msg_mod
fake_nats.js = types.ModuleType("js")
js_client_mod = types.ModuleType("client")
setattr(js_client_mod, "JetStreamContext", object)
fake_nats.js.client = js_client_mod
err_mod = types.ModuleType("errors")
setattr(err_mod, "Error", Exception)
setattr(err_mod, "TimeoutError", Exception)
fake_nats.errors = err_mod
sys.modules.setdefault("nats", fake_nats)
sys.modules.setdefault("nats.aio", fake_nats.aio)
sys.modules.setdefault("nats.aio.client", client_mod)
sys.modules.setdefault("nats.aio.msg", msg_mod)
sys.modules.setdefault("nats.js", fake_nats.js)
sys.modules.setdefault("nats.js.client", js_client_mod)
sys.modules.setdefault("nats.errors", err_mod)

pp_mod = types.ModuleType("pyperplan")
pp_pddl = types.ModuleType("pddl")
pp_parser = types.ModuleType("parser")
setattr(pp_parser, "Parser", object)
pp_pddl.parser = pp_parser
pp_mod.pddl = pp_pddl
pp_planner = types.ModuleType("planner")
setattr(pp_planner, "_ground", lambda *a, **k: None)
pp_mod.planner = pp_planner
pp_search = types.ModuleType("search")
setattr(pp_search, "breadth_first_search", lambda *a, **k: None)
pp_mod.search = pp_search
sys.modules.setdefault("pyperplan", pp_mod)
sys.modules.setdefault("pyperplan.pddl", pp_pddl)
sys.modules.setdefault("pyperplan.pddl.parser", pp_parser)
sys.modules.setdefault("pyperplan.planner", pp_planner)
sys.modules.setdefault("pyperplan.search", pp_search)

planning_stub = types.ModuleType("planning_service")
setattr(planning_stub, "PlanningService", object)
reasoning_stub = types.ModuleType("reasoning_service")
setattr(reasoning_stub, "ReasoningService", object)
sys.modules.setdefault("deepthought.services.planning_service", planning_stub)
sys.modules.setdefault("deepthought.services.reasoning_service", reasoning_stub)


class DummyBase:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


fake_ps.BaseSettings = DummyBase
fake_ps.SettingsConfigDict = dict
sys.modules.setdefault("pydantic_settings", fake_ps)

import importlib.util
import json
import pathlib

import pytest

SRC = pathlib.Path(__file__).resolve().parents[3] / "src"
deep_pkg = types.ModuleType("deepthought")
deep_pkg.__path__ = [str(SRC / "deepthought")]
deep_pkg.__spec__ = importlib.machinery.ModuleSpec("deepthought", loader=None, is_package=True)
services_pkg = types.ModuleType("deepthought.services")
services_pkg.__path__ = [str(SRC / "deepthought" / "services")]
services_pkg.__spec__ = importlib.machinery.ModuleSpec("deepthought.services", loader=None, is_package=True)
sys.modules.setdefault("deepthought", deep_pkg)
sys.modules.setdefault("deepthought.services", services_pkg)
spec = importlib.util.spec_from_file_location(
    "deepthought.services.cognitive_core_service", SRC / "deepthought/services/cognitive_core_service.py"
)
cognitive_core_service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cognitive_core_service)
sys.modules.setdefault("deepthought.services.cognitive_core_service", cognitive_core_service)
from deepthought.config import Settings
from deepthought.eda.events import (
    EventSubjects,
    InputReceivedPayload,
    PerceptionEmbeddingsPayload,
)
from deepthought.services.cognitive_core_service import CognitiveCoreService


class DummyNATS:
    def __init__(self):
        self.is_connected = True


class DummyJS:
    pass


class DummyPublisher:
    def __init__(self, *args, **kwargs):
        self.published = []

    async def publish(self, subject, payload, use_jetstream=True, timeout=10.0):
        self.published.append((subject, payload))
        return SimpleNamespace(seq=1, stream="test")


class DummySubscriber:
    async def subscribe(self, *args, **kwargs):
        pass

    async def unsubscribe_all(self):
        pass


class DummyMemory:
    def __init__(self):
        self.interactions = []

    def store_interaction(self, text):
        self.interactions.append(text)

    def retrieve_context(self, prompt: str):
        return self.interactions[-3:]


class DummyDB:
    def __init__(self):
        self.memories_by_user = {}
        self.memory_user_ids = []
        self.interactions = 0
        self.interaction_user_ids = []
        self.affinity = 0.0
        self.affinity_user_ids = []
        self.perceptions = []
        self.multimodal_memories = []
        self.discord_episodes = {}

    async def store_memory(self, user_id, memory, topic="", sentiment_score=None):
        self.memory_user_ids.append(user_id)
        if topic == "social_perception":
            self.perceptions.append(json.loads(memory))
        else:
            self.memories_by_user.setdefault(str(user_id), []).append(memory)

    async def log_interaction(self, user_id, target_id=None, sentiment_score=None):
        self.interaction_user_ids.append(user_id)
        self.interactions += 1

    async def adjust_affinity(self, user_id, delta):
        self.affinity_user_ids.append(user_id)
        self.affinity += delta

    async def recall_user(self, user_id, limit=None):
        memories = list(reversed(self.memories_by_user.get(str(user_id), [])))
        if limit is not None:
            memories = memories[: int(limit)]
        return [("", m) for m in memories]

    async def store_discord_episode(self, **row):
        self.discord_episodes.setdefault((row["scope"], row["input_id"]), row)

    async def recall_discord_episodes(self, scope, *, limit=256):
        return [
            row for row in reversed(list(self.discord_episodes.values()))
            if row["scope"] == scope
        ][:limit]

    async def store_multimodal_memory(self, payload):
        self.multimodal_memories = [p for p in self.multimodal_memories if p.get("input_id") != payload.get("input_id")]
        self.multimodal_memories.append(payload)

    async def recall_multimodal_memories(self, user_id, *, channel_id=None, limit=None):
        rows = [
            row for row in reversed(self.multimodal_memories)
            if str(row.get("user_id")) == str(user_id) and (channel_id is None or row.get("channel_id") in {None, channel_id})
        ]
        if limit is not None:
            rows = rows[: int(limit)]
        return rows

    async def close(self):
        pass


class DummyMsg:
    def __init__(self, data):
        self.data = data.encode()
        self.acked = False

    async def ack(self):
        self.acked = True


@pytest.mark.asyncio
async def test_handle_input_stores_and_publishes(monkeypatch):
    memory = DummyMemory()
    db = DummyDB()
    monkeypatch.setattr(
        CognitiveCoreService,
        "_publisher",
        DummyPublisher(DummyNATS(), DummyJS()),
        raising=False,
    )
    monkeypatch.setattr(CognitiveCoreService, "_subscriber", DummySubscriber(), raising=False)
    settings = Settings()
    service = CognitiveCoreService(DummyNATS(), DummyJS(), settings, memory=memory, db=db)
    service._publisher = DummyPublisher()
    service._subscriber = DummySubscriber()

    payload = InputReceivedPayload(user_input="hello", input_id="x")
    msg = DummyMsg(payload.to_json())
    await service._handle_input(msg)

    assert msg.acked
    assert memory.interactions == ["hello"]
    assert db.memories_by_user == {"anonymous": ["hello"]}
    assert db.perceptions == []
    assert db.affinity == pytest.approx(0.0)
    subject, sent_payload = service._publisher.published[0]
    assert subject == EventSubjects.MEMORY_RETRIEVED
    assert sent_payload["payload"]["input_id"] == "x"
    assert "[durable_user_facts] hello" in sent_payload["payload"]["retrieved_knowledge"]["facts"]
    assert sent_payload["payload"]["retrieved_knowledge"]["layers"]["recent_episodic_turns"] == ["user: hello"]
    assert service._graph_memory.retrieve_user_evidence("anonymous", limit=5)


@pytest.mark.asyncio
async def test_handle_input_prefers_payload_user_id_over_header():
    memory = DummyMemory()
    db = DummyDB()
    service = CognitiveCoreService(DummyNATS(), DummyJS(), Settings(), memory=memory, db=db)
    service._publisher = DummyPublisher()
    service._subscriber = DummySubscriber()

    msg = DummyMsg(json.dumps({"user_input": "hello", "input_id": "x", "user_id": "payload-user"}))
    msg.headers = {"user_id": "header-user"}

    await service._handle_input(msg)

    assert msg.acked
    assert db.memory_user_ids == ["payload-user"]
    assert db.interaction_user_ids == []
    assert db.affinity_user_ids == []


@pytest.mark.asyncio
async def test_handle_input_uses_header_user_id_then_anonymous():
    memory = DummyMemory()
    db = DummyDB()
    service = CognitiveCoreService(DummyNATS(), DummyJS(), Settings(), memory=memory, db=db)
    service._publisher = DummyPublisher()
    service._subscriber = DummySubscriber()

    payload_with_header = InputReceivedPayload(user_input="hello", input_id="x")
    msg_with_header = DummyMsg(payload_with_header.to_json())
    msg_with_header.headers = {"user_id": "header-user"}
    await service._handle_input(msg_with_header)

    payload_without_user = InputReceivedPayload(user_input="hi", input_id="y")
    msg_without_user = DummyMsg(payload_without_user.to_json())
    await service._handle_input(msg_without_user)

    assert msg_with_header.acked
    assert msg_without_user.acked
    assert db.interaction_user_ids == []
    assert db.affinity_user_ids == []


@pytest.mark.asyncio
async def test_handle_input_reuses_earlier_user_preferences_in_later_context():
    memory = DummyMemory()
    db = DummyDB()
    service = CognitiveCoreService(DummyNATS(), DummyJS(), Settings(), memory=memory, db=db)
    service._top_k = 8
    service._publisher = DummyPublisher()
    service._subscriber = DummySubscriber()

    first = DummyMsg(json.dumps({"user_input": "My favorite drink is tea", "input_id": "turn-1", "user_id": "u-pref"}))
    second = DummyMsg(json.dumps({"user_input": "What should I have this evening?", "input_id": "turn-2", "user_id": "u-pref"}))

    await service._handle_input(first)
    await service._handle_input(second)

    assert first.acked and second.acked
    _, payload = service._publisher.published[-1]
    facts = payload["payload"]["retrieved_knowledge"]["facts"]
    assert any("favorite: tea" in fact for fact in facts)


@pytest.mark.asyncio
async def test_handle_input_does_not_cross_contaminate_users():
    memory = DummyMemory()
    db = DummyDB()
    service = CognitiveCoreService(DummyNATS(), DummyJS(), Settings(), memory=memory, db=db)
    service._top_k = 8
    service._publisher = DummyPublisher()
    service._subscriber = DummySubscriber()

    user_a = DummyMsg(json.dumps({"user_input": "My favorite drink is tea", "input_id": "turn-a1", "user_id": "user-a"}))
    user_b = DummyMsg(json.dumps({"user_input": "What should I have this evening?", "input_id": "turn-b1", "user_id": "user-b"}))

    await service._handle_input(user_a)
    await service._handle_input(user_b)

    assert user_a.acked and user_b.acked
    _, user_b_payload = service._publisher.published[-1]
    facts = user_b_payload["payload"]["retrieved_knowledge"]["facts"]
    assert not any("favorite: tea" in fact for fact in facts)


@pytest.mark.asyncio
async def test_handle_input_returns_stable_retrieval_layers():
    memory = DummyMemory()
    db = DummyDB()
    service = CognitiveCoreService(DummyNATS(), DummyJS(), Settings(), memory=memory, db=db)
    service._publisher = DummyPublisher()
    service._subscriber = DummySubscriber()

    msg = DummyMsg(
        json.dumps(
            {
                "user_input": "Can you continue?",
                "input_id": "x-layered",
                "user_id": "u1",
                "channel_id": "c1",
                "thread_id": "t1",
                "conversation_window": [
                    {"role": "user", "text": "Earlier question", "author_id": "u1", "timestamp": "2026-03-18T00:00:00+00:00"},
                    {"role": "assistant", "text": "Earlier answer", "author_id": "bot", "timestamp": "2026-03-18T00:00:01+00:00"},
                    {"role": "user", "text": "Can you continue?", "author_id": "u1", "timestamp": "2026-03-18T00:00:02+00:00"},
                ],
                "recent_turn_summary": "Earlier question | Earlier answer",
            }
        )
    )

    await service._handle_input(msg)

    _, payload = service._publisher.published[-1]
    layers = payload["payload"]["retrieved_knowledge"]["layers"]
    assert list(layers) == [
        "recent_episodic_turns",
        "durable_user_facts",
        "topic_entity_memory",
        "channel_thread_continuity",
    ]
    assert layers["recent_episodic_turns"] == ["user: Earlier question", "assistant: Earlier answer"]
    assert payload["payload"]["retrieved_knowledge"]["retrieval_policy"]["recent_turns"] == 4
    assert "recent summary: Earlier question | Earlier answer" in layers["channel_thread_continuity"][0]


class DummyStore:
    def __init__(self) -> None:
        self.upserts: list = []

    def upsert_vectors(self, vectors, ids, metadatas=None):
        self.upserts.append((list(vectors), list(ids)))


class DummyGraph:
    def __init__(self) -> None:
        self.queries: list = []

    def query_subgraph(self, query, params):
        self.queries.append((query, params))

    def merge_entity(self, name):
        pass


class DummyMem2:
    def __init__(self):
        self._store = DummyStore()
        self.graph_backend = DummyGraph()


@pytest.mark.asyncio
async def test_handle_embeddings_upserts(monkeypatch):
    memory = DummyMem2()
    db = DummyDB()
    service = CognitiveCoreService(DummyNATS(), DummyJS(), Settings(), memory=memory, db=db)
    service._publisher = DummyPublisher()
    service._subscriber = DummySubscriber()
    payload = PerceptionEmbeddingsPayload(
        message_id="m1",
        user_id="u",
        fused=[[0.1, 0.2]],
        spans=[],
        modality_mask={},
        by_modality={},

    )
    msg = DummyMsg(payload.to_json())
    await service._handle_embeddings(msg)
    assert msg.acked
    assert memory._store.upserts == [([[0.1, 0.2]], ["m1:0"])]
    assert len(memory.graph_backend.queries) == 0


@pytest.mark.asyncio
async def test_handle_input_persists_and_retrieves_multimodal_memories():
    memory = DummyMemory()
    db = DummyDB()
    service = CognitiveCoreService(DummyNATS(), DummyJS(), Settings(), memory=memory, db=db)
    service._top_k = 8
    service._publisher = DummyPublisher()
    service._subscriber = DummySubscriber()

    first = DummyMsg(json.dumps({
        "user_input": "here is a photo",
        "input_id": "img-1",
        "user_id": "u-mm",
        "channel_id": "c-mm",
        "attachments": [{"url": "https://example.test/cat.png", "content_type": "image/png", "filename": "cat.png"}],
    }))
    second = DummyMsg(json.dumps({
        "user_input": "what did I send earlier?",
        "input_id": "img-2",
        "user_id": "u-mm",
        "channel_id": "c-mm",
    }))

    await service._handle_input(first)
    await service._handle_input(second)

    assert first.acked and second.acked
    assert db.multimodal_memories[0]["input_id"] == "img-1"
    assert db.multimodal_memories[0]["observations"][0]["summary"] == "user posted image attachment"
    _, payload = service._publisher.published[-1]
    retrieved = payload["payload"]["retrieved_knowledge"]
    assert any("multimodal summary:" in fact for fact in retrieved["facts"])
    assert any("multimodal image event: user posted image attachment" in fact for fact in retrieved["facts"])
    assert retrieved["multimodal_memories"][0]["input_id"] == "img-1"


@pytest.mark.asyncio
async def test_discord_durable_recall_is_channel_and_user_scoped():
    memory = DummyMemory()
    memory.interactions.append("legacy private marker")
    db = DummyDB()
    await db.store_memory("alice", "legacy SQL marker")
    service = CognitiveCoreService(DummyNATS(), DummyJS(), Settings(), memory=memory, db=db)
    service._top_k = 8
    service._publisher = DummyPublisher()

    async def send(text, input_id, author_id, channel_id):
        msg = DummyMsg(json.dumps({
            "user_input": text, "input_id": input_id, "author_id": author_id,
            "channel_id": channel_id, "message_id": input_id,
        }))
        await service._handle_input(msg)
        assert msg.acked
        return json.dumps(service._publisher.published[-1][1]["payload"]["retrieved_knowledge"])

    await send("private DM marker", "a1", "alice", "dm")
    await send("public channel marker", "a2", "alice", "public")
    same = await send("remember?", "a3", "alice", "public")
    assert "public channel marker" in same
    assert "private DM marker" not in same
    assert "legacy private marker" not in same
    assert "legacy SQL marker" not in same

    different_user = await send("remember?", "b1", "bob", "public")
    assert "public channel marker" not in different_user
    other_channel = await send("remember?", "a4", "alice", "other")
    assert "public channel marker" not in other_channel
    missing_scope = await send("remember?", "a5", "alice", None)
    assert "private DM marker" not in missing_scope
    assert memory.interactions == ["legacy private marker"]


def test_discord_memory_keys_are_unambiguous():
    from deepthought.services.memory_scope import channel_memory_key

    assert channel_memory_key("a:b", "c") != channel_memory_key("a", "b:c")
    assert channel_memory_key(None, "alice") is None
    assert channel_memory_key("public", None) is None
