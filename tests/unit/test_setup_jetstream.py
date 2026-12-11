import asyncio
import importlib.util
from types import SimpleNamespace

import pytest

try:
    spec = importlib.util.find_spec("nats")
except Exception:
    spec = None
if spec is None:
    pytest.skip("nats not installed", allow_module_level=True)

import setup_jetstream as sj


class DummyStream(SimpleNamespace):
    pass


class DummyJetStream:
    def __init__(self, add_error: bool = False):
        self.add_called = False
        self.update_called = False
        self.add_error = add_error
        self.last_config = None
        self.configs = {}

    async def add_stream(self, config):
        self.add_called = True
        self.last_config = config
        self.configs[config.name] = config
        if self.add_error:
            raise Exception("exists")
        return DummyStream(config=config)

    async def update_stream(self, config):
        self.update_called = True
        self.last_config = config
        self.configs[config.name] = config
        return DummyStream(config=config)


    async def add_consumer(self, stream, config):
        return SimpleNamespace()


class DummyNATS:
    def __init__(self, js: DummyJetStream):
        self._js = js
        self.connected = False
        self.drain_called = False

    async def connect(self, servers):
        self.connected = True

    def jetstream(self):
        return self._js

    async def drain(self):
        self.drain_called = True
        self.connected = False

    @property
    def is_connected(self):
        return self.connected


@pytest.mark.asyncio
async def test_setup_creates_stream(monkeypatch):
    js = DummyJetStream()
    nats = DummyNATS(js)
    monkeypatch.setattr(sj, "check_nats_server_running", lambda url=sj.NATS_URL: True)
    monkeypatch.setattr(sj, "NATS", lambda: nats)

    await sj.setup_jetstream()

    assert js.add_called
    assert not js.update_called
    assert nats.drain_called


@pytest.mark.asyncio
async def test_setup_creates_stream_config(monkeypatch):
    js = DummyJetStream()
    nats = DummyNATS(js)
    monkeypatch.setattr(sj, "check_nats_server_running", lambda url=sj.NATS_URL: True)
    monkeypatch.setattr(sj, "NATS", lambda: nats)

    await sj.setup_jetstream()

    assert js.last_config is not None
    assert js.configs["deepthought_events"].subjects == sj.GENERAL_SUBJECTS
    assert js.configs["PERCEPTION"].subjects == ["dtr.perception.>"]


@pytest.mark.asyncio
async def test_setup_updates_existing_stream(monkeypatch):
    js = DummyJetStream(add_error=True)
    nats = DummyNATS(js)
    monkeypatch.setattr(sj, "check_nats_server_running", lambda url=sj.NATS_URL: True)
    monkeypatch.setattr(sj, "NATS", lambda: nats)

    await sj.setup_jetstream()

    assert js.add_called
    assert js.update_called
    assert nats.drain_called


@pytest.mark.asyncio
async def test_setup_updates_stream_config(monkeypatch):
    js = DummyJetStream(add_error=True)
    nats = DummyNATS(js)
    monkeypatch.setattr(sj, "check_nats_server_running", lambda url=sj.NATS_URL: True)
    monkeypatch.setattr(sj, "NATS", lambda: nats)

    await sj.setup_jetstream()

    assert js.last_config is not None
    assert js.configs["deepthought_events"].subjects == sj.GENERAL_SUBJECTS
    assert js.configs["PERCEPTION"].subjects == ["dtr.perception.>"]


@pytest.mark.asyncio
async def test_setup_connection_failure(monkeypatch):
    class FailingNATS(DummyNATS):
        async def connect(self, servers):
            raise sj.TimeoutError()

    js = DummyJetStream()
    nats = FailingNATS(js)
    monkeypatch.setattr(sj, "check_nats_server_running", lambda url=sj.NATS_URL: True)
    monkeypatch.setattr(sj, "NATS", lambda: nats)

    with pytest.raises(sj.JetStreamSetupError) as excinfo:
        await sj.setup_jetstream()

    assert isinstance(excinfo.value.__cause__, sj.TimeoutError)


@pytest.mark.asyncio
async def test_setup_stream_creation_failure(monkeypatch):
    class ErrorJetStream(DummyJetStream):
        async def add_stream(self, config):
            raise Exception("boom")

        async def update_stream(self, config):
            raise Exception("kaboom")

    js = ErrorJetStream()
    nats = DummyNATS(js)
    monkeypatch.setattr(sj, "check_nats_server_running", lambda url=sj.NATS_URL: True)
    monkeypatch.setattr(sj, "NATS", lambda: nats)

    with pytest.raises(sj.JetStreamSetupError) as excinfo:
        await sj.setup_jetstream()

    assert isinstance(excinfo.value.__cause__, Exception)


@pytest.mark.asyncio
async def test_setup_jetstream_unavailable(monkeypatch):
    monkeypatch.setattr(sj, "check_nats_server_running", lambda url=sj.NATS_URL: False)

    def fail():
        raise AssertionError("NATS() should not be called")

    monkeypatch.setattr(sj, "NATS", fail)

    with pytest.raises(sj.JetStreamSetupError):
        await sj.setup_jetstream()
