"""Scoped reset and replay guard against actual SQLite transactions."""
import sqlite3
from deepthought.services.discord_memory_reset import MemoryReset, SCHEMA, INSERT_EPISODE, version
from deepthought.services.memory_scope import channel_memory_key
from deepthought.memory import durable_reports as durable
from deepthought.services.discord_episode_policy import command


def create(path):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE discord_memory_episodes(scope TEXT,input_id TEXT,text TEXT,observed_at TEXT,salience REAL,PRIMARY KEY(scope,input_id))")
        db.execute(durable.SCHEMA)
        db.execute(SCHEMA)


def add(path, scope, source, input_id="one"):
    with sqlite3.connect(path) as db:
        cursor = db.execute(INSERT_EPISODE,(scope,input_id,"My favorite drink is tea","2026-12-10T00:00:00Z",1,scope,version(source)))
        if cursor.rowcount == 1:
            for sql, args in durable.statements(scope,input_id,"My favorite drink is tea","2026-12-10T00:00:00Z"):
                db.execute(sql,args)
        return cursor.rowcount


def counts(path, scope):
    with sqlite3.connect(path) as db:
        return tuple(db.execute(f"SELECT COUNT(*) FROM {table} WHERE scope=?", (scope,)).fetchone()[0]
                     for table in ("discord_memory_episodes","discord_durable_reports"))


def ask(reset, action, mid, **changes):
    args=dict(channel_id="123",author_id="456",message_id=str(mid),action=action,
              private_dm=True,participation_reason="direct_message",now=100)
    args.update(changes)
    return reset.execute(**args)


def test_reset_requires_explicit_confirmation_and_affects_only_exact_scope(tmp_path):
    path=tmp_path/"memory.sqlite"
    create(path)
    scope=channel_memory_key("123","456")
    other=channel_memory_key("123","789")
    add(path,scope,"10")
    add(path,other,"10")
    reset=MemoryReset(path,enabled=True)
    assert not ask(reset,"reset",20).cleared
    assert add(path,scope,None,"unversioned-before-confirm")==1
    assert counts(path,scope)==(2,1)
    assert not ask(reset,"confirm-reset 20",21,author_id="789").cleared
    assert not ask(reset,"confirm-reset 20",21,private_dm=False).cleared
    assert ask(reset,"confirm-reset 20",22).cleared
    assert counts(path,scope)==(0,0)
    assert counts(path,other)==(1,1)
    assert not ask(reset,"confirm-reset 20",23).cleared


def test_delayed_and_unversioned_events_cannot_recreate_reset_text(tmp_path):
    path=tmp_path/"memory.sqlite"
    create(path)
    scope=channel_memory_key("123","456")
    add(path,scope,"10")
    reset=MemoryReset(path,enabled=True)
    ask(reset,"reset",20)
    assert ask(reset,"confirm-reset 20",22).cleared
    for source in ("10","22",None,"not-an-id"):
        assert add(path,scope,source,"replayed")==0
    assert counts(path,scope)==(0,0)
    assert add(path,scope,"23","fresh")==1
    assert counts(path,scope)==(1,1)
    assert not ask(MemoryReset(path,enabled=True),"confirm-reset 20",24).cleared


def test_expired_superseded_and_disabled_requests(tmp_path):
    path=tmp_path/"memory.sqlite"
    create(path)
    scope=channel_memory_key("123","456")
    add(path,scope,"10")
    assert not ask(MemoryReset(path),"reset",20).cleared
    reset=MemoryReset(path,enabled=True)
    ask(reset,"reset",20)
    assert not ask(reset,"confirm-reset 20",21,now=700).cleared
    ask(reset,"reset",22)
    assert not ask(reset,"confirm-reset 20",23).cleared
    assert not ask(reset,"reset",21).cleared
    assert counts(path,scope)==(1,1)
    assert ask(reset,"confirm-reset 22",24).cleared


def test_missing_or_unupgraded_database_and_command_parsing(tmp_path):
    path=tmp_path/"missing"
    assert not ask(MemoryReset(path,enabled=True),"reset",20).cleared
    assert not path.exists()
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE unrelated(value TEXT)")
    assert "upgraded" in ask(MemoryReset(path,enabled=True),"reset",20).text
    assert command("memory: reset")=="reset"
    assert command("memory: confirm-reset 123")=="confirm-reset 123"
    assert command("memory: confirm-reset 123?")=="help"
