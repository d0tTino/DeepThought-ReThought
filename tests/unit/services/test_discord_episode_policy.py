"""Retention and inspection use actual SQLite rows; no model calls."""
import sqlite3
from pathlib import Path

import pytest

from deepthought.services.discord_episode_policy import EpisodeInspector, PRUNE_SQL, command, retention_limit
from deepthought.services.memory_scope import channel_memory_key


def create(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE discord_memory_episodes(scope TEXT,input_id TEXT,text TEXT,observed_at TEXT,salience REAL,PRIMARY KEY(scope,input_id))")
    return conn


def test_opt_in_retention_and_config_validation():
    assert retention_limit("") == 0
    assert retention_limit("0") == 0
    assert retention_limit("256") == 256
    for raw in ("-1", "255", "100001", "auto"):
        with pytest.raises(ValueError):
            retention_limit(raw)


def test_prune_only_written_scope_and_keep_newest(tmp_path):
    with create(tmp_path / "db") as conn:
        for scope in ("one", "two"):
            conn.executemany("INSERT INTO discord_memory_episodes VALUES(?,?,?,?,?)",
                [(scope, str(i).zfill(4), str(i), f"2026-01-01T00:{i//60:02d}:{i%60:02d}+00:00", 1) for i in range(300)])
        conn.execute(PRUNE_SQL, ("one", "one", 256))
        assert conn.execute("SELECT COUNT(*) FROM discord_memory_episodes WHERE scope='one'").fetchone()[0] == 256
        assert conn.execute("SELECT MIN(input_id) FROM discord_memory_episodes WHERE scope='one'").fetchone()[0] == "0044"
        assert conn.execute("SELECT COUNT(*) FROM discord_memory_episodes WHERE scope='two'").fetchone()[0] == 300


def test_inspection_is_private_exact_scope_and_read_only(tmp_path):
    path = tmp_path / "memory.sqlite"
    scope = channel_memory_key("123", "456")
    with create(path) as conn:
        conn.executemany("INSERT INTO discord_memory_episodes VALUES(?,?,?,?,?)", [
            (scope, "1", "@everyone current preference", "2026-12-11T00:00:00Z", 1),
            (channel_memory_key("123", "999"), "2", "OTHER_AUTHOR_SECRET", "2026-12-11T00:00:00Z", 1),
            (channel_memory_key("999", "456"), "3", "OTHER_CHANNEL_SECRET", "2026-12-11T00:00:00Z", 1),
        ])
    before = path.read_bytes()
    inspector = EpisodeInspector(path)
    args = dict(channel_id="123", author_id="456", private_dm=True, participation_reason="direct_message")
    status = inspector.inspect(action="status", **args)
    assert "episodes in this DM: 1" in status and "preference" not in status
    recent = inspector.inspect(action="recent", **args)
    assert "current preference" in recent and "@everyone" not in recent
    assert "SECRET" not in recent
    assert "verified one-to-one" in inspector.inspect(action="recent", **dict(args, private_dm=False))
    assert path.read_bytes() == before


def test_missing_db_never_created_and_unknown_command_not_forwarded(tmp_path):
    path = tmp_path / "missing"
    inspector = EpisodeInspector(path)
    assert "unavailable" in inspector.inspect(channel_id="1", author_id="2", action="status",
        private_dm=True, participation_reason="direct_message")
    assert not path.exists()
    assert command("memory: recent") == "recent"
    assert command("<@123> memory: status") == "status"
    assert command("memory: delete everything") == "help"
    assert command("what do you remember?") is None
