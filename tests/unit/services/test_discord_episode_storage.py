import pytest

pytest.importorskip("aiosqlite")

from deepthought.services.db_manager import DBManager


@pytest.mark.asyncio
async def test_discord_episode_recall_survives_restart_and_is_idempotent(tmp_path):
    path = str(tmp_path / "memory.sqlite")
    db = DBManager(path)
    base = dict(input_id="message", observed_at="2026-12-10T00:00:00Z", salience=0.5)
    await db.store_discord_episode(scope="public", text="original", **base)
    await db.store_discord_episode(scope="public", text="duplicate", **base)
    await db.store_discord_episode(scope="private", text="secret", **base)
    await db.close()
    db = DBManager(path)
    public = await db.recall_discord_episodes("public")
    assert [row["text"] for row in public] == ["original"]
    assert [row["text"] for row in await db.recall_discord_episodes("private")] == ["secret"]
    assert await db.recall_discord_episodes("missing") == []
    await db.close()
