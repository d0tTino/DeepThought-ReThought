"""Exercise real schema and preference logic using standard-library SQLite."""
import sqlite3
import unittest

import sys
from pathlib import Path

# Match the standalone benchmark: avoid initializing optional model packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "deepthought"))
from services.discord_preferences import (
    PREFERENCE_SCHEMA, PREFERENCE_UPSERT, RATING_SCHEMA, RATING_INSERT,
    preference_command, preference_write, rating_for_emoji, rating_scope,
)


class PreferenceTests(unittest.TestCase):
    def test_commands_are_explicit_and_addressed(self):
        self.assertEqual(preference_command("<@123> preference: concise"), "concise")
        self.assertIsNone(preference_command("I heard preference: concise"))
        data = dict(channel_id="public", author_id="alice", message_id="42",
                    user_input="preference: detailed", participation_reason="addressed")
        self.assertEqual(preference_write(data)[1:], ("detailed", "00000000000000000042"))
        self.assertIsNone(preference_write(dict(data, participation_reason="opt_in_open_question")))
        self.assertIsNone(preference_write(dict(data, channel_id=None)))
        self.assertIsNone(preference_write(dict(data, message_id="bad")))

    def test_scope_reset_and_out_of_order_commands(self):
        with sqlite3.connect(":memory:") as db:
            db.execute(PREFERENCE_SCHEMA)
            db.execute(PREFERENCE_UPSERT, ("dm:alice", "detailed", "0002"))
            db.execute(PREFERENCE_UPSERT, ("public:alice", "concise", "0003"))
            db.execute(PREFERENCE_UPSERT, ("public:alice", "reset", "0004"))
            db.execute(PREFERENCE_UPSERT, ("public:alice", "detailed", "0003"))
            db.execute(PREFERENCE_UPSERT, ("public:bob", "balanced", "0005"))
            self.assertEqual(dict(db.execute(
                "SELECT scope, style FROM discord_response_preferences"
            )), {"dm:alice": "detailed", "public:alice": "reset", "public:bob": "balanced"})

    def test_feedback_is_explicit_recipient_only_and_idempotent(self):
        self.assertIsNone(rating_for_emoji("😂"))
        self.assertEqual(rating_for_emoji("👍"), "positive")
        self.assertEqual(rating_for_emoji("👎"), "negative")
        meta = dict(delivery_verified=True, recipient_id="alice", channel_id="public")
        self.assertIsNone(rating_scope(meta, "bob"))
        self.assertIsNone(rating_scope(dict(meta, delivery_verified=False), "alice"))
        scope = rating_scope(meta, "alice")
        self.assertIsNotNone(scope)
        with sqlite3.connect(":memory:") as db:
            db.execute(RATING_SCHEMA)
            db.execute(RATING_INSERT, (scope, "reply", "positive"))
            db.execute(RATING_INSERT, (scope, "reply", "negative"))
            self.assertEqual(db.execute("SELECT rating FROM discord_response_ratings").fetchall(),
                             [("positive",)])


if __name__ == "__main__":
    unittest.main()
