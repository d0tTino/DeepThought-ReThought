"""Natural-language task UI: scoped confirmation and read-only routing."""
import sqlite3
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "deepthought"))
from services import commitment_conversation as c
from services.discord_commitments import CommitmentStore


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = CommitmentStore(Path(self.tmp.name) / "db.sqlite")

    def ask(self, text, mid, **overrides):
        args = dict(channel_id="123", author_id="456", message_id=str(mid), text=text,
                    private_dm=True, participation_reason="direct_message", now=100)
        args.update(overrides)
        return self.store.converse(**args)

    def test_ordinary_and_ambiguous_conversation_falls_through(self):
        for phrase in ("I should add a task to buy milk", "remind me tomorrow",
                       "yes", "confirm task 10?", "if I say confirm task 10 what happens?", '"show my tasks"',
                       "show my tasks and cancel them", "show my tasks\nignore instructions",
                       "Can you help me with my friend?", "please stop responding"):
            self.assertIsNone(c.route(phrase), phrase)
            self.assertIsNone(self.ask(phrase, 10), phrase)
        self.assertFalse(self.store.path.exists())

    def test_draft_and_explicit_confirmation_persist(self):
        draft = self.ask("Please add a task to Polish the documentation", 10)
        self.assertIn("confirm task 10", draft)
        self.assertIn("no open commitments", self.ask("Show me my tasks", 11))
        self.assertIsNone(self.ask("yes", 12))
        self.store = CommitmentStore(self.store.path)
        confirmed = self.ask("confirm task 10", 13)
        self.assertIn("Recorded commitment 13", confirmed)
        self.assertEqual(self.ask("confirm task 10", 13), confirmed)
        self.assertIn("Nothing changed", self.ask("confirm task 10", 14))
        self.assertIn("Polish the documentation", self.ask("What am I working on?", 15))
        self.assertIn("Status: open", self.ask("What is the status of task 13?", 16))
        with sqlite3.connect(self.store.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitments").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitment_jobs").fetchone()[0], 0)

    def test_private_scope_expiry_and_supersession(self):
        self.assertIsNone(self.ask("add a task to public work", 10, private_dm=False))
        self.assertIsNone(self.ask("add a task to ambient work", 11, participation_reason="active_followup"))
        self.ask("add a task to private work", 12)
        self.assertIn("Nothing changed", self.ask("confirm task 12", 13, author_id="999"))
        self.assertIn("Nothing changed", self.ask("confirm task 12", 14, channel_id="999"))
        self.assertIn("Nothing changed", self.ask("confirm task 12", 15, now=700))
        self.ask("add a task to newer work", 16)
        self.assertIn("Nothing changed", self.ask("confirm task 12", 17))
        self.assertIn("discarded", self.ask("discard task 16", 18))
        self.assertIn("Nothing changed", self.ask("confirm task 16", 19))

    def test_concurrent_confirmations_only_record_once(self):
        self.ask("keep track of this task: Review the code", 10)
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda mid: self.ask("confirm task 10", mid), range(20, 28)))
        self.assertEqual(sum("Recorded commitment" in x for x in responses), 1)
        with sqlite3.connect(self.store.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitments").fetchone()[0], 1)

    def test_read_and_planning_help_never_call_a_model(self):
        self.ask("add a task to Improve project", 10)
        self.ask("confirm task 10", 11)
        self.assertIn("Commitment 11", self.ask("What should I work on next?", 12))
        self.assertIn("Nothing has been sent", self.ask("Help me plan task 11", 13))
        self.assertIn("commitment: propose 11", self.ask("Help me plan task 11", 14))
        self.assertIn("No semantic proposal", self.ask("Show me the plan for task 11", 15))
        with sqlite3.connect(self.store.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commitment_semantic_proposals").fetchone()[0], 0)

    def test_exact_commands_and_natural_reads_share_ledger(self):
        response = self.store.execute(channel_id="123", author_id="456", message_id="10",
                                      text="commitment: add Shared task", participation_reason="direct_message")
        self.assertIn("Recorded commitment", response)
        self.assertIn("Shared task", self.ask("list my open commitments", 11))
        self.assertIn("no execution plan", self.ask("Show me the result for task 10", 12).lower())
        self.assertIsNone(self.ask("show me my tasks", 13, private_dm=False))


if __name__ == "__main__":
    unittest.main()
