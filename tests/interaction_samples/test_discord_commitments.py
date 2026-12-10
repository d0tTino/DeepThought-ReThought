"""Dependency-free tests of the actual durable commitment store."""
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "deepthought"))
from services.discord_commitments import CommitmentStore, is_commitment_command


class CommitmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "commitments.sqlite3"
        self.store = CommitmentStore(self.path)

    def command(self, text, mid, **overrides):
        args = dict(channel_id="public", author_id="alice", message_id=str(mid),
                    text=text, participation_reason="addressed")
        args.update(overrides)
        return self.store.execute(**args)

    def test_explicit_authorization(self):
        self.assertTrue(is_commitment_command("<@123> commitment: add plan"))
        self.assertIsNone(self.command("commitment: add plan", 1,
                                       participation_reason="active_followup"))
        self.assertIsNone(self.command("commitment: add plan", 2,
                                       participation_reason="opt_in_open_question"))
        self.assertIsNone(self.command("commitment: add plan", 3, author_id=None))
        self.assertFalse(self.path.exists())

    def test_lifecycle_persists_and_replay_does_not_resurrect(self):
        original = self.command("commitment: add Prepare report", 10)
        self.assertIn("Status: open", original)
        self.store = CommitmentStore(self.path)
        self.assertIn("Prepare report", self.command("commitment: list", 11))
        self.assertIn("marked done", self.command("commitment: done 10", 12))
        self.assertEqual(original, self.command("commitment: add Prepare report", 10))
        self.assertIn("no open", self.command("commitment: list", 13))
        self.assertIn("already done", self.command("commitment: cancel 10", 14))
        self.assertIn("Status: done", self.command("commitment: status 10", 15))

    def test_other_users_and_channels_cannot_read_or_change(self):
        self.command("commitment: add Private plan", 10, channel_id="dm")
        for extra in (dict(channel_id="dm", author_id="bob"), dict(channel_id="public")):
            self.assertNotIn("Private plan", self.command("commitment: list", 11, **extra))
            self.assertIn("No commitment", self.command("commitment: done 10", 12, **extra))
        self.assertIn("Status: open", self.command("commitment: status 10", 13, channel_id="dm"))

    def test_concurrent_replays_create_one_commitment(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(lambda _: self.command("commitment: add Test", 10), range(8)))
        self.assertEqual(len(set(replies)), 1)
        self.assertIn("(1)", self.command("commitment: list", 11))

    def test_limits_cancel_and_literal_display(self):
        self.assertIn("1–120", self.command("commitment: add " + "x" * 121, 1))
        for i in range(10, 20):
            self.command("commitment: add @everyone " + "*" * 100, i)
        self.assertIn("already have 10", self.command("commitment: add extra", 21))
        result = self.command("commitment: list", 22)
        self.assertLessEqual(len(result), 2000)
        self.assertNotIn("@everyone", result)
        self.assertIn("marked cancelled", self.command("commitment: cancel 10", 23))
        self.assertIn("Status: open", self.command("commitment: add extra", 24))

    def test_stale_close_is_rejected(self):
        self.command("commitment: add Test", 100)
        self.assertIn("predates", self.command("commitment: done 100", 99))
        self.assertIn("Status: open", self.command("commitment: status 100", 101))


    def test_plan_execution_and_verification_are_separate(self):
        self.command("commitment: add Review open work", 10)
        self.command("commitment: add Prepare notes", 11)
        self.assertIn("No matching plan", self.command("commitment: run 10 12", 13))
        self.assertIn("No other tools", self.command("commitment: plan 10 shell", 14))
        self.assertIn("To authorize execution", self.command("commitment: plan 10 review", 15))
        self.assertIn("awaiting authorization", self.command("commitment: result 10", 16))
        self.assertIn("predates the plan", self.command("commitment: run 10 15", 12))
        self.assertIn("No matching plan", self.command("commitment: run 10 99", 17))
        self.assertIn("executed and verified: 2", self.command("commitment: run 10 15", 18))
        self.store = CommitmentStore(self.path)
        self.assertIn("Prepare notes", self.command("commitment: result 10", 19))
        self.assertIn("Status: open", self.command("commitment: status 10", 20))
        self.command("commitment: done 11", 21)
        self.assertIn("2 open at execution", self.command("commitment: result 10", 22))
        self.assertIn("already executed", self.command("commitment: run 10 15", 23))

    def test_plan_cannot_cross_scope_or_run_after_cancel(self):
        self.command("commitment: add Private report", 10, channel_id="dm")
        self.command("commitment: plan 10 review", 11, channel_id="dm")
        self.assertIn("No commitment", self.command("commitment: run 10 11", 12))
        self.assertIn("No commitment", self.command("commitment: result 10", 13,
                                                     channel_id="dm", author_id="bob"))
        self.command("commitment: cancel 10", 14, channel_id="dm")
        self.assertIn("execution is not authorized", self.command("commitment: run 10 11", 15,
                                                                  channel_id="dm"))

    def test_evidence_integrity_failure_withholds_report(self):
        import sqlite3
        self.command("commitment: add Review", 10)
        self.command("commitment: plan 10 review", 11)
        self.command("commitment: run 10 11", 12)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE commitment_executions SET evidence_json='{}'")
        self.assertIn("failed verification", self.command("commitment: result 10", 13))

    def test_concurrent_execution_has_one_verified_result(self):
        self.command("commitment: add Review", 10)
        self.command("commitment: plan 10 review", 11)
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(lambda i: self.command("commitment: run 10 11", i), range(20, 28)))
        self.assertEqual(sum("executed and verified:" in r for r in replies), 1)
        self.assertEqual(sum("already executed" in r for r in replies), 7)
        self.assertIn("Verified report", self.command("commitment: result 10", 29))


if __name__ == "__main__":
    unittest.main()
