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


    def test_queued_execution_survives_restart_and_records_history(self):
        import time
        self.command("commitment: add Review", 10)
        self.command("commitment: plan 10 review", 11)
        self.assertIn("predates", self.command("commitment: queue 10 11", 9))
        self.assertIn("No matching plan", self.command("commitment: queue 10 99", 12))
        self.assertIn("authorized and queued", self.command("commitment: queue 10 11", 13))
        self.assertIn("queued; no verified result", self.command("commitment: result 10", 14))
        self.assertIn("Worker job is queued", self.command("commitment: run 10 11", 15))
        self.store = CommitmentStore(self.path)
        self.assertTrue(self.store.work_once(now=time.time() + 1))
        self.assertFalse(self.store.work_once(now=time.time() + 100))
        self.assertIn("Verified report", self.command("commitment: result 10", 16))
        history = self.command("commitment: history 10", 17)
        self.assertIn("Attempts: 1/3", history)
        self.assertIn("Attempt 1: verified", history)
        self.assertIn("Status: open", self.command("commitment: status 10", 18))

    def test_queue_cancellation_and_cross_scope_authorization(self):
        import time
        self.command("commitment: add Review", 10)
        self.command("commitment: plan 10 review", 11)
        self.assertIn("No commitment", self.command("commitment: queue 10 11", 12, author_id="bob"))
        self.assertIn("authorized and queued", self.command("commitment: queue 10 11", 13))
        self.assertIn("No commitment", self.command("commitment: history 10", 14, channel_id="dm"))
        self.command("commitment: cancel 10", 15)
        self.assertFalse(self.store.work_once(now=time.time() + 100))
        self.assertIn("Worker job: cancelled", self.command("commitment: history 10", 16))
        self.assertIn("cancelled; no verified result", self.command("commitment: result 10", 17))

    def test_worker_failure_is_bounded_and_transactionally_rolled_back(self):
        import sqlite3
        import time
        from unittest.mock import patch
        self.command("commitment: add Review", 10)
        self.command("commitment: plan 10 review", 11)
        self.command("commitment: queue 10 11", 12)
        def broken(db, scope, task_id, plan_id, run_id):
            db.execute("UPDATE commitment_executions SET state='verified' WHERE scope=? AND task_id=?",
                       (scope, task_id))
            raise RuntimeError("simulated failure")
        now = time.time() + 1
        with patch("services.commitment_worker.run_review", side_effect=broken):
            self.assertTrue(self.store.work_once(now=now))
            self.assertFalse(self.store.work_once(now=now + 1))
            self.assertTrue(self.store.work_once(now=now + 2))
            self.assertFalse(self.store.work_once(now=now + 11))
            self.assertTrue(self.store.work_once(now=now + 12))
            self.assertFalse(self.store.work_once(now=now + 100))
        with sqlite3.connect(self.path) as db:
            self.assertEqual(db.execute("SELECT state FROM commitment_executions").fetchone()[0], "planned")
        history = self.command("commitment: history 10", 13)
        self.assertIn("Worker job: failed", history)
        self.assertIn("Attempts: 3/3", history)
        self.assertIn("failed; no verified result", self.command("commitment: result 10", 14))

    def test_concurrent_workers_commit_at_most_one_execution(self):
        import time
        self.command("commitment: add Review", 10)
        self.command("commitment: plan 10 review", 11)
        self.command("commitment: queue 10 11", 12)
        now = time.time() + 1
        with ThreadPoolExecutor(max_workers=4) as pool:
            processed = list(pool.map(lambda _: self.store.work_once(now=now), range(8)))
        self.assertEqual(sum(processed), 1)
        self.assertIn("Attempts: 1/3", self.command("commitment: history 10", 13))

    def test_interrupted_transaction_leaves_job_recoverable(self):
        import sqlite3
        import time
        from services.commitment_worker import process_due_job
        self.command("commitment: add Review", 10)
        self.command("commitment: plan 10 review", 11)
        self.command("commitment: queue 10 11", 12)
        now = time.time() + 1
        db = sqlite3.connect(self.path)
        db.execute("BEGIN IMMEDIATE")
        self.assertTrue(process_due_job(db, now))
        db.close()  # simulate death before commit
        self.assertIn("queued; no verified result", self.command("commitment: result 10", 13))
        self.assertTrue(CommitmentStore(self.path).work_once(now=now + 1))
        self.assertIn("Verified report", self.command("commitment: result 10", 14))


    def _queue_notified(self, task=10):
        self.command("commitment: add Review", task, channel_id="123", author_id="456")
        self.command(f"commitment: plan {task} review", task + 1, channel_id="123", author_id="456")
        return self.command(f"commitment: queue {task} {task + 1} notify", task + 2,
                            channel_id="123", author_id="456", private_dm=True)

    def test_notifications_require_private_opt_in_and_terminal_result(self):
        import time
        self.command("commitment: add Public review", 1)
        self.command("commitment: plan 1 review", 2)
        self.assertIn("only in", self.command("commitment: queue 1 2 notify", 3))
        self.assertFalse(self.store.work_once(now=time.time() + 1))
        self.assertIn("private outcome notification", self._queue_notified())
        self.assertIsNone(self.store.claim_notice(now=time.time() + 1))
        self.assertTrue(self.store.work_once(now=time.time() + 1))
        notice = self.store.claim_notice(now=time.time() + 2)
        self.assertIsNotNone(notice)
        self.assertEqual((notice.channel_id, notice.recipient_id), ("123", "456"))
        self.assertIn("finished and verified", notice.content)
        self.assertNotIn("Review", notice.content)
        self.store.finish_notice(notice, "999")
        self.assertIsNone(self.store.claim_notice(now=time.time() + 100))
        self.assertIn("Notification: sent", self.command("commitment: history 10", 20,
                                                         channel_id="123", author_id="456"))

    def test_notification_claim_is_durable_and_never_retried_after_uncertain_send(self):
        import time
        self._queue_notified()
        now = time.time() + 1
        self.store.work_once(now=now)
        with ThreadPoolExecutor(max_workers=4) as pool:
            claims = list(pool.map(lambda _: self.store.claim_notice(now=now + 1), range(8)))
        self.assertEqual(sum(c is not None for c in claims), 1)
        notice = next(c for c in claims if c is not None)
        self.store = CommitmentStore(self.path)
        self.assertIsNone(self.store.claim_notice(now=now + 100))
        self.assertIn("delivery unconfirmed", self.command("commitment: history 10", 20,
                                                           channel_id="123", author_id="456"))
        self.store.finish_notice(notice, None)
        self.assertIn("Notification: uncertain", self.command("commitment: history 10", 21,
                                                              channel_id="123", author_id="456"))
        self.assertIsNone(self.store.claim_notice(now=now + 200))

    def test_notification_revocation_and_rate_limit(self):
        import time
        self._queue_notified(10)
        self._queue_notified(20)
        self._queue_notified(30)
        self.command("commitment: unwatch 30", 33, channel_id="123", author_id="456")
        now = time.time() + 1
        for _ in range(3):
            self.assertTrue(self.store.work_once(now=now))
        first = self.store.claim_notice(now=now + 1)
        self.assertIsNotNone(first)
        self.store.finish_notice(first, "1000")
        self.assertIsNone(self.store.claim_notice(now=now + 30))
        second = self.store.claim_notice(now=now + 62)
        self.assertIsNotNone(second)
        self.assertNotEqual(first.task_id, second.task_id)
        self.assertIsNone(self.store.claim_notice(now=now + 200))
        self.assertIn("Notification: suppressed", self.command("commitment: history 30", 34,
                                                               channel_id="123", author_id="456"))

    def test_stale_and_corrupt_outcomes_are_not_announced(self):
        import sqlite3
        import time
        self._queue_notified(10)
        self._queue_notified(20)
        now = time.time() + 1
        self.store.work_once(now=now)
        self.store.work_once(now=now)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE commitment_executions SET evidence_json='{}' WHERE task_id='10'")
        self.assertIsNone(self.store.claim_notice(now=now + 1))
        self.assertIsNone(self.store.claim_notice(now=now + 86401))
        for task in (10, 20):
            self.assertIn("Notification: suppressed", self.command(f"commitment: history {task}", task + 5,
                                                                   channel_id="123", author_id="456"))

    def test_actual_private_channel_identity_is_checked(self):
        from types import SimpleNamespace
        from services.commitment_notifications import verified_private_channel
        channel = SimpleNamespace(id=123, type="private", recipient=SimpleNamespace(id=456),
                                  send=lambda _: None)
        self.assertTrue(verified_private_channel(channel, "123", "456"))
        self.assertFalse(verified_private_channel(channel, "999", "456"))
        self.assertFalse(verified_private_channel(channel, "123", "777"))
        channel.type = "group"
        self.assertFalse(verified_private_channel(channel, "123", "456"))


if __name__ == "__main__":
    unittest.main()
