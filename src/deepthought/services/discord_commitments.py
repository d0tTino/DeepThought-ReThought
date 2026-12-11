"""Durable, owner-and-channel-scoped commitments and authorized local jobs."""
from __future__ import annotations

import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .memory_scope import channel_memory_key
from .commitment_execution import EXECUTION_SCHEMA, plan_review, run_review, result_review
from .commitment_worker import QUEUE_SCHEMA, queue_review, job_state, cancel_job, process_due_job, history
from .commitment_notifications import (
    NOTIFICATION_SCHEMA, Notification, register_notification, suppress_notification,
    notification_state, claim_notification, finish_notification,
)

from .commitment_discovery import (
    SCHEMA as DISCOVERY_SCHEMA, discover, render, configure, scan_once,
    saved_report, dismiss, acknowledge,
)

from . import commitment_semantic_planning as semantic
from . import commitment_research as research
from . import commitment_investigation as investigation
from . import commitment_followup as followup
from . import commitment_conversation as conversation

MAX_OPEN = 10
MAX_TITLE = 120
USAGE = (
    "Commitment commands: add <description>, list, status <ID>, "
    "done <ID>, cancel <ID>, plan <ID> review, run <ID> <PLAN_ID>, "
    "queue <ID> <PLAN_ID> [notify], unwatch <ID>, history <ID>, result <ID>, "
    "opportunities, discover on/off, discoveries, dismiss <ID>, "
    "propose <ID> [evidence], proposal <ID>, critique <ID>, research <ID> <owner/repo>, "
    "evidence <ID>, investigate <ID> <owner/repo> <commit SHA> <path> | <question>, "
    "investigation <ID>, followup <ID> <path>, followups <ID> [round]. Prefix each with commitment:."
)


def _strip_mention(text: str) -> str:
    return re.sub(r"^(?:<@!?\d+>\s*)+", "", text.strip())


def is_commitment_command(text: str) -> bool:
    return _strip_mention(text).casefold().startswith("commitment:")


def _snowflake(value: str | None) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[1-9][0-9]{0,19}", value))


def _display(value: str) -> str:
    # Render user-supplied titles as literal text, without mention syntax.
    value = value.replace("@", "@\u200b")
    return re.sub(r"([\\*_~\x60|<>])", r"\\\1", value)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS commitments (
    scope TEXT NOT NULL,
    task_id TEXT NOT NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('open','done','cancelled')),
    closed_by TEXT,
    PRIMARY KEY(scope, task_id)
);
CREATE TABLE IF NOT EXISTS commitment_receipts (
    scope TEXT NOT NULL,
    command_id TEXT NOT NULL,
    response TEXT NOT NULL,
    PRIMARY KEY(scope, command_id)
);
"""


class CommitmentStore:
    """Each command is an atomic, idempotent transaction in a local SQLite DB."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def execute(
        self, *, channel_id: str | None, author_id: str | None,
        message_id: str | None, text: str, participation_reason: str,
        private_dm: bool = False,
    ) -> str | None:
        if not is_commitment_command(text):
            return None
        # Ambient, follow-up and legacy admission are not permission to mutate.
        if participation_reason not in ("addressed", "direct_message"):
            return None
        scope = channel_memory_key(channel_id, author_id)
        if not scope or not _snowflake(message_id):
            return None
        assert message_id is not None
        command = _strip_mention(text).split(":", 1)[1].strip()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + EXECUTION_SCHEMA + QUEUE_SCHEMA + NOTIFICATION_SCHEMA + DISCOVERY_SCHEMA + semantic.SCHEMA + research.SCHEMA + investigation.SCHEMA + followup.SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                previous = db.execute(
                    "SELECT response FROM commitment_receipts WHERE scope=? AND command_id=?",
                    (scope, message_id),
                ).fetchone()
                if previous:
                    return str(previous[0])
                response = self._apply(db, scope, message_id, command,
                                       private_dm=private_dm, channel_id=channel_id, author_id=author_id)
                db.execute(
                    "INSERT INTO commitment_receipts VALUES (?, ?, ?)",
                    (scope, message_id, response),
                )
                return response

    def clear_conversation_focus(self, *, channel_id: str | None, author_id: str | None,
                                 message_id: str | None) -> None:
        scope = channel_memory_key(channel_id, author_id)
        if not scope or not _snowflake(message_id) or not self.path.exists():
            return
        assert message_id is not None
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                conversation.set_focus(db, scope, message_id, None, time.time())

    def converse(self, *, channel_id: str | None, author_id: str | None,
                 message_id: str | None, text: str, private_dm: bool,
                 participation_reason: str, now: float | None = None) -> str | None:
        """Natural-language UI over the same scoped ledger."""
        route = conversation.route(text)
        scope = channel_memory_key(channel_id, author_id)
        if (route is None or not scope or not private_dm or not _snowflake(message_id)
                or participation_reason not in ("addressed", "direct_message")):
            return None
        assert message_id is not None
        current = time.time() if now is None else now
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + EXECUTION_SCHEMA + QUEUE_SCHEMA + NOTIFICATION_SCHEMA
                             + DISCOVERY_SCHEMA + semantic.SCHEMA + research.SCHEMA
                             + investigation.SCHEMA + followup.SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                previous = db.execute(
                    "SELECT response FROM commitment_receipts WHERE scope=? AND command_id=?",
                    (scope, message_id),
                ).fetchone()
                if previous:
                    return str(previous[0])
                response = self._converse(db, scope, message_id, route, current)
                db.execute("INSERT INTO commitment_receipts VALUES(?,?,?)", (scope, message_id, response))
                return response

    @staticmethod
    def _converse(db: sqlite3.Connection, scope: str, message_id: str,
                  route: conversation.Route, now: float) -> str:
        if route.kind in ("context_read", "context_help"):
            task_id = conversation.resolve_focus(db, scope, message_id, now)
            if task_id is None:
                return "Which task do you mean? Say show me my tasks, then ask about a specific task ID."
            route = (conversation.Route("read", route.argument + " " + task_id)
                     if route.kind == "context_read" else conversation.Route("planning_help", task_id))
        if route.kind == "clear_focus":
            conversation.set_focus(db, scope, message_id, None, now)
            return "Task conversation focus cleared. No commitments changed."
        if route.kind == "read":
            parts = route.argument.split()
            task_id = parts[1] if len(parts) == 2 else None
            conversation.set_focus(db, scope, message_id, task_id, now)
            response = CommitmentStore._apply(db, scope, message_id, route.argument, private_dm=True)
            return response
        if route.kind in ("invalid_title", "draft", "discard"):
            conversation.set_focus(db, scope, message_id, None, now)
        if route.kind == "invalid_title":
            return "Please describe the task in 1–120 characters. Nothing was recorded."
        if route.kind == "draft":
            if not conversation.create_draft(db, scope, message_id, route.argument, now):
                return "A newer task draft already exists. Nothing was recorded."
            return (f"I can keep track of this task: {_display(route.argument)}. "
                    f"To record it, say confirm task {message_id} within ten minutes. "
                    f"Or say discard task {message_id}. No work has been authorized.")
        if route.kind == "planning_help":
            conversation.set_focus(db, scope, message_id, route.argument, now)
            row = db.execute("SELECT status FROM commitments WHERE scope=? AND task_id=?",
                             (scope, route.argument)).fetchone()
            if not row or row[0] != "open":
                return "No open task with that ID belongs to you here."
            return (f"I can generate advisory alternatives for task {route.argument}. "
                    "This sends its description to the configured planning model. "
                    f"To explicitly request that, use commitment: propose {route.argument}. "
                    "Nothing has been sent or authorized.")
        if route.kind in ("confirm", "discard"):
            response, title = conversation.resolve_draft(
                db, scope, route.argument, message_id, now, confirm=route.kind == "confirm")
            if title is None:
                return response
            count = db.execute("SELECT COUNT(*) FROM commitments WHERE scope=? AND status='open'",
                               (scope,)).fetchone()[0]
            if count >= MAX_OPEN:
                return f"You already have {MAX_OPEN} open tasks. Close one first; draft not recorded."
            response = CommitmentStore._apply(db, scope, message_id, "add " + title, private_dm=True)
            conversation.consume(db, scope, route.argument)
            conversation.set_focus(db, scope, message_id, message_id, now)
            return response
        raise ValueError("Unknown conversation route")

    def begin_followup(self, *, channel_id: str | None, author_id: str | None,
                       message_id: str | None, text: str, private_dm: bool,
                       participation_reason: str) -> followup.Followup | None:
        target = followup.parse(text)
        scope = channel_memory_key(channel_id, author_id)
        if (not target or not scope or not private_dm or not _snowflake(message_id)
                or participation_reason not in ("addressed", "direct_message") or not self.path.exists()):
            return None
        assert message_id is not None
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + investigation.SCHEMA + followup.SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                return followup.begin(db, scope, target[0], message_id, target[1])

    def finish_followup(self, request: followup.Followup, raw: bytes | None, analysis: str | None) -> str:
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                return followup.finish(db, request, raw, analysis)

    def begin_investigation(self, *, channel_id: str | None, author_id: str | None,
                            message_id: str | None, text: str, private_dm: bool,
                            participation_reason: str) -> investigation.Request | None:
        target = investigation.parse(text)
        scope = channel_memory_key(channel_id, author_id)
        if (not target or not scope or not private_dm or not _snowflake(message_id)
                or participation_reason not in ("addressed", "direct_message")
                or not self.path.exists()):
            return None
        assert message_id is not None
        task_id, repository, revision, path, question = target
        request = investigation.Request(scope, task_id, message_id, repository, revision, path, question)
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + investigation.SCHEMA + followup.SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                return request if investigation.begin(db, request) else None

    def finish_investigation(self, request: investigation.Request, raw: bytes | None,
                             analysis: str | None) -> str:
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                return investigation.finish(db, request, raw, analysis)

    def begin_research(self, *, channel_id: str | None, author_id: str | None,
                       message_id: str | None, text: str, private_dm: bool,
                       participation_reason: str) -> research.ResearchRequest | None:
        target = research.parse_command(text)
        scope = channel_memory_key(channel_id, author_id)
        if (not private_dm or participation_reason not in ("addressed", "direct_message")
                or not scope or not target or not _snowflake(message_id) or not self.path.exists()):
            return None
        assert message_id is not None
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + research.SCHEMA + investigation.SCHEMA + followup.SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                return research.begin(db, scope, target[0], message_id, target[1])

    def finish_research(self, request: research.ResearchRequest, raw: bytes | None,
                        fetched_at: str) -> bool:
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                return research.finish(db, request, raw, fetched_at)

    def begin_proposal(self, *, channel_id: str | None, author_id: str | None,
                       message_id: str | None, text: str, private_dm: bool,
                       participation_reason: str) -> semantic.PlanningRequest | None:
        task_id = semantic.parse_command(text)
        scope = channel_memory_key(channel_id, author_id)
        if (not private_dm or participation_reason not in ("addressed", "direct_message")
                or not scope or not task_id or not _snowflake(message_id)
                or not self.path.exists()):
            return None
        assert message_id is not None
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + semantic.SCHEMA + research.SCHEMA + investigation.SCHEMA + followup.SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                evidence = research.load(db, scope, task_id) if semantic.wants_evidence(text) else None
                if semantic.wants_evidence(text) and evidence is None:
                    return None
                return semantic.begin(db, scope, task_id, message_id, evidence=evidence)

    def finish_proposal(self, request: semantic.PlanningRequest, raw: str | None,
                        raw_review: str | None = None) -> bool:
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                return semantic.finish(db, request, raw, raw_review)

    def work_once(self, *, now: float | None = None) -> bool:
        """Advance one authorized job; atomic rollback makes interrupted work recoverable."""
        if not self.path.exists():
            return False
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + EXECUTION_SCHEMA + QUEUE_SCHEMA + NOTIFICATION_SCHEMA + DISCOVERY_SCHEMA + semantic.SCHEMA + research.SCHEMA + investigation.SCHEMA + followup.SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                return process_due_job(db, time.time() if now is None else now)

    def discover_once(self, *, now: float | None = None) -> bool:
        if not self.path.exists():
            return False
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + EXECUTION_SCHEMA + QUEUE_SCHEMA + NOTIFICATION_SCHEMA + DISCOVERY_SCHEMA + semantic.SCHEMA + research.SCHEMA + investigation.SCHEMA + followup.SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                return scan_once(db, time.time() if now is None else now)

    def claim_notice(self, *, now: float | None = None) -> Notification | None:
        if not self.path.exists():
            return None
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            db.executescript(_SCHEMA + EXECUTION_SCHEMA + QUEUE_SCHEMA + NOTIFICATION_SCHEMA + DISCOVERY_SCHEMA + semantic.SCHEMA + research.SCHEMA + investigation.SCHEMA + followup.SCHEMA + conversation.SCHEMA)
            with db:
                db.execute("BEGIN IMMEDIATE")
                return claim_notification(db, time.time() if now is None else now)

    def finish_notice(self, notice: Notification, message_id: str | None) -> None:
        with closing(sqlite3.connect(self.path, timeout=3.0)) as db:
            with db:
                finish_notification(db, notice, message_id)

    @staticmethod
    def _apply(db: sqlite3.Connection, scope: str, message_id: str, command: str,
               *, private_dm: bool = False, channel_id: str | None = None,
               author_id: str | None = None) -> str:
        parts = command.split(maxsplit=1)
        if not parts:
            return USAGE
        action = parts[0].casefold()
        argument = parts[1].strip() if len(parts) > 1 else ""

        if action == "followups":
            args = argument.split()
            if len(args) in (1, 2) and _snowflake(args[0]) and (len(args) == 1 or args[1] in ("1", "2")):
                return followup.render(db, scope, args[0], int(args[1]) if len(args) == 2 else None)
        if action == "investigation" and _snowflake(argument):
            return investigation.render(db, scope, argument)
        if action == "evidence" and _snowflake(argument):
            return research.render(db, scope, argument)
        if action == "proposal" and _snowflake(argument):
            return semantic.render(db, scope, argument)
        if action == "critique" and _snowflake(argument):
            return semantic.render_review(db, scope, argument)
        if action == "opportunities" and not argument:
            return render(discover(db, scope, time.time()))
        if action == "discover" and argument.casefold() in {"on", "off"}:
            enabled = argument.casefold() == "on"
            if enabled and not private_dm:
                return "Scheduled discovery is available only in a verified one-to-one DM."
            return configure(db, scope, message_id, enabled, time.time())
        if action == "discoveries" and not argument:
            return saved_report(db, scope, time.time())
        if action == "dismiss" and _snowflake(argument):
            if (len(message_id), message_id) <= (len(argument), argument):
                return "This command predates the commitment; no change made."
            return dismiss(db, scope, argument, time.time())

        if action == "add":
            title = " ".join(argument.split())
            if not title or len(title) > MAX_TITLE:
                return f"Use a description of 1–{MAX_TITLE} characters."
            count = db.execute(
                "SELECT COUNT(*) FROM commitments WHERE scope=? AND status='open'",
                (scope,),
            ).fetchone()[0]
            if count >= MAX_OPEN:
                return f"You already have {MAX_OPEN} open commitments here. Close one before adding another."
            db.execute(
                "INSERT INTO commitments(scope, task_id, title, status) VALUES (?, ?, ?, 'open')",
                (scope, message_id, title),
            )
            return f"Recorded commitment {message_id}: {_display(title)}. Status: open. No work has been executed."

        if action == "list" and not argument:
            rows = db.execute(
                "SELECT task_id, title FROM commitments WHERE scope=? AND status='open' "
                "ORDER BY length(task_id), task_id",
                (scope,),
            ).fetchall()
            if not rows:
                return "You have no open commitments in this channel."
            # Worst-case escaped titles can exceed Discord's message limit.
            lines = [f"{task_id}: {_display(title)}" for task_id, title in rows]
            header = f"Your open commitments ({len(rows)}):\n"
            result = header
            for index, line in enumerate(lines):
                if len(result) + len(line) + 1 > 1850:
                    result += f"\n{len(lines) - index} more; use shorter descriptions or close completed commitments."
                    break
                result += line + "\n"
            return result.rstrip()

        if action in {"plan", "run", "queue", "history", "result", "unwatch"}:
            return CommitmentStore._execute_plan_command(
                db, scope, message_id, action, argument,
                private_dm=private_dm, channel_id=channel_id, author_id=author_id,
            )

        if action not in {"status", "done", "cancel"} or not _snowflake(argument):
            return USAGE
        row = db.execute(
            "SELECT title, status FROM commitments WHERE scope=? AND task_id=?",
            (scope, argument),
        ).fetchone()
        if not row:
            return "No commitment with that ID belongs to you in this channel."
        title, status = row
        if action == "status":
            return f"Commitment {argument}: {_display(title)}. Status: {status}."
        if status != "open":
            return f"Commitment {argument} is already {status}; no change made."
        if (len(message_id), message_id) <= (len(argument), argument):
            return "This command predates the commitment; no change made."
        target = "done" if action == "done" else "cancelled"
        db.execute(
            "UPDATE commitments SET status=?, closed_by=? WHERE scope=? AND task_id=? AND status='open'",
            (target, message_id, scope, argument),
        )
        cancel_job(db, scope, argument, time.time())
        suppress_notification(db, scope, argument)
        return f"Commitment {argument} marked {target} at your request. No execution was performed by this command."


    @staticmethod
    def _execute_plan_command(
        db: sqlite3.Connection, scope: str, message_id: str, action: str, argument: str,
        *, private_dm: bool = False, channel_id: str | None = None, author_id: str | None = None,
    ) -> str:
        args = argument.split()
        notify = action == "queue" and len(args) == 3 and args[2].casefold() == "notify"
        if notify:
            if not private_dm or not channel_id or not author_id:
                return "Proactive notifications are available only in your verified one-to-one DM with the bot."
            args = args[:2]
        expected_count = 1 if action in {"result", "history", "unwatch"} else 2
        if len(args) != expected_count or not _snowflake(args[0]):
            return USAGE
        task_id = args[0]
        row = db.execute(
            "SELECT status FROM commitments WHERE scope=? AND task_id=?",
            (scope, task_id),
        ).fetchone()
        if not row:
            return "No commitment with that ID belongs to you in this channel."
        if action == "unwatch":
            if (len(message_id), message_id) <= (len(task_id), task_id):
                return "This command predates the commitment; no change made."
            return suppress_notification(db, scope, task_id)
        if action == "history":
            state = notification_state(db, scope, task_id)
            label = "attempted (delivery unconfirmed)" if state == "attempted" else state
            return history(db, scope, task_id) + f"\nNotification: {label or 'not requested'}."
        if action == "result":
            state = job_state(db, scope, task_id)
            if state and state != "verified":
                return f"Worker job is {state}; no verified result exists."
            header, items = result_review(db, scope, task_id)
            if header.startswith("Verified report from plan "):
                acknowledge(db, scope, task_id, "verified")
            output = header
            for index, item in enumerate(items):
                line = f"\n{item['id']}: {_display(item['title'])}"
                if len(output) + len(line) > 1850:
                    output += f"\n{len(items) - index} additional items omitted for message length."
                    break
                output += line
            return output
        if row[0] != "open":
            return f"Commitment {task_id} is {row[0]}; execution is not authorized."
        if (len(message_id), message_id) <= (len(task_id), task_id):
            return "This command predates the commitment; no work executed."
        if action == "plan":
            if args[1].casefold() != "review":
                return "Available execution tool: review. No other tools are authorized."
            return plan_review(db, scope, task_id, message_id)
        if not _snowflake(args[1]):
            return USAGE
        if action == "queue":
            response = queue_review(db, scope, task_id, args[1], message_id, time.time())
            if notify:
                row = db.execute(
                    "SELECT authorization_id FROM commitment_jobs WHERE scope=? AND task_id=?",
                    (scope, task_id),
                ).fetchone()
                if row and row[0] == message_id:
                    assert channel_id and author_id
                    register_notification(db, scope, task_id, channel_id, author_id)
                    response += " One private outcome notification requested."
            return response
        state = job_state(db, scope, task_id)
        if state:
            return f"Worker job is {state}; use commitment: history {task_id}."
        return run_review(db, scope, task_id, args[1], message_id)
