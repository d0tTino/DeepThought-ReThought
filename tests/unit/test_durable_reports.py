"""Real SQLite consolidation and source-backed scoped recall."""
import sqlite3
from deepthought.memory import durable_reports as d
from deepthought.memory.scoped_recall import recall_episodes
from deepthought.memory.fact_extractor import extract_typed_fact_triples_from_turn
from deepthought.services.discord_episode_policy import EpisodeInspector
from deepthought.services.memory_scope import channel_memory_key


def add(db, text, day=10, scope="s", ident="1"):
    for sql, params in d.statements(scope, ident, text, f"2026-12-{day:02d}T00:00:00Z"):
        db.execute(sql,params)


def rows(db, scope="s"):
    db.row_factory = sqlite3.Row
    return [dict(row) for row in db.execute(d.SELECT,(scope,d.MAX_ROWS))]


def recall(db, query, recent=None):
    return recall_episodes(recent or [], scope="s", query=query, exclude_input_id="current",
                           limit=3, extract=extract_typed_fact_triples_from_turn,
                           durable_rows=rows(db))


def test_preserves_explicit_report_beyond_episode_window():
    with sqlite3.connect(":memory:") as db:
        db.execute(d.SCHEMA)
        add(db,"My favorite drink is tea")
        recent = [dict(scope="s",input_id=f"recent{i}",text="Ordinary conversation",
                       observed_at="2026-12-11T00:00:00Z",salience=0.2) for i in range(256)]
        snippets,facts,evidence = recall(db,"What is my favorite drink?",recent)
        assert len(snippets)==1 and "tea" in snippets[0]
        assert evidence[0]["artifact_id"]=="1"
        assert evidence[0]["extraction_method"]=="scoped_durable_report"
        assert recall(db,"What is the weather?",recent)==([],[],[])


def test_newer_report_replaces_older_and_late_replay_cannot_restore():
    with sqlite3.connect(":memory:") as db:
        db.execute(d.SCHEMA)
        add(db,"My favorite drink is tea",10)
        add(db,"Actually, my favorite drink is now coffee",11,ident="2")
        add(db,"My favorite drink is tea",10)
        assert len(rows(db))==1
        assert "coffee" in recall(db,"favorite drink")[0][0]


def test_conflict_is_bounded_and_newer_report_resolves_it():
    with sqlite3.connect(":memory:") as db:
        db.execute(d.SCHEMA)
        for i,value in enumerate(("tea","coffee","water")):
            add(db,"My favorite drink is "+value,ident=str(i))
        assert len(rows(db))==2
        assert all("unresolved" in e["uncertainty_reason"] for e in recall(db,"favorite drink")[2])
        add(db,"My favorite drink is juice",11,ident="4")
        assert len(rows(db))==1
        assert "juice" in recall(db,"favorite drink")[0][0]


def test_only_explicit_single_values_and_exact_scope():
    with sqlite3.connect(":memory:") as db:
        db.execute(d.SCHEMA)
        for text in ("My favorite drink is tea today","My favorite drink is tea and coffee",
                     "If my favorite drink is tea","I like tea","My favorite drink is tea?",
                     "My favorite drink is tea\u202e"):
            assert not d.statements("s","1",text,"2026-12-10T00:00:00Z")
        add(db,"My favorite drink is soda",scope="other")
        assert recall(db,"favorite drink")==([],[],[])


def test_durable_slot_cap_and_read_only_inspection(tmp_path):
    path=tmp_path/"memory.db"
    scope=channel_memory_key("123","456")
    with sqlite3.connect(path) as db:
        db.execute(d.SCHEMA)
        for i in range(70):
            category="item "+chr(97+i//26)+chr(97+i%26)
            add(db,"My favorite "+category+" is example",scope=scope,ident=str(i))
        add(db,"My favorite drink is SECRET",scope="other")
        assert len(rows(db,scope))==64
        assert len(rows(db,"other"))==1
    output=EpisodeInspector(path).inspect(channel_id="123",author_id="456",action="durable",
        private_dm=True,participation_reason="direct_message")
    assert "64" in output and "SECRET" not in output
