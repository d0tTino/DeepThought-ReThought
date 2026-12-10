from deepthought.memory.scoped_recall import recall_episodes


def row(scope, input_id, text, salience=0.1):
    return dict(scope=scope, input_id=input_id, text=text, salience=salience,
                observed_at="2026-12-10T00:00:00+00:00")


def extract(**kwargs):
    if "favorite" in kwargs["message"]:
        return [{"predicate": "favorite", "object_value": "tea",
                 "attributes": {"category": "drink"}}]
    return []


def test_recall_prefers_relevant_older_memory_and_checks_scope():
    rows = [
        row("public", "current", "favorite drink"),
        row("private", "secret", "favorite drink secret"),
        row("public", "recent", "the weather is chilly"),
        row("public", "old", "my favorite drink is tea"),
    ]
    snippets, facts, evidence = recall_episodes(
        rows, scope="public", query="favorite drink", exclude_input_id="current",
        limit=1, extract=extract,
    )
    assert snippets == ["[memory:old] my favorite drink is tea"]
    assert facts == ["[memory:old] reported favorite (drink): tea"]
    assert evidence[0]["artifact_id"] == "old"
    assert evidence[0]["uncertainty_reason"]


def test_recall_deduplicates_and_keeps_conflicting_statements():
    rows = [row("s", "new", "I prefer coffee"), row("s", "old", "I prefer tea"),
            row("s", "duplicate", "I prefer tea")]
    snippets, _, evidence = recall_episodes(
        rows, scope="s", query="prefer", exclude_input_id="current",
        limit=3, extract=extract,
    )
    assert len(snippets) == 2
    assert len(evidence) == 2
    assert any("coffee" in snippet for snippet in snippets)
    assert any("tea" in snippet for snippet in snippets)


def test_recall_no_scope_returns_nothing():
    assert recall_episodes([], scope="", query="x", exclude_input_id="x",
                           limit=4, extract=extract) == ([], [], [])
