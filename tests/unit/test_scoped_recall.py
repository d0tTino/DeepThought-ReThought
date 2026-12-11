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


def test_irrelevant_high_salience_and_generic_queries_abstain():
    rows = [row("s", "a", "My favorite drink is tea", 1.0),
            row("s", "b", "I finished the garden", 1.0)]
    for query in ("quantum mechanics", "what is my favorite movie", "what is it"):
        assert recall_episodes(rows, scope="s", query=query, exclude_input_id="current",
                               limit=5, extract=extract) == ([], [], [])


def test_hypothetical_or_question_is_not_promoted_to_fact():
    for text in ("If my favorite drink is tea, what happens?", "My favorite drink is tea?",
                 '"My favorite drink is tea"', "Someone said my favorite drink is tea"):
        snippets, facts, evidence = recall_episodes(
            [row("s", "a", text)], scope="s", query="favorite drink",
            exclude_input_id="current", limit=5, extract=extract)
        assert snippets and evidence
        assert facts == []


def test_recency_does_not_fill_remaining_budget():
    snippets, facts, evidence = recall_episodes(
        [row("s", "new", "I finished the garden", 1.0), row("s", "old", "My favorite drink is tea")],
        scope="s", query="favorite drink", exclude_input_id="current", limit=5, extract=extract)
    assert len(snippets) == len(evidence) == 1
    assert facts == ["[memory:old] reported favorite (drink): tea"]


def dated(input_id, text, day, scope="s", salience=0.1):
    item = row(scope, input_id, text, salience)
    item["observed_at"] = f"2026-12-{day:02d}T00:00:00+00:00"
    return item


def real_extract(**kwargs):
    from deepthought.memory.fact_extractor import extract_typed_fact_triples_from_turn
    return extract_typed_fact_triples_from_turn(**kwargs)


def recall(rows, query, limit=5):
    return recall_episodes(rows, scope="s", query=query, exclude_input_id="current",
                           limit=limit, extract=real_extract)


def test_newer_explicit_favorite_beats_salient_older_report():
    rows = [dated("new", "Actually, my favorite drink is now coffee.", 11),
            dated("old", "My favorite drink is tea.", 10, salience=1)]
    snippets, facts, evidence = recall(rows, "What is my favorite drink?", limit=1)
    assert "coffee" in snippets[0]
    assert facts == ["[memory:new] reported favorite (drink): coffee"]
    assert "latest explicit report" in evidence[0]["uncertainty_reason"]


def test_historical_question_retains_older_report_and_provenance():
    rows = [dated("new", "My favorite drink is coffee", 11),
            dated("old", "My favorite drink is tea", 10)]
    snippets, facts, evidence = recall(rows, "What was my previous favorite drink?")
    assert len(snippets) == 2
    assert any("superseded" in text and "tea" in text for text in snippets)
    assert {item["artifact_id"] for item in evidence} == {"new", "old"}


def test_simultaneous_conflicts_are_not_arbitrarily_resolved():
    rows = [dated("new", "My favorite drink is coffee", 11),
            dated("old", "My favorite drink is tea", 11)]
    snippets, facts, evidence = recall(rows, "What is my favorite drink?")
    assert len(snippets) == 2
    assert all("unresolved" in item["uncertainty_reason"] for item in evidence)
    assert all("unresolved" in fact for fact in facts)


def test_precedence_is_scope_limited_and_does_not_apply_to_temporary_claims():
    rows = [dated("outside", "My favorite drink is soda", 12, scope="private"),
            dated("temporary", "My favorite drink is coffee today", 11),
            dated("old", "My favorite drink is tea", 10)]
    snippets, facts, evidence = recall(rows, "What is my favorite drink?", limit=1)
    assert "tea" in snippets[0]
    assert "outside" not in str(evidence)


def test_name_change_and_unknown_dates():
    rows = [dated("new", "Call me now Morgan", 11),
            dated("old", "My nickname is Alex", 10)]
    snippets, facts, evidence = recall(rows, "What is my nickname?")
    assert len(snippets) == 1 and "Morgan" in snippets[0]
    rows[0]["observed_at"] = "unknown"
    snippets, facts, evidence = recall(rows, "What is my nickname?")
    assert any("Alex" in item for item in snippets)
    assert not any("superseded" in item for item in snippets)


def test_multiple_favorites_and_separate_categories_are_not_overwritten():
    rows = [dated("new", "My favorite drink is coffee and tea", 11),
            dated("old", "My favorite drink is tea", 10),
            dated("movie", "My favorite movie is Alien", 11)]
    snippets, facts, evidence = recall(rows, "What is my favorite drink?")
    assert any("coffee and tea" in item for item in snippets)
    assert any("My favorite drink is tea" in item for item in snippets)
    assert not any("Alien" in item for item in snippets)
