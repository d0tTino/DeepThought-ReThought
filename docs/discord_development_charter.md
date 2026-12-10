# DeepThought Discord development charter

Goal: build a dependable, socially intelligent and useful Discord AI with a stable identity, evidence-backed memory, and permissioned agency.

Canonical base: dev. Use the canonical Discord gateway and event-driven service graph, not the legacy example bot, as the product path. Recheck the latest branch before each change. Use focused pull requests, regressions, and reproducible evaluation.

## Priority sequence
1. Runtime reliability and privacy boundaries: green CI, channel-local recent history, explicit authorization scopes for durable retrieval and storage, migration of legacy data, delivery idempotency, deployment smoke tests.
2. Participation and continuity: explicit reply/observe/silence decisions before expensive inference, correct addressee tracking, assistant-turn history, bounded queues, natural group conversation.
3. Memory and social intelligence: provenance, correction, expiry and consent; no hidden inference presented as fact; preserve stable persona without covert manipulation.
4. Useful tools and proactive assistance: scoped permissions, auditable actions, task execution, follow-ups and scheduling.
5. Multimodal and voice capabilities with explicit opt-in.

## Acceptance criteria
Use multi-party Discord replay scenarios, not text overlap alone. Track participation precision/recall, unauthorized context exposure (zero in adversarial fixtures), factual attribution, correction handling, duplicate delivery, latency, token cost, and recovery after restart. Prefer measured improvements over added complexity.

## Current checkpoint
The first change confines transient conversation history to actual Discord channel IDs, corrects attached-thread versus actual-thread routing, bounds memory, and adds regression fixtures. The legacy durable vector/graph/SQL and social paths remain unscoped or incompletely scoped; do not treat this checkpoint as complete privacy isolation. Audit ingress consent and downstream context fanout, then migrate storage and retrieval together. CI repair here is limited to obvious configuration defects; full workflow execution remains to be verified.


## Checkpoint 2: durable conversational recall

Discord-like input events now use an explicit channel-and-user namespace for
relational and multimodal conversational memory. Legacy unscoped rows are not
automatically imported. Shared vector and graph text ingestion/retrieval and
offline search are bypassed on this path until their authorization model is
implemented. The assembler forwards channel, thread, guild, message and recent
turn context to downstream providers. Missing Discord scope fails closed.
This is an intentionally conservative compatibility bridge, not a full
authorization system: legacy API access, perception embeddings, social
profiles, feedback adaptation, consent and deletion remain separate work.


## Checkpoint 3: source-backed episodic recall

A dedicated SQLite episode table uses exact channel/user scope and input ID as
its primary key. The Discord path ranks up to 256 prior messages with lexical
TF-IDF cosine similarity, intent hints, recency and salience, excluding the
current input. Typed conversational facts are reconstructed from selected
episodes with original source IDs and evidence metadata, not stored in the
shared graph. The existing whole-text SHA-1 embedding function is not semantic
and is not used here. No neural embedding model is required for this checkpoint.
Old unscoped or provisional scoped SQL records are not automatically imported.
Retention, consent, stronger semantic ranking and scoped graph traversal remain
future work.
