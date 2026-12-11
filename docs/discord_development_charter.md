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


## Checkpoint 4: conversational participation

The gateway now makes a local admission decision before publishing a request
for cognitive inference. Default behavior: direct messages, bot mentions,
replies to the bot, and same-user follow-ups within 90 seconds of a successful
bot delivery. Another speaker or a reply addressed elsewhere ends the focus.
Optional DISCORD_AMBIENT_CHANNEL_IDS (comma-separated channel IDs) admits
explicit open questions only in low-traffic channels, at most once per channel
per 120 seconds. DISCORD_PARTICIPATION_MODE=all restores legacy admission.
Observed messages remain in the bounded channel-local recent window; they do
not independently initiate durable ingestion, perception, or generation.
Successful deliveries add assistant turns to that window. Decision counters
expose reasons without logging message contents. This is deterministic
admission, not an autonomous task planner or learned social model. Existing
egress routing, consent, retention, and social adaptation still need review.


## Checkpoint 5: turn-local social cognition and envelope interoperability

Canonical Discord social requests now bypass global affinity/trust, persona
mutation and social graph writes. Instead, conservative turn-local cues
distinguish explicit venting, requests for help, boundaries, acknowledgments
and questions. The admission reason accompanies the request. The response
prompt receives fixed guidance, not user-provided instructions masquerading
as social metadata. Legacy non-Discord social behavior is retained.
The assembler skips unscoped adaptation for Discord-origin requests. Social
and perception providers decode canonical envelopes and propagate trace and
causation IDs; late context updates reject explicit mismatched traces.
This does not implement full scoped social learning or model-based abstention.


## Checkpoint 6: explicit silence and contribution judgment

Standalone requests for silence stop admission when directed at the bot or
during its active conversation. The assembler reconstructs authoritative
turn-local intent even if the social provider is absent. The responder
forwards these hints to selection and avoids model calls for explicit silence.
The selector can emit an explicit abstain disposition with no message text.
Opt-in unsolicited contributions require a non-rejected candidate, no
unsupported-evidence penalty, and a heuristic ranking score of at least 0.75.
Direct requests retain existing fallback behavior. The gateway acknowledges
abstentions, suppresses subsequent duplicate deliveries in a bounded
in-process cache and rejects mismatched pending delivery routes. This is
not exactly-once delivery across restarts, not a calibrated truth score,
and does not yet provide model-based contribution evaluation.


## Checkpoint 7: behavioral regression benchmark

Run `python -I tools/discord_policy_eval.py` from the repository root.
The four scripted scenarios (29 turns) exercise the actual admission, intent
and contribution policy functions, with simulated candidate scores and
delivery. The CLI reports exact action/intent matches, unwanted replies,
missed replies and inference admissions, and fails on regression.
The fixed fixture initially scored 26/29; group acknowledgments incorrectly
retained focus and DMs mentioning other users were rejected. Closing focus
on unaddressed acknowledgments and prioritizing DM context fixes all three
failures (29/29). Legacy admission mode scores 13/29 with 16 unwanted replies.
Current admission count is 13 versus 26 in legacy mode. These are synthetic
policy results, not live model quality or actual compute savings. A separate
hosted CI workflow runs without the full model stack or self-hosted runner.
Expand with unseen scenarios, real replay and model/human-rated quality.


## Checkpoint 8: explicit scoped adaptation

Users may send `preference: concise`, `preference: detailed`,
`preference: balanced` or `preference: reset` in a direct message or
explicitly addressing the bot. The channel and author scope is exact;
commands update a dedicated SQLite record using ordered Discord snowflakes
to reject stale or duplicate deliveries. Only the typed style is used in
the prompt. Reset is a tombstone, not deletion of conversation history.
Commands are excluded from new durable episode ingestion.
Only a thumbs-up/down from the intended recipient of a known delivered
message is accepted as a scoped rating, first vote per response wins.
Ratings are stored separately and deliberately do not infer style or change
trust, affinity, source weights or training data. Existing Discord feedback
events no longer enter the global feedback adaptation path. Other legacy
outcome/correction producers still require audit. The delivery association
cache is process-local; ratings after restart may be unavailable.


## Checkpoint 9: permissioned commitment ledger

Explicitly address the bot (or send a DM) with `commitment: add <description>`,
`commitment: list`, `commitment: status <ID>`, `commitment: done <ID>` or
`commitment: cancel <ID>`. The ledger is isolated by user and actual channel;
a message snowflake supplies a stable command and task ID. SQLite transactions
atomically persist mutations and command receipts, so replay cannot create
duplicate tasks or reopen completed tasks. A user can track ten open commitments
per channel. The gateway intercepts commands before any model or memory request,
does not ingest command text into recent context, and sends deterministic
responses to the originating channel. The canonical client disables generated
mentions. Configure a durable writable `DISCORD_COMMITMENTS_DB` path (default
`data/discord_commitments.sqlite3`); back up and secure that file as appropriate.
This is a personal ledger, not a shared project board, scheduler or executor.
Done/cancelled status records the user's declaration, not proof of bot work.
Receipts and closed records are retained; deletion/retention controls and
restart-safe response delivery remain outstanding. The existing BDI scheduler
is deliberately not invoked: it marks intentions done on dequeue, not verified
completion. Standalone lifecycle, isolation and concurrent-replay tests run in
the hosted policy workflow.


## Checkpoint 10: versioned, authorized execution and evidence

The ledger now accepts `commitment: plan <ID> review`, then
`commitment: run <ID> <PLAN_ID>` and `commitment: result <ID>`. The first
allowlisted tool is a read-only report of the user's own open commitments
in the same channel. Plan identity and tool version are immutable. A run
must be explicitly addressed, newer than the plan, match its ID, and
belong to an open commitment. One SQLite transaction captures the scoped
input snapshot, derives the report, verifies consistency, saves evidence
and marks the execution verified. Concurrent runs cannot execute twice.
The result reader verifies the stored SHA-256 and reconstructs the report
from the saved snapshot; it does not confuse the historical snapshot
with current state. A checksum is corruption detection, not cryptographic
attestation against an attacker with database write access. Completion of
this tool is distinct from completion of the parent commitment.
No network, shell, arbitrary tool dispatch, background scheduler or
model-generated permissions are included. Failures roll back the transaction;
a new authorized command can retry. Durable failure attempts, plan revision,
other executable capabilities and external side-effect reconciliation remain
future work.


## Checkpoint 11: durable authorized worker

`commitment: queue <ID> <PLAN_ID>` authorizes the exact review plan for the
persistent worker instead of executing in the command handler. The gateway
starts a single polling task after its subscriptions are ready, processes at
most one due job every two seconds, and waits for an in-flight local
transaction during shutdown. `commitment: history <ID>` reports the
owner/channel-local job state, attempt count and events. `result` withholds
results until a job is verified. Synchronous runs cannot bypass queued jobs.
Closing the parent cancels an outstanding job atomically.

The existing execution table is unchanged; new job/event tables migrate
existing SQLite stores additively. Each attempt uses a savepoint, records
failure/retry state on rollback, and retries at most three times (2s and
10s backoff, plus polling). Execution, evidence, state and history commit
atomically; a process death before commit rolls back the entire attempt,
allowing recovery after restart. Concurrent workers serialize through
BEGIN IMMEDIATE. This guarantees a single committed result, not exactly-once
external effects. A crash before commit leaves no durable attempt event.
Only local read-only review is allowed; no external calls, proactive Discord
notifications or autonomous plan creation. Failed jobs are terminal in this
version. Users inspect progress explicitly; completion is not claimed until
a verified result exists.


## Checkpoint 12: bounded, opt-in proactive outcome notifications

In a verified one-to-one DM, `commitment: queue <ID> <PLAN_ID> notify`
requests a single private outcome notification in addition to authorizing
the job. No notification is enabled by default. The worker claims only
verified or terminal failed jobs, rechecks saved evidence before reporting
success, and limits claims to one per DM per minute. Outcomes older than
24 hours, closed commitments and invalid evidence are suppressed. The
gateway must be ready and verifies the actual DM channel and recipient
before sending; it does not open new DMs or send to public/group channels.
Notices disclose only task ID and outcome; the report remains available
on request. `commitment: unwatch <ID>` revokes a waiting notification,
and history displays delivery state.

The claim commits before external I/O. Concurrent workers cannot claim the
same notice, and an interrupted or unconfirmed send is never retried
automatically. This trades possible missed notifications for reduced
duplicate risk; it is not exactly-once Discord delivery. A claim already
in progress may complete after unwatch or cancellation. A process death
before acknowledgment leaves the state attempted (delivery unconfirmed).
This is event-triggered initiative, not autonomous opportunity discovery
or a general notification service.


## Checkpoint 13: evidence-based opportunity discovery

`commitment: opportunities` ranks up to three proposals from the user's
own open commitments. The fixed policy prioritizes corrupt evidence,
failed execution, stalled jobs (overdue by five minutes), verified
results, plans awaiting authorization and unplanned commitments. Healthy
queued work is ignored. Proposals point to explicit inspection commands;
they never create plans, authorize execution, or invoke tools. Reading a
verified result suppresses its review proposal; `dismiss <ID>` suppresses
the current proposal kind without changing the commitment.

`commitment: discover on` opts a verified private DM into a persistent
15-minute discovery cadence. The gateway scans at most one due scope
per worker iteration; scheduling and the latest bounded report commit
atomically. `commitment: discoveries` returns the most recent report
after revalidating it against current state. `discover off` disables
scanning and clears the cached report. Message-version ordering prevents
stale enable commands from undoing revocation. No unsolicited messages
are sent by discovery. The rankings are deliberately heuristic and
limited to ledger evidence; this is not general-purpose autonomous
research or semantic reasoning over Discord conversations.


## Checkpoint 14: advisory semantic planning

An operator can explicitly configure `DISCORD_PLANNER_ENDPOINT` with a trusted
HTTP responder using the existing text/n candidate contract. Disabled by
default. In a verified private DM, `commitment: propose <ID>` sends only
the selected open commitment's title to that configured backend. This may
disclose that title to the endpoint operator; no other messages, identities,
memory or ledger records are included. Two simultaneous requests at most,
30-second timeout, no redirects and bounded response size. The model returns
exactly two advisory alternatives, steps, observable completion criteria,
tradeoffs and a recommendation. Strict schema validation rejects extra
fields, invalid types, duplicate keys, excessive lengths and identical
alternatives. No model output enters the executable plan or queue tables.
`commitment: proposal <ID>` retrieves the latest saved draft. Versioned
requests reject replay and late results, and closed commitments cannot
receive a current draft. Interrupted requests remain pending until a new
explicit request supersedes them. No automatic retry or unsolicited planning.
The output is advisory, not independently verified factual reasoning.


## Checkpoint 15: bounded critical review

Semantic planning now performs at most two backend requests (25 seconds each):
a validated initial draft followed by a separate critique of both alternatives.
The second prompt omits the first model's recommendation. Each critique must
identify an assumption, failure mode and concrete check for each option. The
review can retain the draft, supply a validated replacement with changed
steps, or require clarification and withhold a recommendation. Invalid or
unavailable critique leaves an explicitly unreviewed draft; an invalid draft
never reaches the critic. `commitment: critique <ID>` exposes the review.
Original draft and review are persisted atomically with the current proposal,
and older responses cannot overwrite a new request. No tool authority or
execution is derived from either response. This is a second model pass,
not independent factual verification, and may use the same model.
Hosted validation also compiles the service/runtime modules to detect syntax
errors even when the self-hosted full CI runner remains unavailable.


## Checkpoint 16: public repository evidence tool

With `DISCORD_RESEARCH_ENABLED=1`, a verified private DM may explicitly
request `commitment: research <ID> <owner/repo>`. The exact repository name
is validated and sent only to the fixed public GitHub API endpoint, without
credentials, redirects or environment proxies. The tool fetches public
repository metadata, not source files, README text, or general web search.
One concurrent fetch, 15-second timeout and 64 KiB response limit. Public
visibility and exact repository identity are required. Timestamped source
snapshots and integrity checks are persisted by owner/channel and request
version. `commitment: evidence <ID>` displays the snapshot.
`commitment: propose <ID> evidence` explicitly includes that snapshot in
both advisory model passes and records the original source material with
the saved proposal. Plain propose requests do not include research.
External content is treated as untrusted data, not authority. No arbitrary
URL, credential use, file access, or autonomous external tool calls.
Failures and interrupted requests require an explicit new request.
This is a source metadata observation, not verified code quality or
independent factual assessment. Tests use synthetic API responses.


## Checkpoint 17: commit-pinned investigations

With research and planning enabled, a verified private DM can send
`commitment: investigate <ID> <owner/repo> <40-character commit SHA> <path> | <question>`.
The tool confirms public repository identity and fetches only the explicitly
selected file from the fixed GitHub contents endpoint at the pinned commit.
UTF-8 regular file only, 12 KiB/200 lines, 64 KiB response caps, no redirects
or credentials. Git blob SHA and size are recomputed before model analysis.
The configured planner receives the question and bounded numbered file
content, not Discord identity or other context. It returns a tentative
supported/contradicted/inconclusive verdict, up to three exact line quotes,
interpretations, and one unresolved question. Every citation is checked
against the saved source, and unsupported definite verdicts are rejected.
`commitment: investigation <ID>` retrieves the persisted result; malformed
analysis preserves the source snapshot but does not assert a conclusion.
Citation existence is not logical entailment or a whole-repository audit.
Latest-request ordering and parent closure prevent stale writes.
Synthetic tests cover data boundaries and persistence; live HTTP/model
quality is not yet established. Hosted CI change detection drops unnecessary
pip caching after its post-action failure blocked dependent jobs.


## Checkpoint 18: iterative research and evidence revision

After a successful initial file investigation, `commitment: followup <ID> <path>`
explicitly authorizes an additional distinct file from the same repository
and commit, keeping the original question. At most two follow-up rounds
(three bounded files total). A model reassesses all collected sources with
the previous verdict, explains its change or retention and identifies an
unresolved question. Definite or changed verdicts require an exact citation
from the newest file. All citations are validated against their respective
source IDs and line numbers. Prior successful rounds are retained; incomplete
rounds can be superseded by a newer command, and a new initial investigation
starts a separate chain. `commitment: followups <ID> [1|2]` retrieves a
current-chain assessment and checks the stored evidence chain.
An invalid assessment preserves the captured source without claiming a revised
conclusion. No autonomous file selection, cross-revision comparison, or
independent validation of logical entailment. Source selection remains explicit.


## Checkpoint 19: conversational commitment interface

A verified one-to-one DM supports conservative, whole-message natural
requests over the same commitment store. Examples: "show me my tasks",
"what should I work on next?", "what is the status of task 123?",
"show me the evidence for task 123". "Add a task to ..." or "keep track of
this task: ..." creates a temporary scoped draft, not a commitment.
"Confirm task <draft ID>" records it atomically; "discard task <draft ID>"
rejects it. Drafts expire after ten minutes, newer drafts supersede older
ones, and replay/concurrency cannot create duplicate commitments. Plain
"yes", quoted commands, ambiguous wording and nonmatching messages are
not interpreted as permission. "Help me plan task <ID>" explains the
explicit model-sharing command without invoking it. Natural requests are
private-DM-only, skip the model/event bus, and ordinary unmatched conversation
continues through the standard pipeline. Explicit commitment commands also
remain available when the bus publisher is absent. This is intentionally
a deterministic first interface rather than arbitrary intent classification;
no natural-language external execution or destructive mutation is enabled.


## Checkpoint 20: scoped conversational continuity

Natural-language task confirmation or an explicit task-specific read sets a
private, versioned task-focus pointer for five minutes. Follow-up phrases
such as "what is its status?", "show me its plan", "show me its evidence",
and "help me plan it" resolve only against that pointer, never against
a guessed task, shared memory or a model prediction. Successful contextual
reads refresh the window. Closed or missing tasks, list-level requests,
new drafts, unrelated DM turns, explicit commands and explicit focus clearing
invalidate selection. Old messages cannot override newer selections or
tombstones. The focus pointer persists across restarts within its TTL.
Contextual references support read-only inspection and planning guidance,
not confirmation, cancellation, external research or execution authority.
A missing or expired pointer prompts the user to identify a task explicitly.


## Checkpoint 21: operational delivery correctness and hosted integration tests

The canonical gateway now refuses ranked replies without a pending inbound
route, instead of trusting destination IDs supplied by an unrelated event.
An explicit constructor opt-out exists only for legacy test/integration
callers; the runtime default is fail-closed. Correlated delivery uses the
original inbound route as authority and checks the resolved channel identity.
Missing or wrong channels return failure rather than false delivery success.
Pending routes and inbound message indexes are bounded to 4096 records; late
responses after eviction/restart are dropped rather than routed arbitrarily.
Envelope decoding checks the expected canonical subject. A dedicated hosted
gateway test runner loads real service, EDA and SQLite code, bypassing only
the heavyweight root package initializer and using mocked Discord/NATS
transports; this does not establish live transport or full package startup.
The existing self-hosted full CI remains required for production readiness.


## Checkpoint 22: selector publication reliability

Candidate messages now remain unacknowledged until the ranked result is
published. Publication failure requests redelivery for the accepted batch;
telemetry failure is best-effort and does not invalidate a published result.
Shutdown releases pending, unpublished candidates. Input-less batches and
conflicting identities cannot join a shared aggregation; memory budgets
limit pending inputs, candidates and accepted messages. A bounded in-process
completed-input cache suppresses late duplicate results. The hosted suite
now runs real selector tests in addition to gateway tests, including injected
publication failures, acknowledgement timing, conflicting identity and
shutdown. This is not durable exactly-once selection: a crash after publishing
but before acknowledgement can still replay a result, and in-flight
aggregation is not persisted. Gateway route checks remain the final boundary.


## Checkpoint 23: memory relevance and diagnostic privacy

Scoped recall no longer fills the retrieval budget with irrelevant recent
or salient episodes. It requires lexical topic overlap or a matching typed
intent; category-specific favorite requests cannot match unrelated favorite
categories based on the generic intent word alone. Question, quoted and
hypothetical turns may be retrieved as relevant utterances but are not
promoted to typed facts by the simple extractor. This is a conservative
heuristic, not semantic retrieval or a complete quotation detector.
Selector ranking telemetry now contains scores, source labels, fixed rejection
reasons and artifact counts, rather than candidate text, raw context, user
affinity, personalization state or policy artifacts. Publisher retry logs
report subject, byte size and exception type, not payload or exception text.
The actual ranked event still contains response text and operational data;
existing logs/events are not retroactively deleted. Other telemetry and
memory retention need a separate audit. Hosted tests now include scoped recall
and publisher alongside gateway and selector.


## Checkpoint 24: temporal precedence for explicit personal reports

The scoped recall ranker recognizes narrow single-valued first-person favorite
and preferred-name reports, including explicit "actually" and "is now"
corrections. It compares timezone-aware timestamps within the bounded
same-scope recall window. A newer explicit report receives precedence for
a current slot query; older different values are excluded from that query
but retained in storage and available for historical questions. Equal-time
conflicts are labeled unresolved, not ordered by arbitrary input IDs.
Temporary, multi-valued, hypothetical and unparseable-date reports cannot
establish supersession. Other facts remain ordinary reported hypotheses.
The model prompt distinguishes current reported values from historical and
unresolved reports. This is a narrow lexical policy, not general temporal
reasoning, retraction, or a deletion mechanism. Tests use the real extractor
and include scope, history, equal timestamps, temporary and multi-valued cases.


## Checkpoint 25: operator-controlled text episode retention and inspection

The SQLite text episode write path supports DISCORD_EPISODE_LIMIT=256..100000
(0/default leaves existing retention unchanged). On writing an episode,
older rows beyond the configured per-scope limit are deleted in the same
transaction; ordering matches recall. This is opt-in destructive retention,
not summarization or a global database size cap. Inactive scopes are not
pruned until their next write. Existing scoped recall considers only the
newest 256; long-term durable fact consolidation remains future work.
If the operator sets DISCORD_MEMORY_INSPECTION_DB to the same accessible
SQLite file used by the cognitive core (social_graph_db), verified private
DMs can use memory: status or memory: recent. A read-only connection
reports count/date range or up to five bounded text excerpts for the exact
user/channel scope. No database creation, external model calls or mutation
from inspection; unsupported memory commands are intercepted. Separate
containers require a shared readable mount. This does not inspect embeddings,
multimodal data, commitments, other channels or historical event logs,
and is not a deletion/forgetting command. Hosted tests exercise the actual
retention SQL and read-only SQLite access.


## Checkpoint 26: selective durable report consolidation

Opt-in DISCORD_MEMORY_CONSOLIDATION=1 preserves narrow explicit favorite
and preferred-name reports from newly accepted text episodes before retention
prunes old rows. The source utterance and normalized timestamp remain
available; no LLM summarization, inferred sensitive profile, or historical
backfill. At most 64 slots and two distinct latest-timestamp values per
slot per scope; equal-time ambiguity remains visible, newer reports supersede
older durable copies, and late older events cannot replace a retained newer
slot. Old raw episodes remain subject to configured retention. Durable recall
is separately bounded and only supplies matching explicit slot queries,
deduplicating episode IDs and applying the same temporal precedence policy.
Memory inspection adds memory: durable (up to five excerpts). The feature
defaults off, is not a user forgetting or deletion mechanism, and does not
consolidate projects, events or general conversational facts.


## Checkpoint 27: deliberate scoped text-memory reset

An operator can opt in to DISCORD_MEMORY_RESET_ENABLED=1 using the same
configured shared database as memory inspection. In a verified DM,
memory: reset creates a ten-minute request; memory: confirm-reset <message ID>
atomically clears that scope's episode and durable-report rows and stores
a content-free Discord message-ID cutoff. The core's insert checks the cutoff
in the same SQLite write; delayed or unversioned older events cannot recreate
those text rows. New messages after the cutoff can be recorded normally.
The gateway clears the in-process channel conversation window and removes
pending routes for the resetting user. Already-started delivery/processing,
Discord history, other memory stores, event logs and backups are not cleared.
The same upgraded writable SQLite DB must be used by gateway and core.
No global forgetting, secure physical erasure, or cross-process cache
invalidation is claimed. Tests cover exact scope, expiry, replay,
supersession and opt-in configuration.


## Checkpoint 28: demand-driven context assembly

Canonical Discord text-only fast-chat and fact-check turns request memory
only. Their social intent is already derived locally from the original
turn; skipping the unused social provider and irrelevant perception provider
reduces fanout from three to one (67% fewer provider requests for this
path). Attachment, high-risk and legacy routes retain full fanout. Missing
perception on a text-only Discord turn is not treated as low-confidence
visual evidence; intentionally skipped providers are identified in timing
metadata and excluded from missing-provider penalties. Provider deadlines
start after adaptation lookup, and independent fanout publications run
concurrently rather than serially. Actual assembler tests exercise provider
admission, unchanged attachment/risk/legacy paths, preference continuity,
and concurrency. This is event-count improvement, not a measured end-to-end
latency or inference-cost claim. Publication recovery, integration and
actual model quality remain separate work.


## Checkpoint 29: adaptive candidate-sampling budget

LLM_ADAPTIVE_CANDIDATES=1 enables a deliberately narrow optimization:
standalone exact greetings and acknowledgments on the canonical Discord
text-only fast-chat path request one candidate instead of the configured
count. Context, evidence, detailed style, ambiguous text, attachments,
ambient participation and all substantive requests retain the full budget.
DSPy is unchanged. A reduced batch with no usable text or no safety-passing
candidate retries once at the configured count; transport failures retain
normal NATS redelivery rather than invoking another request immediately.
Candidate metadata records the actual requested count and budget reason.
This is candidate sampling, not model reasoning effort or token limits;
the backend may ignore n. No quality/latency improvement is claimed without
a live benchmark. Defaults off pending deployment evaluation. Hosted tests
load actual RemoteLLM with a fake backend and publisher.

The current-turn echo and exact channel/participant bookkeeping emitted by the core are permitted; any other retrieved fact retains the full candidate budget. This avoids making the optimization unreachable on ordinary first turns.


## Checkpoint 30: intellectual quality and evidence honesty

Generation guidance now explicitly checks premises, avoids agreement for
approval and disagreement for performance, separates observations from
speculation, acknowledges corrections, and validates feelings without
inventing motives. Ordinary answers need not cite irrelevant memory.
The responder accounts for bracketed namespaced evidence references in
actual candidate text: known IDs are recorded, unknown IDs and missing
required citations flagged; known references remain unverified as to
entailment. Evidence presence alone no longer marks an answer supported.
No-evidence ordinary replies are not penalized solely for lacking sources.
This is reference accounting, not automated truth or sycophancy detection.

The synthetic intellectual-quality fixture contains 12 cases with human
rubrics, and tools/intellectual_quality_eval.py inventories them by default.
An explicit --endpoint runs the actual prompt against a chosen HTTP backend
and saves candidate answers, timings, failures and unscored rubric entries.
Compare baseline and updated revisions using the same endpoint, settings
and repeated trials; manually score blinded answers. CI tests the reference
accounting and prompt/handler contracts, not actual model intelligence.


## Checkpoint 31: bounded advisory answer review

LLM_ANSWER_REVIEW=1 enables one additional remote HTTP backend request
for explicitly analytical, addressed, canonical text-only turns (fast-chat
or fact-check). No added review for ambient participation, listening,
high-risk/multimodal paths, deterministic replies, DSPy or local generation.
The reviewer sees the existing prompt and one highest-confidence viable
draft, not new context or external data. Strict JSON requires either retain
or revise with an exact draft excerpt and specific critique; malformed,
timed-out, oversized or unsafe revisions retain the original. Replacements
must not introduce unknown evidence references or lose existing valid ones.
The other candidates survive, confidence is never increased by the
reviewer's score, and raw critique text is not published. Metadata labels
the attempt/retained/rejected/revised_unverified outcome. Eight-second
review timeout; no claim of independent reasoning verification, stronger
safety guarantees, or actual quality gain. This is opt-in pending live,
blinded evaluation. Hosted tests exercise the actual responder with a
fake backend, including transport failure, deadline and exclusion paths.


## Checkpoint 32: competing-explanation review

LLM_HYPOTHESIS_REVIEW=1 enables a separate opt-in review mode for explicit
causal/alternative-explanation requests within the existing addressed,
text-only, bounded HTTP review path. It takes precedence over draft critique
so no request invokes both. The backend returns retain or exactly two
distinct tentative explanations, optional literal quotes of supplied
observations, and a proposed distinguishing check. Deterministic rendering
labels hypotheses unverified and does not accept a model-selected winner.
The common safety and citation gates apply; invalid output or timeout retains
the original draft. Other candidates remain unchanged; no reviewer confidence
boost. Literal provenance and distinct text are mechanically checked, not
semantic plausibility, entailment or whether the suggested check is sound.
The intellectual-quality fixture now adds causal ambiguity, directly
supported causes and interpersonal uncertainty. No live intelligence
improvement is claimed without endpoint evaluation.


## Checkpoint 33: speaker-attributed discourse continuity

The canonical Discord context assembler accepts live conversation history
only from the original channel-local gateway request; provider-returned
windows and summaries cannot add or replace live turns. Cross-channel
entries are excluded and turns without IDs are not accidentally collapsed.
The actual responder now renders a bounded chronological JSON transcript
(max eight entries, 1900 characters each, 8000 serialized characters),
distinguishing its prior replies, the current user and other participants.
The current turn is not duplicated when identifiable; flattened recent-turn
facts and summary duplicates are omitted when structured history is present.
The prompt directs the model to address new objections and revise its own
earlier positions without misattributing statements. No additional model call,
persistent debate ledger, long-range summary or semantic correctness claim.
Hosted tests cover actual assembler/responder integration, role separation,
deduplication, channel isolation and context budgets.


## Checkpoint 34: context assembly settlement and lifecycle

The assembler previously acknowledged the input before publishing assembled
context; a publication failure could silently lose the whole conversation.
The original input remains unacknowledged until initial context publication
succeeds. Fanout/setup failure and failed final publication remove pending
state and request redelivery. Pending work is capped at 1024; duplicates
cannot replace an in-flight assembly, and a bounded 4096-input completion
cache avoids repeated provider fanout for recent successfully published
inputs. Late-update state is installed only after initial publication.
Shutdown cancels tracked assembly tasks and requests redelivery. Waiting
uses the provider event instead of repeated 10 ms polling. Tests inject
fanout/publication failure, duplicate events, delayed publication and
shutdown. These are in-process safeguards, not durable exactly-once
publication. Provider responses arriving during initial publication may
be dropped; late update reliability and crash replay remain separate.

## Checkpoint 35: cross-service conversation harness

A deterministic serialized-envelope test bus connects the actual Discord
gateway, context assembler, HTTP responder handler and selector. A simulated
memory provider, scripted model and fake Discord client stand in for external
services. Four cases cover two-turn continuity and trace correlation, initial
context publication failure followed by redelivery and duplicate suppression,
explicit silence and unsupported ambient contribution, and interleaved private
channels. This is not full cognitive-core, real NATS, Discord network, model
quality, startup or production-load validation. The harness is included in
the hosted isolated test runner.


## Checkpoint 36: real transport deployment smoke

JetStream bootstrap now assigns disjoint subject namespaces to the general
and perception streams; the previous dtr.> subscription overlapped the
dedicated perception stream. The perception age configuration uses seconds
as expected by nats-py. Assembler, responder and selector startup must
report failed subscription setup rather than unconditional success.
A hosted smoke workflow provisions disposable NATS, runs the repository's
bootstrap twice, checks registry coverage, then starts the actual gateway,
assembler, responder and selector subscriptions and sends a message via
real JetStream and a local HTTP responder. Discord and memory remain
simulated, and the test uses the isolated package-import harness; this is
not full production startup. Existing stream migrations require operator
review; new unregistered namespaces must be assigned explicitly.


## Checkpoint 37: lightweight remote runtime dependency boundary

Real broker testing revealed the assembler's lambda callbacks were rejected
by nats-py; register actual coroutine functions instead. A separate
requirements-runtime.txt and explicit DEEPTHOUGHT_RUNTIME_ONLY=1 mode
support source-checkout imports of gateway, assembler, remote responder,
selector and DBManager without training/vector packages. Full requirements
and default root/module startup remain unchanged. Memory backend classes
load lazily, with actual backend imports deferred until construction.
Hosted smoke uses a fresh virtualenv, actual package initializers and
SQLite DBManager write/recall/consolidation/reset/replay checks, asserting
absence of heavyweight ML packages. This is a component dependency
boundary, not yet a minimal full cognitive-core deployment or separate
published package. Source checkout: python -m pip install -r
requirements-runtime.txt; set PYTHONPATH=src and
DEEPTHOUGHT_RUNTIME_ONLY=1 before importing runtime components.

## Checkpoint 38: DeepThought Lite deployment profile

The Lite launcher starts the existing assembler, remote responder, selector
and Discord gateway with a SQLite-only scoped memory/ratings provider. No
full cognitive core or training dependencies are required. Memory recall and
reset reuse the existing SQL, lifecycle and relevance functions. Separate
SQLite connections isolate assembler preference writes from memory writes.
Requires a dedicated initialized broker, remote HTTP endpoint and bot token;
attachment interpretation and legacy global learning are not supported.
CI exercises normal package imports, actual service constructors and startup,
real JetStream/HTTP, scoped recall, channel isolation, style and reset using
synthetic Discord/model interfaces. See docs/discord_lite.md.

## Checkpoint 39: operational endurance baseline

Bound gateway activity to 1024 channels and 256 timestamps per channel,
familiarity to 4096 channel/user pairs (saturating at the policy's eight-turn
maximum), and cooldown deadlines to 8192 keys. Use LRU eviction and discard
expired timestamps/deadlines on access; active cooldown keys may be evicted
under extreme churn, so this is not a global rate limiter. Tests exercise
20,000 distinct channels and 10,000 repeated activity events plus LRU and
expiry behavior. The real Lite smoke adds 48 interleaved turns across 16
private channels, asserts delivery counts, no cross-scope markers and
persistent episode counts, and reports elapsed time, throughput, median
and p95 observed latency. These synthetic short-run measurements exclude
actual inference, real Discord network and typing delays, are not a hardware
capacity claim, and do not prove constant total process or database memory.
Outage handling and restart durability require separate validation.

One initial load run completed delivery before all memory rows were visible. The smoke now checks persistence independently with a bounded wait before shutdown and still verifies all rows after closing the runtime. This measures backlog completion, not a guarantee of graceful production shutdown or synchronous recall under burst load.

## Checkpoint 40: model outage and restart recovery

Opt-in LLM_RESILIENCE (default on in Lite) wraps HTTP generation in a
12-second deadline, opens a two-second process-local circuit after two
failed calls, and allows a probe after cooldown. Transient failures use
JetStream delivery counts to delay redelivery with a maximum of three
attempts; permanent HTTP 4xx except 408/429 do not retry. Exhausted
addressed/DM/follow-up turns publish a deterministic availability notice;
ambient or other unsolicited turns abstain. Existing full profile defaults
off. Review calls use the same backend but are advisory. Test coverage
includes finite delayed retry, empty output, timeout, circuit reopening,
notice/abstention and permanent failure. Lite smoke injects HTTP 503s,
restores the endpoint, then restarts all services and verifies persistent
scoped recall. No durable circuit state, crash-exactly-once guarantees,
broker restart, actual Discord network or live model behavior claims.
