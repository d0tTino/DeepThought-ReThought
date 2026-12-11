# DeepThought Lite (text-first remote deployment)

Lite uses the existing Discord gateway, assembler, responder and selector,
with a scoped SQLite memory provider instead of the full cognitive core.
It is a source-checkout profile, not a second AI or a published package.

Prerequisites: Python 3.11, a **dedicated** NATS server with JetStream enabled,
a Discord bot token (enable Message Content Intent), and a trusted HTTP model
endpoint accepting `POST {"text": "...", "n": 3}` and returning
`{"candidates":[{"text":"..."}]}` (or a top-level text field).
The model receives conversation text and retrieved context. Do not expose
NATS publicly; restrict access and use an authenticated/encrypted network
when the model or broker is remote.

From the repository root on Linux/macOS:

```sh
python -m venv .venv-lite
source .venv-lite/bin/activate
python -m pip install -r requirements-runtime.txt
export PYTHONPATH=src
export DEEPTHOUGHT_RUNTIME_ONLY=1
export NATS_URL=nats://127.0.0.1:4222
# On a NEW dedicated broker only; review migration before using existing streams.
python setup_jetstream.py
export LLM_ENDPOINT=http://127.0.0.1:8000/generate
export DISCORD_LITE_MEMORY_DB=data/discord_lite_memory.sqlite3
export DISCORD_MEMORY_CONSOLIDATION=1
export DISCORD_MEMORY_RESET_ENABLED=1
# Set DISCORD_BOT_TOKEN securely in your environment before running.
python -m deepthought.runtime.discord_lite
```

Never run Lite and the full core on the same broker; their subscribers
could compete or emit multiple results. Keep the same database and durable
broker between normal restarts. The launcher verifies the same database is
used for inspection/reset. Reset is opt-in and limited to saved text rows;
broker history, logs, preferences and task records are not erased.

Supported: addressed chat, scoped text recall, response style commands,
recipient-verified ratings, local commitments and optional existing review
features. Attachments are not interpreted; multimodal and high-risk
paths may have degraded context while waiting for unavailable providers.
No shared graph/vector retrieval, legacy global learning, full social or
perception providers, local model loading, training or DSPy. No live
model quality or hardware performance claims. Use one Lite process per
dedicated broker. Real Discord authentication is not part of CI.

### Operational validation

The hosted Lite smoke includes 48 turns over 16 simulated Discord channels
with actual NATS/HTTP/SQLite and prints measured synthetic latency/throughput.
Activity and familiarity caches are bounded; old entries can be evicted.
This is not an actual model or hardware benchmark. Database/event-stream
retention is separate from process-local cache limits.


### Model outages

Lite enables `LLM_RESILIENCE=1` by default. HTTP calls have a 12-second
application deadline; two failures temporarily open a two-second circuit.
Context redelivery is delayed and stops retrying generation after at most
three broker deliveries (or a permanent HTTP error). Addressed turns get
an explicit availability notice if exhausted; unsolicited turns abstain.
Set `LLM_RESILIENCE=0` to retain legacy behavior. Circuit state is not
persistent; a new process starts closed. Persistent memory is separate
from response delivery, and old pending gateway routes are not recovered
across process restart. Use a stable database and dedicated durable broker.
