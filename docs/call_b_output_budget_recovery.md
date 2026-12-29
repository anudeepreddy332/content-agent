# Call B output-budget reliability — 2026-12-29

## Incident and evidence

Baseline: `aba77422301968baebba1a33679989df38862caf` (PR #12).
Local run: `c70a3180-3748-416d-91f2-fc8a5e14235c`; model `deepseek-flash`.
Retrieval: 10 web, 8 KB results. Both exact verifier manifests contained
13 entries (5 web + 8 qualified KB); neither was reduced.

| Iteration | Draft completion | Call A completion / validated roster | Call B prompt / completion | Call B output chars | Finish |
|---|---:|---:|---:|---:|---|
| 1 | 1,848 | 8,796 / 60 | 10,659 / 8,000 | 30,155 | length |
| 2 | 1,802 | 7,585 / 50 | 10,236 / 8,000 | 28,382 | length |

Both Call B requests asked for 8,000 tokens, used all 8,000, and reported zero
reasoning tokens. Both failed the JSON parser (unterminated string).
Final: `execution_failed`, `parse_failed`; 70,814 tokens, estimated USD 0.04903.
Independent offline Call A replay validated 60 and 50 rows. No raw Call B
response was persisted (only a digest and response length); it would be
incorrect to reconstruct its missing observations or infer how many were
completed. The entire original draft, roster, and evidence manifest **are**
reconstructable from local trace + checkpoint and independently match the
durable journal's three SHA-256 identities in both iterations. The flattened
telemetry source arrays alone cannot reconstruct the exact qualified manifest.
No incident content or credentials are added to Git.

## Root cause and selected fix

The adapter's fixed 8,000-output-token allowance was the immediate cause of
both truncations. Its response contract correctly rejects length termination
even if the JSON parses. One observation per claim must include the claim ID,
entailment flag, exact support quotes and blockers. Each support/blocker quote
adds source ID and verbatim text; each blocker adds kind, quote list and
explanation. Consequently output grows with claim count *and* variable quoted
evidence/blocker complexity; input size or claim count alone cannot provide an
exact output estimate.

The observed exhausted allowances establish lower bounds >133 and >160
completion tokens per roster member on average if the whole roster is intended.
This does **not** establish the actual uncensored response sizes. We use a
conservative deterministic heuristic of 320 tokens per claim plus 1,024
overhead, clamped to [8,000, 16,000]. The small-roster floor preserves the
previous capacity. Fifty and sixty claims both receive 16,000. Larger rosters
never exceed the initial ceiling, and no claim or evidence is dropped; the
output can still exhaust that ceiling. The production adapter accepts only
positive integer explicit budgets at or below 24,000.

DeepSeek's [official model and pricing documentation](https://api-docs.deepseek.com/quick_start/pricing/)
(as checked 2026-12-29) reports that the `deepseek-flash` alias supports a
1M-token context and up to 384K output tokens. Both application limits are
well below the documented model limit. An alias/model update, provider-specific
timeout or quote complexity may still cause failure. This is not a capacity
guarantee. The model, thinking-disabled transport and prompt are unchanged.

If the initial response terminates with `length`, retry only the same
immutable draft, roster, request ID and manifest, with
`min(24,000, 2 × initial_budget)`. Reuse the **existing one-per-run durable
observation retry reservation** (shared with quote-not-found recovery).
No third semantic attempt, no additional retry slot, no recovery for
ordinary valid negative semantic judgments, non-truncation malformed JSON,
or privacy failures. Identity checks and the journal reservation precede
dispatch. No partial response is reused or accepted; the response is parsed,
bound and adjudicated afresh over the complete roster. A second length
termination or invalid recovery fails closed without another content redraft.
If the sole slot was used, fail closed. Existing quote-binding recovery retains
its original budget and constraints. Recovery with unknown usage retains the
existing journal fail-closed behavior.

The existing 120s provider timeout, three transient transport attempts per
logical call, frozen quality episodes, $0.10 **estimated** run cost gate and
all security/quality/approval contracts remain in force. Length recovery
also estimates the maximum additional cost using the previously observed
prompt tokens (identical input) plus retry output cap, and refuses dispatch if
the estimate would reach the existing cost gate. This estimate uses configured
application rates, not an invoice guarantee. No pricing policy was modified.

With 10,659 prompt tokens and configured USD 0.27/1M input and 1.10/1M
output, the old 8k allowance costs up to ~$0.011678, 16k ~$0.020478
(+$0.0088), and 24k recovery ~$0.029278. A higher allowance does not
itself consume tokens; actual completion dictates charge. As of this review,
DeepSeek documents variable cache/peak rates (including $1.20/1M peak output),
so actual billed spend can differ from application estimates. Larger outputs
can increase latency; no live latency or success claim is made. The
additional logical recovery shares the pre-existing retry allowance, and
avoids discarding a valid draft/extraction solely due to output exhaustion.

## Diagnostics and validation

The existing semantic trace now records claim count, requested cap, completion
usage, finish reason, latency and recovery reason/outcome. For attempted
recovery, both attempts have separate screened metadata and durable usage
records. Terminal text distinguishes exhausted output capacity from a rejected
recovery. Privacy rejection remains `policy_blocked`; generic non-truncated
malformed JSON and adjudication invalidity remain their separate adapter
failure details. No raw provider content, hidden reasoning or secrets added
to telemetry. Deterministic tests cover 50/60 claims, multiple quote objects,
cap calculation, valid and malformed length prefixes, complete roster,
shared durable retry, unchanged identities, usage/cost, resource refusal,
privacy, and fail-closed exhaustion. CI remains zero-provider.
See PR checks for final exact-head regression and current-contract gate.

## Local supervised qualification (separate owner authorization required)

Use a **new isolated checkout**, not the running incident server/worktree.
The original checkout, incident JSON, checkpoint and journal remain read-only
inputs. The following commands are for an authorized network/localhost-capable
local environment; do not execute a paid replay without owner approval.

```bash
REPO=https://github.com/anudeepreddy332/content-agent.git
git clone --branch codex/call-b-output-budget-recovery "$REPO" \
  "$HOME/tmp/content-agent-callb-qualification"
cd "$HOME/tmp/content-agent-callb-qualification"
uv sync --locked --dev
uv run python scripts/provision_minilm_snapshot.py
uv run python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python scripts/inference_smoke.py
INCIDENT="$HOME/PyCharmMiscProject/Agents/content-agent-live-20261229-143658"
RUN=c70a3180-3748-416d-91f2-fc8a5e14235c
# Offline identity preflight only. Repeat with --iteration 2 for the 50-claim case.
uv run python scripts/replay_call_b_incident.py \
  --run-json "$INCIDENT/outputs/runs/$RUN.json" \
  --checkpoints "$INCIDENT/outputs/checkpoints.sqlite" \
  --journal "$INCIDENT/outputs/call_b_requests.sqlite" --iteration 1
```

The offline preflight was executed on both iterations and matched journal
identities, with 60/50 claims and 13 manifest entries. After explicit owner
approval for **one** paid Call B on the 60-claim case, install the existing
local credential file without displaying it (new checkout only), and execute:

```bash
(umask 077; cp "$INCIDENT/.env" .env)
chmod 600 .env
PUBLISH_TARGET="" GIT_PUSH_ENABLED=false LANGSMITH_TRACING=0 \
  uv run python scripts/replay_call_b_incident.py \
  --run-json "$INCIDENT/outputs/runs/$RUN.json" \
  --checkpoints "$INCIDENT/outputs/checkpoints.sqlite" \
  --journal "$INCIDENT/outputs/call_b_requests.sqlite" --iteration 1 --execute-paid
```

The script makes a single logical production-adapter request with its existing
bounded transport retries; it does not run the graph, perform a second
observation recovery or mutate any original database. It prints sanitized
metrics and does not preserve raw response data. A replay success establishes
only the Call B contract for that case, not end-to-end quality. A failed
replay stops; no automatic paid reruns. After separate authorization, and
only if appropriately qualified, start the supervised FastAPI workflow:

```bash
PUBLISH_TARGET="" GIT_PUSH_ENABLED=false LANGSMITH_TRACING=0 \
  uv run python main.py serve --host 127.0.0.1 --port 8101
```

Use the local UI at `http://127.0.0.1:8101/` with the existing bearer token
in the memory-only input. Choose one unique, benign technical topic, review
the actual content and HTML at each gate, and inspect `outputs/runs/`,
`outputs/checkpoints.sqlite`, `outputs/call_b_requests.sqlite` and
`outputs/articles/`. Do not enable publishing. Only successful real
provider-backed terminal completion, both authenticated approval receipts and
artifact integrity can qualify the workflow. No paid Call B or full E2E run
was executed in this change.
