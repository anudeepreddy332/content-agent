# V2 Call A output exhaustion — incident 3

**Scope:** PR #14, parent `6d91f21fca5a18732cc1d5331af0660b751935a9`.
No new provider activity, no quality/prompt/claim/approval contract changes.

## Incident and exact reconstruction

Run `afbd05d6-43ad-4e66-9419-88b1137be313` terminated `execution_failed`,
`parse_failed`, 43,694 tokens, $0.03483569 application estimate. Both
Call A outputs terminated `length` at 12,000 output tokens; JSONDecodeError.
Call B never ran. Both pre-verify checkpoints match the exact draft, topic,
card/series/brief, user/system hash and raw-response/diagnostic hash. The
original V2 extraction prompt and non-thinking transport remain unchanged.

| Iteration | Draft bytes | Draft cl100k proxy tokens | Actual prompt tokens | Row starts (not valid rows) | Draft SHA-256 |
|---|---:|---:|---:|---:|---|
| 1 | 5744 | 1762 | 3225 | 85 | `67ca718be66ef3ca2520c7ff8f1db7dc5d9a446bae6335f510d621b8b45f6021` |
| 2 | 6268 | 1823 | 3282 | 84 | `229e61ff59163f9d31f6b75e2b5dde34df7208ca7485a46ea30964f7fa2a5388` |

User-message SHA-256: iteration 1 `cb3ce3ad58020efd741bcaca6691b2e983246c05a2322f2a84832040c705837c`;
iteration 2 `3bd939268a81330469692c93aaa31c424581b3ab0925366055facd52b7cc0396`.
The second hash is checked directly by the replay script against the trace.
No incomplete response is admitted as a valid inventory; row starts only
characterize schema expansion. The prior 70-claim run used 10,322 output
and the original 50–60 claims used 7,585–8,796. These are not upper bounds.
The old code parsed before the `length` branch; malformed output returned
`parse_failed`, which the workflow allowed to consume another draft. Even
parseable `length` returned `inventory_failed`, also repairable without an
ambiguous roster. There was no semantic repair obligation.

## Bounded capacity and recovery

V2 allowance = ceil to 1,000 of `(2048 + 3 * UTF-8 draft bytes)`, bounded
12,000–24,000. The byte proxy avoids provider tokenizer assumptions; for the
incident draft sizes it provides 20,000/21,000, ~1.7x the observed lower bound.
Recovery = initial + max(8,000, initial/2), capped 32,000; 30,000/31,500 for the
incidents. Ten required fields per row (proposition, exact anchor, labels,
rationale, requirement list etc.) explain schema amplification. Neither cap
limits claim extraction/coverage; exhaustion remains failure. The official
[DeepSeek model limits](https://api-docs.deepseek.com/quick_start/pricing/)
checked 2026-12-30 list deepseek-flash 1M context, max output 384K; the chosen
caps are deliberately much smaller. Exact future token demand is unknown.

At historical prompt usage and configured application rates, initial maximum
estimates $0.02287075/$0.02398614. The initial+recovery maximum estimates
(including both prompts) are $0.05674150/$0.05952228 if both use full capacity.
Production estimates before dispatch use the more conservative input-byte
proxy + 512 framing allowance; initial/recovery $0.02545573/$0.03645573 and
$0.02669721/$0.03824721 respectively. Prior historical costs $0.00330145 /
$0.02074955 are included in the prospective existing $0.10 gate. Provider
pricing/actual tokenization may differ from configured rates; not a hard
invoice ceiling. No pricing configuration changed.

`agent/call_a.py` keeps a metadata-only durable SQLite journal
`outputs/call_a_requests.sqlite`: initial per verification key and one
recovery unique per run, reservation before transport, known numeric usage
persisted immediately before parse/screening. A reserved or responded
Call A without a checkpointed downstream journal fails closed on restart,
reconciling known usage once with the existing Call A accounting marker.
Existing anchor and Call B journals retain precedence for aggregate usage.
Both V2 sends use one SDK call (no tenacity amplification; SDK retries=0),
share a 120s stage admission window and pass remaining timeout; this is
not a hard wall-clock cancellation of a transport already in flight.
No new extraction after unknown transport outcome. No length retry for
malformed complete JSON, invalid schema or non-stop finish. Only a full
bare JSON array with provider `stop`, known usage, existing schema and
anchor validation progresses. Parseable length is never accepted, even
if its complete-looking rows validate. The full immutable message pair
and model settings are retained for recovery. On exhausted or blocked
length the node emits a fixed terminal diagnostic, no content redraft or
Call B. V1 legacy behavior is unchanged. Privacy failure still blocks.

## Adjacent audit (no implementation changes)

* Draft generation: fixed 4,000 tokens, rejects `length` even if parseable;
  invalid draft may consume remaining draft attempt, no capacity recovery.
* Reflection: fixed 500 tokens, JSON validation and fallback handling; a
  parseable response with `length` is not explicitly vetoed by this node.
  A distinct follow-up audit is warranted, not changed in this patch.
* Call B: existing 8k–16k claim-aware budget, 24k length recovery, one durable
  observation retry; initial transport uses existing bounded retry wrapper.
  Initial Call B admission does not independently reserve worst-case cost.
* Anchor repair: fixed 4096, one durable reservation, prospective cost check,
  60s timeout and explicit non-stop rejection. Separate existing contract.
* Initial HTML generation deterministic; optional layout revision uses a
  provider request without explicit max_tokens; equivalence/policy check
  protects content, but output capacity/finish handling merits separate audit.

## Targeted qualification

New isolated checkout and manifest at final reviewed candidate; use the
existing [V2 preflight](../V2_QUALIFICATION_RUNBOOK.md#1-offline-setup-no-paid-activity)
with publishing and synthetic approvals disabled. Do not execute paid mode
without separate explicit authorization for each incident iteration.

```bash
INC="$HOME/PyCharmMiscProject/Agents/content-agent-v2-6d91f21fca5a/outputs"
RUN="$INC/runs/afbd05d6-43ad-4e66-9419-88b1137be313.json"
for I in 1 2; do
  uv run --locked python scripts/replay_call_a_exhaustion.py \
    --run-json "$RUN" --checkpoints "$INC/checkpoints.sqlite" --iteration "$I" || break
done
# Separately authorized paid iteration 1; do not automatically repeat.
uv run --locked python scripts/replay_call_a_exhaustion.py \
  --run-json "$RUN" --checkpoints "$INC/checkpoints.sqlite" --iteration 1 \
  --execute-paid --result-json "$PWD/outputs/call-a-incident3-i1.json"
# Separately authorized paid iteration 2 only after reviewing iteration 1.
uv run --locked python scripts/replay_call_a_exhaustion.py \
  --run-json "$RUN" --checkpoints "$INC/checkpoints.sqlite" --iteration 2 \
  --execute-paid --result-json "$PWD/outputs/call-a-incident3-i2.json"
```
Each command uses the same production extraction adapter, no graph, no Call B,
no approval/publish, new private reservation path and journal. It evaluates
schema and anchor integrity, not semantic quality or complete proposition
recall. Independently review the fresh full inventory against the immutable
draft; truncated historical fragments are not authoritative coverage rosters.
Stop on failure; no further full E2E until both targeted results are audited.
