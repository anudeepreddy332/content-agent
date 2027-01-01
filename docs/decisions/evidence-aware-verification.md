# Evidence-aware verification — proposed ADR and shadow qualification

**Decision status: APPROVED for narrow V2 implementation (2026-12-30); live qualification remains pending.** See [V2 qualification runbook](../V2_QUALIFICATION_RUNBOOK.md). The original ADR below records the reviewed design and its pre-implementation boundaries. Dependency: PR #13 reviewed head
`64435a8efd5e80c14f590c716a3f6bbd9b082004`, keep open/draft/unmerged.
This branch adds only this decision and a deterministic test-only feasibility
spike; no production routing, prompt, schema, approval, retry or threshold changes.

## Why a one-line verifier fix is unsafe

Incident 71c12ee6 iteration 1: 69 claims, 29 V/40 W/0 U, 38 limitations and
2 contradictions, 30/58 material unresolved, citation PASS, reflection not
reached. The 0.855 weighted score is not the verified rate (42.03%). Ten local
code properties were directly visible, two implementation/description
discrepancies genuine. Iteration 2 had a repeated code anchor, and the binder
correctly stopped; PR #13's prompt and fail-closed duplicate fix remain intact.

V1 has a single external evidence authority. `status_engine.py` rejects
full entailment without meaningful bound support, and
`DETERMINISTIC_FACT_VETOS` can only veto, not positively certify.
`citation_policy._is_citation_applicable` requires a current valid verified
material row (irrespective of claim_type); empty support basis fails placement.
`evidence_signoff.material_review_bundle` reconstructs only web/KB evidence,
requires each material claim's exact support span, and hashes the bundle into
the review receipt. Inserting a draft as WEB/KB, inventing a LOCAL source ID,
changing status directly, or exempting claim_type would violate these
contracts. The shadow test proves all of these incompatibilities without
changing runtime behavior.

## Decision: two evidence authorities; one complete disposition roster

1. **External**: keep Call A claim identity/occurrence validation and Call B
   strict exact source quote contract. Independently retrieved web/KB supplies
   factual/behavior/API/causal claims. Model proposes observations; engine
   validates against immutable request/claim/evidence IDs. Lack of support is
   UNVERIFIED or partial WEAK, not a contradiction. Affirmative material
   conflict or qualifying limitation is still blocking.
2. **Local static**: deterministic evidence extractor reads the exact immutable
   draft's identified Python fenced block, parses a bounded AST *without
   executing or importing generated code*, and derives a whitelist of typed
   syntactic properties. A local candidate must be complete, unambiguously
   mapped to the claim's exact text and occurrence, and match an independently
   generated closed-grammar proposition. A model may propose the candidate;
   a claim_type or supplied object, offset, proof or string is not authority.
   Mixed assertions must be split and all truth-relevant parts covered; if
   equivalence to the typed property is uncertain, route external or unresolved.
   Do not interpret a variable name, comment, string or model description as
   evidence of implementation behavior.
3. **Math**: maintain external support for assumptions, definitions and theorem
   applicability; a bounded independent arithmetic/identity check can supply a
   scoped derivation when assumptions and operations are explicit, e.g. for
   T>0, cos(pi)=-1, so at t=T the cosine multiplier is 0. No general theorem
   prover, symbolic executor or model-generated proof accepted as authority.
   Ambiguous domain, unproven convergence or invalid derivation unresolved.
   Initial implementation leaves general mathematical claims on Call B,
   with expert audit of derivation/assumptions.
4. **Unresolved**: all claims retain IDs and a disposition. A supported part
   never establishes the whole claim. Inability to prove a proposition is not
   affirmative opposition. Validated exact adverse observations remain blocking;
   retain conflicts between authorities for investigation, never automatically
   erase an external blocker to allow a local proof to pass.

A proposal classifier is *not* a router. Python authorizes a local route only
when the entire proposition is a generated typed fact, the exact anchor is
bound and all required occurrences are checked. Otherwise use Call B.
Initial production pilot should keep Call B's complete roster unchanged
(shadow first); after qualification, an explicitly versioned partition may
send only external/mixed/unresolved claims, with a durable complete union
assertion. Never allow a model to exclude itself from the external roster.

### Narrow AST allowlist and incident cases

- Literal expression/call syntax: identify a top-level Python fence, verify
  draft hash + exact block hash/span, parse verified bytes; AST call spelling
  `torch.randn` and integer arguments 32,64 prove **that the constructor is
  explicitly called with those literal arguments**. Runtime shape, semantic
  axes (samples/features), API behavior, alias binding and side effects need
  independently grounded semantics; unsupported stronger wording remains
  unresolved. Do not use syntax as proof that PyTorch ran.
- The sweep records one terminal loss per candidate and selects
  `lrs[int(np.argmin(losses))]`. Static proof can establish that exact
  expression, not NumPy behavior in arbitrary runtime state. External API
  semantics plus the recorded-loss invariant support the corrected "smallest
  recorded loss" description. There is no slope calculation or sustained-drop
  criterion in the shown algorithm; original description is rejected. Do
  not invent an affirmative source quote; mark mismatch/unresolved at minimum.
- `for _ in range(200)` supplies literal range header and a bound of at most
  200 body entries **assuming built-in range and ordinary iteration**; a
  conditional break targeting this loop prevents proving exactly 200. The
  existence of a break is deterministic; reachability/actual execution count
  is not inferred. Reject exact-count assertion, verify scoped header/break
  syntax. Do not count a break in a nested loop. Return/raise/exception/control
  flow and dynamic binding limit stronger runtime proofs.
- Unsupported languages, multiple occurrences, nested/indented/invalid
  fences, ambiguous referents, aliases/rebinding, dynamic calls, nonliteral
  arguments, computation or dependency needing runtime knowledge: unresolved.

### Proposed proof record and integration

Versioned, server-authored records with distinct namespace:
`LOCAL_CODE_V1` (never a bibliographic ID). Fields: run/episode/attempt/
iteration, request ID, claim ID and canonical proposition hash, full
occurrence set (each exact substring hash, start/end), draft hash, fence
parser/version, exact block hash and draft-relative span, source AST span
with UTF-8 byte-to-codepoint conversion, rule/version, normalized typed fact
and explicit assumptions, proof digest. Recompute from checkpoint, not client
claims or opaque hashes. One claim can have multiple typed facts but a single
current outcome. Local/external provenance distinguished in UI and trace.

Integration, phased after approval:
- `claim_inventory.py`: retain one claim ID per proposition, bind each
  occurrence to its own exact quote, preserve merge failures. Existing
  signoff compares every occurrence to one first quote; distinct valid
  context merge currently fails Gate 1 (reproduced in shadow test).
  Version occurrence records/receipt; do not reinterpret old checkpoints.
- `nodes.verify_node` after critical anchor checks and before Call B journal
  reservation: extract typed local facts, construct a proof manifest with
  guardrails. Bind proof digest into request/roster/state identity and
  journal; shadow only at first. Keep external budget, bounded retry and
  observation validation unchanged.
- `semantic_analyzer/contract.py`, `status_engine.py`, `provider.py`:
  new evidence-aware adjudication contract, not injected source passages.
  Engine owns statuses and checks full proof coverage, all identities and
  external adverse observations. Compose exactly one disposition per original
  claim; retain external spans for external facts, local proof refs for local
  facts; reject unknown, duplicate, dropped, stale or mixed authority refs.
  No silent override of V1 or global mutable veto registration.
- `nodes.semantic_verification_accepted`: same roster, same V/W/U and
  blocker rules, same UVR denominator and 0.15 threshold. Report separate
  verified-external/local counts, fully verified rate and material closure.
  `material_policy._resolve_material_claim` still requires current VALID
  VERIFIED and no blockers. Local material claims need complete validated
  proof, not exemptions; unknown materiality/requirements fail closed.
- `citation_policy`: separate *proof completeness* from external citation
  obligation. Material externally adjudicated truth requires all exact support
  citations. A material exclusively local verified property requires the
  complete versioned local proof and code-block reference; never render that
  as a WEB/KB citation or allow empty basis to pass. Mixed claim requires both.
  Validate any actual model-written citations as before. This **is a contract
  change**, not a threshold change; review is required.
- `evidence_signoff.material_review_bundle`, `state.py`, `api/server.py`,
  reviewer UI and `initial_html_equivalence`: typed proof/occurrence contexts
  in material review, exact source quotations for external facts, explicit
  local artifact snippets + facts + assumptions, reviewer attestation per
  material claim. Receipt v2 binds full authority/manifest/proof and draft
  identity, server-minted authenticated origin; reject stale proof/receipt/
  rendering and V1/V2 mismatch. Render unchanged code exactly, sanitize HTML,
  verify both approvals + equivalence + approved/archive SHA. Publishing
  boundary unchanged. No synthetic human approval to qualify.

Smallest viable production migration is one bounded Python syntax rule set
(literal call arguments, exact selection expression, literal range header and
break), occurrence-level identity, typed composition plus citation/signoff.
Not a general code analyzer or theorem prover. **Requires approval** because
positive status, external citation applicability, state/receipt and review
surface are coupled. No production migration is included here.

### Security/termination

Parse only original privacy-screened, size-bounded code; limits on draft and
block bytes, tokens, nesting, AST nodes, integer sizes and work/time. Prefer
strict CommonMark source maps, reject normalization ambiguity, exact UTF-8
hashes; handle Unicode source offsets explicitly. No `eval`, exec, imports
of generated code, subprocesses, shell, filesystem/network access, runtime
inspection, symbolic package execution or unbounded regex/parser recursion.
Test resource exhaustion, malformed fences, comments/strings containing fake
code, nested control flow, repeated anchors, stale proof, forged provenance,
shadowed names, mismatched request and privacy rejection. Fail closed to an
unresolved disposition or sanitized integrity error; never dump raw secrets.

## Gate audit and same-draft recovery

| Gate | Classification | Decision |
|---|---|---|
| Auth, privacy/input/retrieval filtering, source identity | Safety | preserve; exclude unsafe retrieval before IDs; policy block not quality success |
| Draft schema and length; Call A schema/length | Integrity / potentially recoverable extraction | preserve strict parser; distinguish malformed/length/provider failures |
| Call A anchor uniqueness, missing/duplicate spans | Integrity | retain full roster; bounded same-draft repair proposed below |
| Call B exact quote/roster/finish reason | Integrity | keep existing durable length/quote retry; no repair of truncated JSON |
| Semantic blocker | Quality | actual contradiction/limitation remains blocking; missing evidence is not adverse |
| UVR ≤15% | Quality | same full denominator; not bypassed by weighted score or local claim_type |
| Material policy | Quality/integrity | all material resolved; explicit unknown requirements remain blocking |
| Citation and evidence signoff | Evidence integrity | preserve external coverage, version local proof separately; never fake citations |
| Reflection ≥7, real parsed judgment | Quality | keep; judge failure not synthetic approval |
| Two quality attempts; cumulative cost gate $0.10 | Resource | preserve; gate checks current spend and may overshoot on in-flight request, not invoice ceiling |
| Authenticated Gate 1 and Gate 2, HTML sanitization/equivalence, receipts, archive/publish target | Safety/integrity | mandatory; not bypassed on failed quality |

Propose single durable **same-draft anchor repair** slot per verification identity
(before Call B), not an additional content draft. Journal reserve before send
with run/episode/attempt, immutable draft hash, full original roster/hash,
unresolved ID list, existing occurrences and bounded token/cost/deadline
allowance; charge all attempts or stop on unknown usage. Request only
unresolved IDs, same canonical proposition and exact candidate quote with
context (no offsets, no materiality edits). Validate strict schema, exactly
one candidate per requested ID, same claims/requirements/classification,
unchanged resolved rows, deterministically rebind exact quote. Extended
context must uniquely bind and contain the original literal where present;
if distinct examples remain semantically indistinguishable, the model
cannot arbitrarily choose one. Require independently checkable referent
or resolve nothing (may require complete supervised re-extraction, with
coverage audit). Missing anchor: exact quote must be independently
justifiable; unsupported inference stays unresolved. Duplicate contexts
retain per-occurrence quote+hash after migration. Length/malformed/privacy/
identity failure or exhausted unresolved row terminates; no paid retries
of recovery, no merge of invalid partial output, no upstream redraft to
hide location failure. Existing Call B quota independent. Need durable
reservation/recovery tests before enabling; not implemented here.

Separate proposal: authenticated read-only, sanitized **UNQUALIFIED /
NOT APPROVED** diagnostic draft after safe quality failure, dedicated
diagnostic path outside archive/publish, no approve buttons, no review
receipt, no valid artifact hash/HTML publication route, restrictive CSP
and privacy screening; forbid on privacy-blocked or unsafe result. Useful
for human debugging, not production qualification. Not implemented.

## Acceptance controls and evidence

`tests/test_evidence_aware_design.py` is a test-only shadow experiment (not
imported by production). It extracts exact literal syntax from an immutable
fence, produces proof digests, demonstrates a corrected mixed workload
with two independently audited synthetic external/math claims and three
local syntax properties. External/math-only positive passes real verification
eligibility (no reflection/approval); mixed control has three positive
shadow facts yet V1 rejects; even synthetic status splicing fails citation
and Gate 1. Defective descriptions (steepest drop, exactly 200, runtime shape
guarantee), unsupported/true conflict, fake code in comments/strings, repeated
anchors, oversize code, nested break, stale proof/draft, invented LOCAL ID
and distinct-context signoff representation are covered. This validates
the correction's feasibility and current architectural blocker, not a
new production verification path or any paid provider behavior.

Promotion requires actual V2 tests: verified local fact + exact code provenance;
incorrect code descriptions unresolved/blocking; genuine contradictions block;
missing support not contradiction; all roster IDs and proof identities intact;
mixed positive passes material, citation and semantic policies; negative
control rejects; stale/forged proof, privacy, budget, recovery, both authenticated
review receipts, equivalence and archive boundary fail closed. Retain all
prior 50/60/69 claim and security tests.

## Stage-only live plan — not authorized

Use a fresh isolated checkout of the reviewed candidate; provision existing
locked dependencies, tokenizer, pinned MiniLM/Qdrant, provider credentials
and distinct configured reviewer credential (never print or copy values
into commands/logs). Original worktrees are read-only. Do not run paid
commands before explicit stage-specific approval.

```bash
INC=/Users/anudeep/PyCharmMiscProject/Agents/content-agent-pr13-5fb9361
RUN="$INC/outputs/runs/71c12ee6-f8f4-4d3c-bd93-f3d6033f751b.json"
export PUBLISH_TARGET="" GIT_PUSH_ENABLED=false HITL_AUTO_APPROVE=0 HITL_TEST_MODE=0
export LANGSMITH_TRACING=0 LANGCHAIN_TRACING=0 LANGCHAIN_TRACING_V2=0
uv sync --locked --dev
# Offline identity preflights
uv run python scripts/replay_call_a_incident.py --run-json "$RUN" \
  --checkpoints "$INC/outputs/checkpoints.sqlite" --iteration 2
uv run python scripts/replay_call_b_incident.py --run-json "$RUN" \
  --checkpoints "$INC/outputs/checkpoints.sqlite" \
  --journal "$INC/outputs/call_b_requests.sqlite" --iteration 1 --completed-quality-audit
```

Only after approval of A, execute one logical request:
```bash
umask 077
AUDIT=$(mktemp -d "${TMPDIR:-/tmp}/content-agent-qualification.XXXXXX")
uv run python scripts/replay_call_a_incident.py --run-json "$RUN" \
  --checkpoints "$INC/outputs/checkpoints.sqlite" --iteration 2 \
  --execute-paid --result-json "$AUDIT/call-a.json"
```
Review complete proposition mapping (new IDs require explicit coverage audit,
not automatic acceptance), zero missing/ambiguous anchors, stop on any
failure. No repeat.

Only after separate approval of B, execute one logical request:
```bash
uv run python scripts/replay_call_b_incident.py --run-json "$RUN" \
  --checkpoints "$INC/outputs/checkpoints.sqlite" \
  --journal "$INC/outputs/call_b_requests.sqlite" --iteration 1 \
  --completed-quality-audit --execute-paid --result-json "$AUDIT/call-b.json"
```
Audit all 69 observations against exact manifest and local syntax facts.
Original defective content **must not** pass all quality gates; parser success
and correct rejection is a successful negative-control verifier test.
If V2 is approved and implemented, extend this stage harness to replay
the versioned local proof composition as well. Existing commands test PR #13
external observer quality only, not V2.

### Supervised E2E: three consecutive successes at one unchanged candidate

Only after implementation approval, V2 offline positive/negative acceptance,
appropriate targeted live expectations met, and explicit E2E authorization.
Each run fresh topic/slug, persisted state, no auto or test approval, stop on
first failure and diagnose stage; after any code change reset consecutive
success count. Do not run all three autonomously after a failure.

1. Basic: "A bounded illustration of absolute and squared prediction error"
   — authoritative definitions, Python literal list/example, arithmetic
   calculation 2 vs squared 4; local property and external API distinct.
2. Intermediate: "Mean squared error and gradient descent on a one-dimensional
   quadratic" — external facts and scoped differentiability/step assumptions,
   explicit finite loop, correct loss selection, mathematical derivation.
3. Complex: "Step-indexed warmup and cosine learning-rate decay in PyTorch"
   — external API/schedule semantics, two distinct contextual examples,
   explicit endpoint derivation/assumptions, loop bound and checkpoint
   behavior; forbid generalizing code-local facts into global claims.

Start authenticated API with publication disabled from the fresh checkout:
```bash
export PUBLISH_TARGET="" GIT_PUSH_ENABLED=false HITL_AUTO_APPROVE=0 HITL_TEST_MODE=0
export LANGSMITH_TRACING=0 LANGCHAIN_TRACING=0 LANGCHAIN_TRACING_V2=0
uv run python main.py serve --host 127.0.0.1 --port 8099
```
Use http://127.0.0.1:8099/ with existing distinct API and reviewer credentials
(`API_BEARER_TOKEN`, `HITL_REVIEWER_ID`, `HITL_REVIEWER_TOKEN` configured
privately), human submits each topic, inspects each claim/receipt and approves
Gate 1 and Gate 2 only when justified; never click publish. Record run ID,
quality decisions, usage/cost/latency, full material/evidence receipt, terminal
`complete`, `git_status=dry_run` and local artifact hash. After server stopped
or on a private consistent checkpoint copy, verify each final checkpoint:
```bash
export RUN_ID='replace-with-actual-run-id'
uv run python - <<'PY'
import os, hashlib, sqlite3, shutil, tempfile
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from agent.reviewer_identity import approval_origin_valid
from agent.evidence_signoff import receipt_valid
from agent.initial_html_equivalence import receipt_valid as equivalence_valid
from agent.workflow import terminal_api_status
run_id = os.environ["RUN_ID"]
source = Path("outputs/checkpoints.sqlite")
with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / source.name
    shutil.copyfile(source, copy)
    wal = Path(str(source) + "-wal")
    if wal.exists():
        shutil.copyfile(wal, Path(str(copy) + "-wal"))
    with sqlite3.connect(copy) as db:
        state = SqliteSaver(db).get_tuple({"configurable": {"thread_id": run_id}}).checkpoint["channel_values"]
    assert terminal_api_status(state) == "complete" and state["git_status"] == "dry_run"
    assert all(state.get(f"gate{n}_review_origin") == "authenticated" and approval_origin_valid(state,n) for n in (1,2))
    assert receipt_valid(state) and equivalence_valid(state)
    filename = state["html_filename"]
    assert Path(filename).name == filename
    data = (Path("outputs/articles") / filename).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert digest == state["approved_html_sha256"] == state["html_sha256"]
    assert data == state["html_output"].encode("utf-8")
    print("verified local archive", run_id, filename, digest)
PY
```

Costs at repository configured rates $0.27/M input and $1.10/M output:
A 12k output / original 2,666 input ~ $0.013920; B 16k output / 11,751
input ~ $0.020773; $0.034693 combined single-response cap estimates,
not invoice bounds including transient retries/prompt change. Original
incident total $0.04491 and 69-claim B alone ~ $0.013326. Assume roughly
$0.025–0.045 per first-pass E2E at similar workload (three ~$0.075–0.135,
five combined stages ~$0.110–0.170). Separate approval for each, monitor
usage including retrieval provider (not included). Existing $0.10 run gate
is not preauthorization for automatic spend and can overshoot on in-flight
request. Stop if unexpected spend/usage/timeout; no additional paid calls.

**Verdict:** design feasibility supported, production evidence-aware
qualification BLOCKED on explicit approval of small versioned authority/
citation/signoff migration and subsequent targeted live evidence. No merge
recommendation until three consecutive real supervised successes.
