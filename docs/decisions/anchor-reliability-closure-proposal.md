# Anchor reliability closure — proposed, not authorized for implementation

Baseline: PR #14, `e3021bf010d978a141b4ff3809cf429a395fb496`.
Status: **NO-GO for paid E2E.** The reflection termination fix is independent;
this decision does not change the anchor, semantic, materiality, receipt,
approval, or publication contracts.

## Incident evidence

Two isolated capacity replays on immutable prediction-error drafts stopped
normally, with 12,764 and 14,303 completion tokens. Their saved canonical
inventories contained 84 and 105 propositions. Six and seven respectively
failed location integrity (8 material, 5 nonmaterial overall). The second
inventory classified three as missing; they actually had exact matches in
two sections. All 13 quotes existed. The two saved results cost $0.03153059.

The original pre-verification checkpoint, draft hash and prompt hash were
reconciled with the original incident trace using the existing offline
reconstruction entrypoint. The saved inventories were audited in place;
they are **deduplicated canonical inventories**, not original raw provider
responses or pre-dedup rows. The replay journals contain metadata, not the
response bodies. Neither raw rows nor any lost response content were
reconstructed. Private audit evidence must remain outside the repository.

| Mechanism | Count | Deterministic candidate evidence |
|---|---:|---|
| Repeated code statements with explicit example ordinal | 8 | Actual fenced-code block order, exact quote and statement context |
| Repeated code statements with explicit named function | 2 | Actual parsed function scope, exact quote and statement context |
| Repeated prose/math-bearing text in different sections | 3 | Actual section and exact block context; repeated proposition independently audited |
| Truly absent quoted text | 0 | Not applicable |

The eight ordinal cases include four top-level vs indented duplicates.
One of the same RMSE statements is also correctly referred to by a different
proposition in the named function. Prefer-top-level/full-line matching would
therefore misbind that function claim. A same-indent residual assignment in
two examples would remain ambiguous under any indentation-only fix.

For a feasibility probe, CommonMark token source line maps, exact original
source slicing and Python AST function scopes independently identified one
candidate consistent with each of the 13 declared referents. In the three
cross-section cases, the other occurrence independently restates the same
proposition and must be tracked rather than silently deleted. The probe
did not change either saved inventory or approve any proposition; position
resolution is not semantic entailment, and the production binder remains
unmodified. There was no arbitrary first-match selection.

The current production recovery was exercised offline on *projections of the
saved canonical inventories only*. It recognized 6/6 and 7/7 unresolved
propositions. Unique original-text extensions (each <=500 characters) were
available for all 13; all 13 normalized propositions are absent as exact
literal strings in the drafts. Both batches of proposals were rejected with
`anchor_repair_unresolved`. This behavior follows directly from
`anchor_recovery.repair`: the normalized proposition must literally occur
in the proposed quote and exactly once in the whole draft. That requirement
conflicts with Call A's separate atomic proposition and verbatim anchor
fields. It cannot be fixed merely by more output tokens, a more verbose
prompt, or another paid extraction. The original recovery is bounded to one
durably reserved attempt; it was not invoked in the capacity-only replays.

The section error in `build_claim_inventory` is independent: it checks
every global occurrence against a single row's section and categorizes a
cross-section match as ANCHOR_FAILED. This is not a missing quote. Preserve
missing vs multiple candidate vs context/section conflict vs unproven
referent classifications. Do not treat external evidence as an anchor.

## Recommended staged design (decision required)

### 1. Dynamic document index; keep final acceptance strict

Use locked markdown-it-py (4.2.0, already a dependency) CommonMark tokens
and their source line maps to derive blocks from the *actual* immutable
draft, including nested prose/list/quote/table-like content, fenced code,
and headings if present. Do not require an article template, a code block,
a math section, or known heading names. Parse once under existing input
limits; raw source offsets derive from original line boundaries, not
rendered/normalized tokens. Inline equations/quotes initially remain exact
source slices within their containing block. A math parser can recognize
delimiters, not prove mathematical truth; don't add dependencies or a
theorem prover. For supported Python fences use existing bounded AST
inspection, never execution; account for UTF-8 byte columns vs character
offsets, fail closed on malformed/unsupported syntax or unresolved scope.
Tree-sitter is a possible later multi-language improvement, not needed here.

Index identities must bind draft SHA, contract/index version, structural
path/ordinal, original half-open character start/end and block content SHA.
Each candidate occurrence binds exact quote, its offsets and hash, block ID,
and actual context path. Identical text in different blocks has distinct IDs.
Never accept model-generated offsets, positions, block contents, hashes, local
proofs, or materiality changes during re-anchoring.

Call A outputs the atomic proposition, exact quotation, and a server-issued
block ID from the indexed draft (or one row per occurrence). Model selects a
candidate, not authority. Python checks the ID belongs to this draft, exact
quote occurs in that block, exact offsets/hash/context match, and structural
referents agree where independently recognizable (e.g. explicit ordinal or
named lexical scope). Repetition within a block, misleading scope labels,
stale or forged IDs, and unsupported referents remain unresolved. A local
syntax fact is verified only via the existing independent proof route; a
prose anchor has no external factual authority. For repeated equivalent
propositions, retain all established occurrence identities and actual section
associations; preserve claim ID, normalized proposition, strictest materiality,
citation obligations, and required-brief linkage. Different examples are not
merged just because their lines are identical. Do not infer equivalence from
substring match alone.

Offer the one same-draft recovery attempt only the unresolved row identities,
their exact candidate blocks/quotes and bounded context; response may select
validated block/occurrence IDs only. No alteration or removal of roster rows,
requirements, or evidence. Require independent context agreement or route
remaining ambiguity to explicit authenticated repair review. Re-run full
integrity validation; reserve/account durably, with existing cost and
deadline controls and no duplicate dispatch on restart. Version the index
and receipt compatibility boundary; old state remains readable, not silently
re-certified. No new approval or publication path in this initial migration.

### 2. Partial progress (separate approval and implementation)

The present contract prevents Call B when any anchor is unresolved. Replays
had 78/84 (92.86%) and 98/105 (93.33%) already anchored. Strict final
integrity is appropriate; strict *stage invocation* is a separate decision.
Partial progress can salvage work, but current `call_b_roster`,
`evidence_v2.compose` and `valid_state` require a full one-to-one roster.
Passing only the anchored subset into existing composition would be an
integrity error, not a valid partial implementation.

Recommendation: try dynamic indexing and bounded repair before paying for
Call B. Keep zero unresolved as final invariant. If separately authorized
after index qualification, allow a configurable continuation-only admission
limit (example both <=10 unresolved claims AND <=10% of full roster, default
disabled initially). Not an acceptance tolerance; use cost/time constraints
and policy screening regardless of count. Preserve the full denominator and
each material obligation. Explicitly label unresolved anchors separately
from semantic dispositions; no fabricated WEAK or contradiction. If reporting
a conservative provisional UVR, count unresolved as not verified; never use
subset-only UVR as final. No final grounding/material/citation pass until
complete unified adjudication. Keep existing numeric quality thresholds.

Checkpoint partial Call B results against draft SHA, full roster and
occurrence identities, evidence manifest SHA, contract, request ID and
budget reservation. Later verify only newly resolved rows if all identities
still match; recomposition checks a complete disjoint union and all existing
adverse observations. No approval, archive as approved, HTML/publish path, or
review receipt for partial results. A distinct authenticated diagnostic
review may propose/confirm exact source association and require revalidation,
not approve missing facts or substitute for Gate 1 or Gate 2. No silent
nonmaterial waiver, either. If repair cannot finish within the run's budget,
terminal anchor-unresolved result with sanitized diagnostic draft only if
a separately reviewed read-only feature is authorized.

| Approach | Engineering cost | Provider cost / latency | Integrity risk / availability |
|---|---|---|---|
| Current global quote + all-or-nothing | Existing | One bounded recovery can still be futile | Conservative, but repeated/section-specific paraphrases fail |
| Dynamic block index + strict final acceptance | Moderate, reuse locked parser and AST | Local parse; block labels add prompt overhead; fewer repair requests expected, not measured | Strong location identity; contextual ambiguity still fails closed |
| Partial progress | Higher: subset ledger, checkpoint, policy/receipt composition | May reuse verified rows; can waste Call B spend if recovery is impossible | Better progress at cost of composition, metrics and stale-proof risks; final integrity unchanged |

References: [markdown-it-py parsing](https://markdown-it-py.readthedocs.io/en/latest/using.html),
[Python AST](https://docs.python.org/3/library/ast.html),
[math extensions](https://mdit-py-plugins.readthedocs.io/en/stable/),
[Tree-sitter node API](https://tree-sitter.github.io/py-tree-sitter/classes/tree_sitter.Node.html).

## Qualification order

1. Approve index and recovery contract separately from partial progress.
2. Offline replay both saved inventories: target all 189 identities/materiality
   and requirements preserved; all 13 location obligations resolved only
   when independently supported; repeated prose occurrences retained. Also
   retain original 50/60/69/70 cases, plus genuinely indistinguishable blocks,
   same-block repetition, incorrect headings/ordinals/function references,
   Unicode offsets, stale/forged IDs, malformed code, negative semantic
   controls, and crash/restart accounting. Verify a complete production
   composition through existing local proof and external citation policy.
   A location pass is not a semantic pass.
3. Run canonical CI, semantic gate, inference smoke and lint. No paid requests
   until owner authorizes a targeted stage. Offline saved inventory replay
   costs zero; a new indexed extraction is a different provider workload,
   so qualify once against the harder 105-claim draft first. If this fails,
   stop and inspect the stage. The two historical capacity replays together
   cost $0.03153059; do not promise identical pricing/latency for new prompts.
4. Only then qualify the other incident draft and independently audited
   Call B controls if needed; no repeated paid trial-and-error. Supervised
   E2E only after explicit authorization, three consecutive unchanged-head
   representative runs with real Gate 1 and Gate 2, integrity-verified HTML,
   publication disabled. No known-good release claim from offline tests.

## Independent reflection correction and validation

An explicit provider `finish_reason=length` now vetoes judge provenance
even if the response parses to an in-range score. The actual parser diagnostic
and provider termination stay separate, all usage/cost is accounted, partial
notes and score cannot authorize Gate 1, and routing returns a specific
execution-failed capacity diagnostic (resource exhaustion retains precedence).
No reflection retries or acceptance changes. Deterministic production-path
tests cover parseable, malformed and null incomplete responses, with
unmodified stop-response acceptance.

Local provisioned validation: 4 reflection tests passed (3 new);
canonical semantic selection 167 passed; pinned offline inference smoke and
fatal-tier lint passed. The local full suite ran with 2,182 passed, 1 failed,
22 setup errors and 1 skipped: the failed test and setup errors were all
denied loopback socket binds in the sandbox, and Docker was unavailable
for the skip. Canonical GitHub CI at the correction head is required; do not
conflate local or mocked results with live qualification.
