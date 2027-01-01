# V2 Call A: full-line indentation incident

**Scope:** PR #14 follow-up to reviewed candidate
`bceb0482f936b3da77e0111f1dc75af9c98fc540`. No provider requests or
semantic/citation/materiality/approval policy changes. Private source files
are not checked in.

## Evidence and cause

Original run `71c12ee6-f8f4-4d3c-bd93-f3d6033f751b`, iteration 2.
Saved isolated Call A: 10,322/12,000 completion tokens, stop, $0.01217203,
38.732 seconds (operator-confirmed latency). The result file contains the
validated 70-row inventory, raw row count 70 and usage, **not the raw model
JSON**. The original checkpoint and trace reconstruct the immutable draft
(read-only private copies), SHA-256
`63a8d966fbe648dec8bd4cb33ff61277cd71c0fb83a945d86bf8a1fbd7cd1c9f`.
The original inventory had 58 claims; the new inventory has three ambiguous,
zero missing anchors. All three are nonmaterial code claims.

| Claim | exact line (warmup) | false substring (LR sweep) |
|---|---|---|
| `clm-baa30f4eaae85700` | [4189,4216) | [5169,5196) |
| `clm-42d63bfb5415e17a` | [4217,4243) | [5201,5227) |
| `clm-55ba92f97c1ee079` | [4244,4290) | [5232,5278) |

Each quote begins with four literal spaces; each warmup match starts at
column zero and ends at the physical line end. The LR-sweep line has eight
spaces and the old substring matcher begins four characters into the line.
The two blocks are distinct: the first declares a warmup step count, defines
the lambda and scheduler, and has one training-loop header; the later block
has an explicit LR range-test comment, outer candidate-rate loop and nested
inner loop. The assignments are complete single-line AST statements in both
blocks. This is a **location binding defect**, not failure of transport,
parsing, AST entailment or repeated full-line ambiguity.

The original recovery requires exact normalized natural-language proposition
text inside a unique quote; these propositions do not appear verbatim in
the code. It cannot resolve them, and asking the model to extend a quote does
not establish referent identity. No additional provider recovery needed.

## Narrow deterministic correction

V2 only: if a code-section code row is already ambiguous under exact
substring matching, the quote begins with ASCII spaces and is one physical
line, verify **every** candidate is the complete body of a single-line
statement in an existing bounded, valid Python fenced AST. Only if exactly
one match uses the entire physical line, with all literal leading spaces,
bind that exact span. Otherwise retain the original matches/ambiguity.
No model offsets, first-match shortcut, fuzzy matching, label inference,
semantic authority transfer or claim removal. Exact repeated full lines,
strings/comments, malformed/non-Python fences, partial expressions, tabs,
prose and unsupported cases do not authorize narrowing. V1 unchanged.
Production inventory construction and recovery unresolved-row discovery
use the same binder. Prior safety constraints on extended-quote recovery
remain unchanged. No prompt change or additional paid recovery slot.

Offline saved-inventory rebind checks original checkpoint/draft identity,
finish reason, one row per unique claim, immutable quotes/spans/hashes,
and every invariant field. It accepts this limited recoverable result
shape; it is not a general raw-response reconstruction mechanism.
Observed: all 70 claim IDs retained in order, all proposition/materiality/
citation fields and other metadata unchanged, 67 claims byte-identical
as Python values, three occurrence lists narrowed to the exact full line,
zero ambiguous or missing anchors. No downstream verification approval.

## Proposition coverage audit

The following indices are **zero-based** positions in the original 58 and
saved 70 inventories, not claim identities. 30 IDs unchanged, 28 removed,
40 added; the 40 are 17 changed non-code propositions and 23 code
propositions. All 70 raw rows were distinct by current claim ID; no
exact-ID merges in the saved result. Different wording and repeats across
body/takeaways still produce distinct semantic duplicates.

| Old indices (removed IDs) | New indices | Assessment |
|---|---|---|
| 5,6 | 5 | Combined early/late learning-rate assertions; both retained, compound. |
| 7 | 6 | Rephrase, same schedule proposition. |
| 9 | 8 | Referent drift: draft's pronoun refers to the **schedule**, new claim says learning rate. Not strict equivalence. |
| 10,11 | 9 | Combined two failure symptoms, same referent drift; also downgraded from material to nonmaterial. |
| 14 | 12 | Same quadratic optimal-step formula and scope, rephrased. |
| 17 | 14 (also 4) | Explicit fixed-step compromise conclusion no longer standalone; underlying steep/flat tradeoff retained. |
| 19 | 16 | Rephrased schedule definition. |
| 20,21,22 | 17,18,19 | Same decay formulas, definitions now explicit. |
| 26 | 23 | Rephrased limitation of cited rationale. |
| 29 | 26 | Same non-convex convergence statement. |
| 31 | 28 | Same neural-network computability statement in context; Hessian referent less explicit. |
| 36 | 33 | Same conditioning limitation; rephrased. |
| 38 | 35 | Same per-example index expression. |
| 41 | 38 | Same checkpoint/schedule restart assertion. |
| 42 | 41–47 | Split warmup and cosine behavior into literal counts, branch expressions, scheduler/header; no separate derived combined behavior claim. |
| 43 | 48 | Stronger batch/feature interpretation replaced by literal constructor invocation; code alone does not prove axis semantics. |
| 44 | 51 | Same clipping call/argument, narrower static syntax. |
| 45 | 53–55 | State dictionary details, save/load and restore expanded; new resume row is compound. |
| 46 | 56 | Same saved-step-plus-one expression. |
| 47 | 57–58 | Literal rate list expression and optimizer use; arithmetic grid summary no longer standalone. |
| 48 | 59–61 | Loop header, recorded last loss and display; exact execution-count inference no longer asserted. |
| 54,55 | 67 | Combined neural-network computability and sweep recommendation; compound. |
| 56 | 68 | Same checkpoint advice with specific scheduler method. |

New code extraction adds model/optimizer construction, literal counts,
lambda expressions, scheduler/header and update ordering, target/loss
assignments, checkpoint persistence and candidate-rate handling.
The 23 code-classified claims are **not** 23 deterministically proven facts;
many are outside the current closed proof grammar. Repeated syntax in the
sweep block (x/y/loss) is not separately inventoried; neither prior inventory
fully enumerates every local statement. Do not equate coverage of the
prior roster with exhaustive extraction of the draft.

Among 30 unchanged IDs, 17 anchor strings changed; 2 types changed from
factual to definition; 3 specificity labels changed substantive to generic.
Two materiality downgrades on unchanged IDs:
`clm-5012c6140c6cacaf` (schedule changes optimization trajectory without
changing model/data/loss) and `clm-49e11fbd02e17450` (warmup pairing with large
batches/adaptive optimizers). Combined new failure-symptom row also
downgrades two old material propositions. Old 49 material / 9 nonmaterial,
new 51 / 19. These are review obligations, not automatic materiality changes.
Method-level conclusion: substantial proposition overlap and finer code
granularity, no demonstrated omission of most old core formulas; referent
drift, compound rows, lost standalone conclusions and materiality changes
mean **coverage is not unconditionally accepted**. No extraction prompt,
claim text, classification, threshold or roster was changed by the binder
fix. Review these differences before spending on a new article.

## Offline requalification and next paid decision

From a new isolated checkout at the final PR #14 head, use existing locked
environment setup. No credentials or server needed for the following:
```bash
INC="$HOME/PyCharmMiscProject/Agents/content-agent-pr13-5fb9361/outputs"
SAVED="$HOME/PyCharmMiscProject/Agents/content-agent-v2-bceb0482f936/outputs/v2-call-a.json.result.json"
uv run python scripts/rebind_saved_call_a.py \
  --run-json "$INC/runs/71c12ee6-f8f4-4d3c-bd93-f3d6033f751b.json" \
  --checkpoints "$INC/checkpoints.sqlite" --iteration 2 \
  --saved-result "$SAVED" --output "$PWD/outputs/v2-call-a-rebound.json"
```
Create outputs if needed. The output path must be new/private. Expect
70 claims, 0 unresolved, unchanged claim metadata and three corrected
spans. Original paid response is retained and reused; no second paid
Call A or anchor repair required. This qualifies the location-binding
substage only. After owner reviews the coverage differences and canonical
CI is green, the cheapest next **paid** step is the existing isolated
Call B negative control (approx. $0.021 at historical input and planned
budget), then the separate positive control after its own authorization,
as described in the V2 qualification runbook. Do not rerun paid extraction
or start full E2E solely for this deterministic replay.
