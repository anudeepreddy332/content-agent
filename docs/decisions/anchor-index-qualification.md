# Approved deterministic anchor index — implementation and qualification

Parent candidate: `8e82bec8532ca5e3d4562bee900cf4a9f679768d`.
No threshold/partial-progress changes, no paid requests, no article publication.
Release is **not live qualified**. The existing reflection length veto is retained.

## Contract

Production V2 Call A gets an immutable draft plus a compact server-issued
block directory (source line ranges, kind, draft-bound identifier). Dynamic
Markdown token maps and existing UTF-8 source helpers index prose, headings,
lists, nested paragraphs, fences, tables, and source gaps. A contiguous exact
quotation may span adjacent indexed blocks; the first is the selector and all
covered block identities/hashes are recorded. Python derives exact original
character and byte offsets and verifies all bindings again during gate checks.
The release identity now requires the indexed version on new V2 runs. Old
release manifests/checkpoints cannot be silently combined with the new release.

A block label is not semantic authority. Missing exact quotes, repeated
unresolved quotes, and context conflicts have separate dispositions. A label
cannot alone narrow a repeated paraphrase. Named function scopes use bounded
static Python AST inspection (never execute code). An ordinal can identify an
explicit uniquely labelled example heading, or an unambiguous homogeneous
contiguous group of complete top-level parsed Python fences without other
fences/labels; arbitrary fence order, nested or mixed examples, multiple matches
within a scope, and misleading block labels fail closed. Existing exact
indentation checks remain for the narrow supported full-statement case.
Cross-section prose matches can be located by independently checking the
declared section against the actual source; other repetitions require their own
rows and context, not automatic semantic equivalence. No fixed headings or
code/equation content are required for the document index. Legacy section
classification is optional; unlabelled rows may bind only by deterministic
source/structural checks, never by guessing a block. This does not certify
semantic entailment, completeness, or mathematical correctness.

One bounded same-draft recovery can correct a block selector, or extend an
original exact quote if a unique literal proposition independently identifies
the intended location. It cannot edit propositions, IDs, materiality, brief
links or evidence. Unresolved/conflicting anchors stop before Call B, reflection
or either approval; no new draft is purchased to resolve a location error.
Existing durable recovery reservation, prospective cost cap, usage accounting
and provider timeout remain. No partial-progress or quality-threshold changes.

## Offline incident reconstruction

Read-only original run/checkpoint and saved canonical inventories (not original
raw provider rows). All 189 proposition identities/materiality/citation/brief
linkages preserved, 84 and 105 claims respectively. Six and seven old unresolved
claims now have zero unresolved locations. The 3 cross-section repeated
propositions were independently reviewed in the prior incident audit; an
explicit private repetition manifest records the reviewed occurrence spans and
draft identity. Both occurrences remain in the rebuilt inventory, along with
the different quotations of the already-bound multi-occurrence claim. The script
checks exact saved offsets/hashes and refuses mismatched audit decisions. No
private text or artifacts are checked into Git. Saved inventories cannot show
whether the next live extraction preserves the roster; no live qualification
claim is made.

## Operator commands (read-only by default)

In the immutable reviewed candidate checkout, with the locked environment:

```bash
ROOT="$HOME/PyCharmMiscProject/Agents"
Q="$ROOT/content-agent-v2-e3021bf010d9"
O="$ROOT/content-agent-v2-6d91f21fca5a"
A=/tmp/content-agent-incident3-audit.y2kmAI
RUN="$O/outputs/runs/afbd05d6-43ad-4e66-9419-88b1137be313.json"
CP="$O/outputs/checkpoints.sqlite"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
uv run python scripts/replay_anchor_index.py --run-json "$RUN" --checkpoints "$CP" \
  --iteration 1 --saved-inventory "$Q/outputs/call-a-incident3-i1.json.result.json"
uv run python scripts/replay_anchor_index.py --run-json "$RUN" --checkpoints "$CP" \
  --iteration 2 --saved-inventory "$Q/outputs/call-a-incident3-i2.json.result.json" \
  --reviewed-repetitions "$A/reviewed-repetitions-i2.json"
```

The prior independently audited private repetition manifest lives outside Git.
Retain a private copy before temporary directories are cleared. Without it,
only the primary section-consistent occurrence of each previously unresolved
cross-section claim can be replayed; equivalence of other contexts must be
reviewed separately.

### Future paid stage — only with separate owner authorization

Use a fresh candidate checkout pinned to the reviewed final Git SHA, clean
tracked files, locked environment and a new manifest. Do not start a server or
run the graph for targeted qualification. The command reuses production Call A,
index, bounded recovery and durable journals, then stops *before* Call B even if
location qualification succeeds. It intentionally cannot produce a verification
or approval. New claim IDs require explicit proposition-coverage audit;
the operator command exits nonzero for a changed claim roster.

```bash
export CONTENT_EVIDENCE_CONTRACT=evidence-v2
export GIT_PUSH_ENABLED=false PUBLISH_TARGET="" LANGSMITH_TRACING=false
export HITL_AUTO_APPROVE=0 HITL_TEST_MODE=0
export CONTENT_RELEASE_MANIFEST="$PWD/outputs/anchor-release-identity.json"
uv run python scripts/release_identity.py create --contract evidence-v2 \
  --manifest "$CONTENT_RELEASE_MANIFEST"
uv run python scripts/release_identity.py check --contract evidence-v2 \
  --manifest "$CONTENT_RELEASE_MANIFEST"

# Only after explicit authorization; start with harder iteration 2.
uv run python scripts/replay_anchor_index.py --run-json "$RUN" --checkpoints "$CP" \
  --iteration 2 --saved-inventory "$Q/outputs/call-a-incident3-i2.json.result.json" \
  --reviewed-repetitions "$A/reviewed-repetitions-i2.json" \
  --result-json "$PWD/outputs/indexed-call-a-i2.json" --execute-paid

# Separately authorize and run iteration 1 only after iteration 2 is reviewed.
uv run python scripts/replay_anchor_index.py --run-json "$RUN" --checkpoints "$CP" \
  --iteration 1 --saved-inventory "$Q/outputs/call-a-incident3-i1.json.result.json" \
  --result-json "$PWD/outputs/indexed-call-a-i1.json" --execute-paid
```

Never reuse reserved filenames/journals. Inspect private results, actual
usage/latency, exact source binding and unchanged materiality obligations.
After both targeted stages pass, separately authorize the supervised E2E
sequence with publication disabled. The goal remains three consecutive
representative unchanged-candidate runs through both real approvals, with
integrity-verified local HTML. Offline controlled graph approvals and mocked
provider results are not live approvals.
