# Evidence-aware verification V2 — candidate and operator runbook

**Release state: NOT QUALIFIED.** No previous version has been demonstrated
to complete the required full live supervised qualification. A passing CI
run, a provider replay, an offline test and a historical artifact are not a
fresh live success. Never mark main or PR #13 as a stable release on that basis.

## Implementation and migration boundary

Stacked implementation on design `8f612d07b544c3570015b1de08d33fbb3de91358`,
dependent on PR #13 (`64435a8efd5e80c14f590c716a3f6bbd9b082004`).
Keep both PRs open; after owner-reviewed qualification, merge PR #13 first,
then retarget V2 to main, verify the final merge candidate tree and rerun
qualification if code/config/identity changes. No automatic merge.

* V1 checkpoints retain V1 interpretation; missing contract identity means
  legacy V1 only. New candidate runs explicitly select
  `CONTENT_EVIDENCE_CONTRACT=evidence-v2` and require an immutable manifest.
  V2 resumes require the same release and contract; do not open V2 state in a
  V1 checkout. No auto-fallback, in-place migration, or checkpoint deletion.
* All Call A claims remain in Call B during the first qualification pilot.
  V2 Python syntax proofs are independently generated and recomputed against
  every exact occurrence, AST span and code block SHA; only complete closed
  grammar propositions may be resolved locally. No model route, arbitrary
  runtime execution, or theorem prover. Bound adverse external evidence
  remains blocking. Unbound adverse observations are invalid, not proof.
* The original 69-claim negative control independently found both local
  limitations (selection expression vs sustained drop, exact count despite
  break) and fails semantic/material policy. The separate five-claim corrected
  control uses two audited original external formula observations and three
  corrected syntax propositions; all policies pass offline. This does not
  rehabilitate the original draft. Stronger descriptions such as semantic
  tensor axes remain external/unresolved.
* V2 Gate 1 binds the complete disposition roster, per-occurrence exact quotes,
  source spans, proof digests and release identity; Gate 2 equivalence binds
  the Gate 1 evidence review and same release. Local proof is not a citation.
  No threshold or approval change. Candidate archive refuses differing bytes
  at an existing filename. Review UI renders proof as text, never executable HTML.
* At most one same-draft repair per run, metadata-only SQLite reservation,
  projected cost check (conservative bytes), one SDK request (60s/4096 output
  cap), exact unchanged roster and deterministic unique literal claim context.
  A repeated normalized code anchor without an independently known referent
  continues to fail closed. This deliberately conservative recovery does not
  solve every ambiguous anchor; no arbitrary occurrence selection.
* Read-only failed-draft preview is deferred: a separate authenticated,
  privacy-screened diagnostic-only endpoint could be reviewed separately.
  Do not present an unqualified artifact as approved.

## 1. Offline setup (no paid activity)

Use the **exact final PR head SHA** recorded in the PR qualification comment;
do not use a moving branch tip. New directory, not an existing checkout.

```bash
CANDIDATE_SHA='<exact final reviewed V2 PR head SHA>'
ROOT="$HOME/PyCharmMiscProject/Agents/content-agent-v2-${CANDIDATE_SHA:0:12}"
git clone --no-checkout https://github.com/anudeepreddy332/content-agent.git "$ROOT"
cd "$ROOT"
git checkout --detach "$CANDIDATE_SHA"
test "$(git rev-parse HEAD)" = "$CANDIDATE_SHA" || exit 1
umask 077
# Provision .env privately using the existing local credential-management workflow.
# Never print, source from untrusted files, commit, or paste secret values.
uv sync --locked --dev
uv run python scripts/provision_minilm_snapshot.py
uv run python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
uv run playwright install chromium
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export KB_BACKEND=cswp_local DEEPSEEK_MODEL=deepseek-flash
export CONTENT_EVIDENCE_CONTRACT=evidence-v2
export PUBLISH_TARGET="" GIT_PUSH_ENABLED=false LANGSMITH_TRACING=false
export HITL_AUTO_APPROVE=0 HITL_TEST_MODE=0
unset HITL_TEST_REVIEWER_ID CONFIRM_PRODUCTION_PUBLISH
mkdir -p outputs
export CONTENT_RELEASE_MANIFEST="$PWD/outputs/release-identity.json"
uv run python scripts/release_identity.py create --contract evidence-v2 --manifest "$CONTENT_RELEASE_MANIFEST"
uv run python scripts/release_identity.py check --contract evidence-v2 --manifest "$CONTENT_RELEASE_MANIFEST"
uv run python scripts/inference_smoke.py
uv run ruff check --select E9,F63,F7,F82 .
./scripts/run_current_contract_eval_gate.sh -v
uv run pytest tests/ -q
uv run python - <<'PY'
import os
from dotenv import load_dotenv
load_dotenv()
for name in ("DEEPSEEK_API_KEY","TAVILY_API_KEY","API_BEARER_TOKEN"):
    print(name, "available" if os.getenv(name) else "MISSING")
assert all(os.getenv(n) for n in ("DEEPSEEK_API_KEY","TAVILY_API_KEY","API_BEARER_TOKEN"))
PY
```

The checked-in local KB index + pinned MiniLM is the intended local serving
backend; no need to mutate any shared Qdrant collection. Do **not** use
`scripts/preflight_check.py` for offline preflight (it runs a live workflow).
The manifest records Git SHA, complete runtime-source/prompt/lock hashes,
contract and selected non-secret model/configuration settings. Same
configuration must be used for every qualification run and resume. Preserve
it with `outputs/` as a private artifact, not in Git.

## 2. Targeted stage qualification — offline reconstruction first

For incident 3 (Call A output exhaustion), use the [exact workload replay](decisions/v2-call-a-output-exhaustion.md) before another supervised full run.

```bash
INC="$HOME/PyCharmMiscProject/Agents/content-agent-pr13-5fb9361/outputs"
RUN="$INC/runs/71c12ee6-f8f4-4d3c-bd93-f3d6033f751b.json"
uv run python scripts/replay_call_a_incident.py --run-json "$RUN" --checkpoints "$INC/checkpoints.sqlite" --iteration 2 --v2
for CONTROL in negative positive; do
  uv run python scripts/replay_evidence_v2.py --run-json "$RUN" --checkpoints "$INC/checkpoints.sqlite" --journal "$INC/call_b_requests.sqlite" --control "$CONTROL" || break
done
```

After **separate explicit authorization for each command** below, execute
once, stop on unexpected outcome. Original files are read-only/private
copies. Never overwrite prior result paths. Each Call A candidate proposition
change requires manual coverage audit even if its anchor binds. If Call A
cannot distinguish the original repeated example, reject it rather than
invent certainty.

```bash
# Paid stage A — original 58-claim workload
uv run python scripts/replay_call_a_incident.py --run-json "$RUN" --checkpoints "$INC/checkpoints.sqlite" --iteration 2 --v2 --execute-paid --result-json "$PWD/outputs/v2-call-a.json"
# Paid stage B1 — original negative control; expected semantic rejection
uv run python scripts/replay_evidence_v2.py --run-json "$RUN" --checkpoints "$INC/checkpoints.sqlite" --journal "$INC/call_b_requests.sqlite" --control negative --execute-paid --result-json "$PWD/outputs/v2-negative.json"
# Paid stage B2 — separate corrected mixed-evidence positive control, expected pass
uv run python scripts/replay_evidence_v2.py --run-json "$RUN" --checkpoints "$INC/checkpoints.sqlite" --journal "$INC/call_b_requests.sqlite" --control positive --execute-paid --result-json "$PWD/outputs/v2-positive.json"
```

Audit actual quotes, entailment, materiality, complete roster and proofs before
continuing. A valid negative-control rejection is a successful verifier test,
not a successful article. The isolated B command reserves its result path
before dispatch and retains a separate private result; do not retry a reserved
or unknown outcome. Original-cost evidence: $0.012435 for the earlier length
replay, $0.04491 for the 69/58 incident, $0.04903 for the earlier incident.
At original input token usage, B negative max estimate $0.020773, B positive
conservative same-input upper estimate $0.011973; actual new prompt tokens
vary. A approximately $0.01–0.02; each full run approximately $0.02–0.08,
cost gate $0.10 (not a hard invoice ceiling for in-flight requests).
Provider-stage latency observed ~41s for prior 60-claim B; allow 1–5 minutes
for full pipeline excluding human review, uncertain during throttling.
No current paid usage recorded by implementation work.

## 3. Supervised full-run demo (three separate paid permissions)

Only after targeted qualification succeeds. Start server in candidate
directory with environment above:

```bash
uv run python scripts/release_identity.py check --contract evidence-v2 --manifest "$CONTENT_RELEASE_MANIFEST"
uv run python main.py serve --host 127.0.0.1 --port 8099
# from a second terminal:
curl -fsS http://127.0.0.1:8099/health
```

Open http://127.0.0.1:8099 in a browser personally. Paste the bearer token into
the memory-only authenticated UI field. Never paste keys into chat or terminal
logs. Generate **one** topic after approval; use unique slugs/IDs:

1. Basic prediction error: residual, absolute and squared prediction error
   for a small numeric example; narrow statements with explicit assumptions.
2. Gradient descent on a one-dimensional quadratic: explicit objective,
   derivative, one step with stated step size and scope; no universal
   convergence claim.
3. PyTorch warmup and cosine learning-rate scheduling: explicit assumptions,
   distinct example identifiers, narrow code descriptions, external API
   semantics and schedule formula.

At Gate 1 inspect complete draft, claim coverage and every evidence card.
Local proof is code-syntax-only, not API semantics. Mark supported only if
the actual exact evidence establishes the proposition; write a rationale
and affirm coverage. Feedback/rejection must use the real authenticated UI.
At Gate 2 inspect rendered content/equivalence and click explicit layout
approval. Do not publish. For each run after completion:

```bash
uv run python scripts/verify_qualified_run.py --run-id '<actual run UUID>'
```

Preserve the private telemetry JSON, archive bytes, checkpoint DB (after server
stop including any WAL), Call A/Call B/anchor journals, release manifest and sanitized
logs. Independently inspect actual provider response telemetry, elapsed time,
tokens/cost and technical article. All three must be consecutive successful
full runs at the same unchanged reviewed candidate SHA, with independent real
human approvals, before merge recommendation. Stop on any failure. No paid
rerun without diagnosis and new authorization. Do not use historical artifacts
as a fresh live run.

## 4. Rollback / interview readiness

On failure, classify policy rejection vs quality rejection vs extraction/
anchor contract failure vs transport/cost/unknown outcome vs rendering/archive
integrity. Preserve evidence; fail closed. On provider outage during an
interview show the previously **genuinely qualified** run's archived HTML and
telemetry explicitly labelled historical, if one exists. At present there is
no such proven stable release.

After successful qualification designate its immutable SHA and manifest,
record actual three accepted UUIDs and archive hashes, and retain the exact
checkout and state directory separately. To roll back, stop the newer server
(Ctrl+C or its own Compose project stop); never remove its outputs. In the
previously qualified checkout set its original contract/model/backend and
manifest, validate with that version's identity check, then start that
version on loopback in its own directory:

```bash
cd "$STABLE_CHECKOUT"   # owner-selected genuinely qualified immutable checkout
test "$(git rev-parse HEAD)" = "$STABLE_SHA" || exit 1
export CONTENT_RELEASE_MANIFEST="$PWD/outputs/release-identity.json"
export CONTENT_EVIDENCE_CONTRACT=evidence-v2 KB_BACKEND=cswp_local DEEPSEEK_MODEL=deepseek-flash
export PUBLISH_TARGET="" GIT_PUSH_ENABLED=false LANGSMITH_TRACING=false
uv run python scripts/release_identity.py check --contract "$CONTENT_EVIDENCE_CONTRACT" --manifest "$CONTENT_RELEASE_MANIFEST"
uv run python main.py serve --host 127.0.0.1 --port 8099
```

Do not transplant newer checkpoints into the previous release. A separate
offline rehearsal (`tests/test_release_identity_v2.py`) switches two immutable
fixture checkouts and verifies both state directories' bytes, rejecting
cross-release and cross-contract manifests. This is a simulated rollback,
not a claim that a previous live version is qualified.

Docker procedure: retain verified image **repo digest** (not a mutable demo
tag), manifest matching container backend configuration, and dedicated
outputs volume per release. Use an operator-reviewed Compose override with
`image: registry/name@sha256:<qualified-digest>`, `build: !reset null`,
unique project/container names, candidate-specific outputs mount,
`CONTENT_RELEASE_MANIFEST: /app/outputs/release-identity.json`,
`CONTENT_EVIDENCE_CONTRACT: evidence-v2`, disabled publishing, and mount the
manifest read-only. Build the manifest with the matching backend/model
configuration, validate inside the image, use `docker compose -p <release>
-f docker-compose.prod.yml -f <reviewed-override> up -d --no-build` only after
deployment authorization. Rollback stops the newer project and starts the
previous immutable digest/project/volume; never `down -v` or overwrite an
approved archive. No actual container deployment or migration was performed.

## Release acceptance

- [ ] Reviewed final candidate identity; canonical CI full suite zero fails,
  errors/skips; semantic gate, offline inference and lint pass.
- [ ] Targeted Call A, B-negative and B-positive appropriately qualified.
- [ ] Three consecutive authenticated full runs, integrity-verified archive
  and telemetry, same SHA, publishing disabled.
- [ ] Owner designates first proven stable baseline and retains private
  historical artifacts, exact state and compatible image or checkout.
- [ ] Owner reviews merge order and any subsequent release identity changes.
