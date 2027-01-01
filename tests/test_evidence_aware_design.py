"""Design-only proof of feasibility; NO production authority, execution or providers.

The closed proof grammar deliberately verifies syntax, not PyTorch/NumPy
runtime behavior. A positive mixed workload cannot pass production V1 without
a reviewed provenance/citation/signoff migration. The tests demonstrate that
boundary rather than simulate a new acceptance gate.
"""
from __future__ import annotations

import ast
import io
import json
import tokenize

import pytest
from markdown_it import MarkdownIt

from agent import nodes, workflow
from agent.claim_inventory import build_claim_inventory, call_b_roster, inventory_critical_failures
from agent.evidence_signoff import EvidenceSignoffError, material_review_bundle
from agent.semantic_analyzer.provider import analyze_semantic_evidence
from agent.semantic_analyzer.status_engine import sha256_utf8
from tests.workflow_fixtures import current_quality

# Small incident-derived synthetic control, no original retrieved passages.
CODE = """x = torch.randn(32, 64)
losses = []
for lr in lrs:
    for _ in range(200):
        if not np.isfinite(theta).all():
            break
    losses.append(terminal_loss(theta))
best = lrs[int(np.argmin(losses))]
"""
SHAPE = "The code calls torch.randn with literal positional arguments 32 and 64."
SELECT = "The selection expression is lrs[int(np.argmin(losses))]."
LOOP = "The loop uses range(200) and contains a break targeting that loop."
SHAPE_ANCHOR = "torch.randn(32, 64)"
SELECT_ANCHOR = "best = lrs[int(np.argmin(losses))]"
LOOP_ANCHOR = "for _ in range(200):\n        if not np.isfinite(theta).all():\n            break"
FIXED_DRAFT = "## Code\n```python\n" + CODE + "```\n"
EXTERNAL = "A nonnegative scalar squared loss is minimized by selecting the smallest recorded value."
MATH = "For t=T>0, the multiplier (1+cos(pi*t/T))/2 is zero."
SOURCE = (
    "For a list of nonnegative scalar squared losses, selecting its smallest "
    "recorded value minimizes the recorded loss. "
    "For T>0 and t=T, (1+cos(pi*t/T))/2 = (1+cos(pi))/2 = 0."
)


def _row(text, anchor, *, kind="factual", material=True):
    return {"claim_text": text, "anchor_quote": anchor, "claim_type": kind,
            "section": "code_snippets", "material": material,
            "materiality_reason_code": None, "materiality_rationale": None,
            "satisfies_req_ids": [], "specificity": "substantive", "requires_citation": None}


def _inventory(draft, rows):
    return build_claim_inventory(run_id="t", iteration=1, draft_markdown=draft,
                                 raw_claims=rows, brief_requirements=[])


def _literal_int(node, expected):
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == expected


def _qualified_call(node, name, args):
    return (isinstance(node, ast.Call) and not node.keywords and
            isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and
            (node.func.value.id, node.func.attr) == name and len(node.args) == len(args) and
            all(_literal_int(arg, value) for arg, value in zip(node.args, args)))


def _own_break(loop):
    # Only count breaks targeting this loop, not nested loops/functions.
    stack = list(loop.body)
    while stack:
        item = stack.pop()
        if isinstance(item, ast.Break):
            return True
        if isinstance(item, (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(item))
    return False


def _bounded_ast(code):
    # Shadow-only bounds: small ASCII LF snippets, bounded tokens and nesting.
    # No import, eval, execution, subprocess, arbitrary calls or literal_eval.
    if not code.isascii() or "\r" in code or len(code) > 4096 or len(code.splitlines()) > 80:
        return None
    try:
        depth = 0
        for i, token in enumerate(tokenize.generate_tokens(io.StringIO(code).readline)):
            if i > 512:
                return None
            if token.type == tokenize.OP:
                if token.string in ("(", "[", "{"):
                    depth += 1
                elif token.string in (")", "]", "}"):
                    depth -= 1
                if not 0 <= depth <= 20:
                    return None
        tree = ast.parse(code, mode="exec")
        if sum(1 for _ in ast.walk(tree)) > 512:
            return None
        return tree
    except (SyntaxError, tokenize.TokenError, ValueError, RecursionError):
        return None


def shadow_proof(draft, claim):
    """Return proof only for one exact closed-grammar local syntax proposition."""
    if len(draft) > 16384 or "\r" in draft or inventory_critical_failures({"claims": [claim]}):
        return None
    occurrences = claim["occurrences"]
    if len(occurrences) != 1:
        return None
    location = occurrences[0]
    start, end = location["start"], location["end"]
    anchor = claim["anchor_quote"]
    if draft[start:end] != anchor or draft.find(anchor) != start or draft.find(anchor, start + 1) != -1:
        return None
    lines = draft.splitlines(keepends=True)
    for token in MarkdownIt("commonmark").parse(draft):
        if token.type != "fence" or token.level != 0 or token.info != "python":
            continue
        first, last = token.map
        if lines[first] != "```python\n" or lines[last - 1].strip("\n") != "```":
            continue
        code_start = sum(map(len, lines[:first + 1]))
        code = "".join(lines[first + 1:last - 1])
        if code != token.content or not code_start <= start < end <= code_start + len(code):
            continue
        tree = _bounded_ast(code)
        if tree is None:
            return None
        for node in ast.walk(tree):
            # Exact source segments are within an immutable, uniquely located
            # code block; do not trust arbitrary text inside comments/strings.
            if ast.get_source_segment(code, node) != anchor:
                continue
            predicate = None
            if claim["claim_text"] == SHAPE and _qualified_call(node, ("torch", "randn"), (32, 64)):
                predicate = "literal_call_arguments"
            elif claim["claim_text"] == SELECT and isinstance(node, ast.Assign):
                # Compare parsed expression, not a comment or string constant.
                expected = ast.parse(SELECT_ANCHOR, mode="exec").body[0]
                if ast.dump(node) == ast.dump(expected):
                    predicate = "selection_expression"
            elif claim["claim_text"] == LOOP and isinstance(node, ast.For):
                call = node.iter
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and
                    call.func.id == "range" and not call.keywords and len(call.args) == 1 and
                    _literal_int(call.args[0], 200) and _own_break(node)):
                    predicate = "literal_loop_header_and_early_exit"
            if predicate:
                body = {"authority": "shadow-static-syntax-v0", "claim_id": claim["claim_id"],
                        "draft_sha256": sha256_utf8(draft), "block_sha256": sha256_utf8(code),
                        "block_span": [code_start, code_start + len(code)],
                        "anchor_span": [start, end], "predicate": predicate,
                        "claim_text": claim["claim_text"]}
                return {**body, "proof_sha256": sha256_utf8(json.dumps(body, sort_keys=True))}
    return None


@pytest.mark.parametrize("text,anchor,predicate", [
    (SHAPE, SHAPE_ANCHOR, "literal_call_arguments"),
    (SELECT, SELECT_ANCHOR, "selection_expression"),
    (LOOP, LOOP_ANCHOR, "literal_loop_header_and_early_exit"),
])
def test_corrected_local_positive_control(text, anchor, predicate):
    claim, = _inventory(FIXED_DRAFT, [_row(text, anchor, kind="factual")])["claims"]
    proof = shadow_proof(FIXED_DRAFT, claim)
    assert proof and proof["predicate"] == predicate
    assert proof["claim_id"] == claim["claim_id"]
    start, end = proof["anchor_span"]
    assert FIXED_DRAFT[start:end] == anchor
    start, end = proof["block_span"]
    assert sha256_utf8(FIXED_DRAFT[start:end]) == proof["block_sha256"]
    # Recompute and compare all fields rather than trust a supplied digest.
    assert shadow_proof(FIXED_DRAFT + "\n", claim) != proof


@pytest.mark.parametrize("text,anchor", [
    ("The tensor always has 32 samples and 64 features at runtime.", SHAPE_ANCHOR),
    ("The sweep selects the steepest sustained loss reduction.", SELECT_ANCHOR),
    ("The loop runs exactly 200 iterations per candidate.", LOOP_ANCHOR),
    ("This algorithm guarantees convergence.", SHAPE_ANCHOR),
])
def test_overbroad_or_defective_local_claim_remains_unresolved(text, anchor):
    claim, = _inventory(FIXED_DRAFT, [_row(text, anchor, kind="code")])["claims"]
    assert shadow_proof(FIXED_DRAFT, claim) is None


@pytest.mark.parametrize("code", [
    '# torch.randn(32, 64)\n',
    'message = "torch.randn(32, 64)"\n',
    'x = torch.randn(32, 64)\ny = torch.randn(32, 64)\n',
    'x = torch.randn(32, 64)\n' + '#' * 4100 + '\n',
])
def test_untrusted_comment_string_ambiguous_or_oversize_fails_closed(code):
    draft = "## Code\n```python\n" + code + "```\n"
    claim, = _inventory(draft, [_row(SHAPE, SHAPE_ANCHOR, kind="code")])["claims"]
    assert shadow_proof(draft, claim) is None


def test_nested_break_does_not_prove_outer_loop_early_exit():
    code = "for _ in range(200):\n    for x in xs:\n        break\n"
    draft = "```python\n" + code + "```\n"
    claim, = _inventory(draft, [_row(LOOP, code.rstrip(), kind="code")])["claims"]
    assert shadow_proof(draft, claim) is None


def _analyze(draft, inventory, observations):
    roster = call_b_roster(inventory)
    return analyze_semantic_evidence(
        request_id="t:1:verify", draft_text=draft, claims=roster,
        web_sources=[{"url": "https://fixture.test/independent", "title": "Synthetic source", "content": SOURCE}],
        kb_results=[], llm_call=lambda **_: {"content": json.dumps({"observations": observations}),
                                            "model": "fixture", "id": "test-only"}, model="fixture")


def _external_observation(claim, quote, *, full=True, blockers=None):
    return {"claim_id": claim["claim_id"], "support_quotes": [{"evidence_id": "WEB-001", "quote": quote}],
            "full_entailment": full, "blockers": blockers or []}


def _state(base_state, draft, inventory, result):
    return current_quality({**base_state, "run_id": "t", "iterations": 1, "draft_markdown": draft,
                            "claim_inventory": inventory, "grounding_report": result.grounding_report,
                            "verification_status": "completed", "total_cost_usd": 0.0,
                            "web_sources": [{"url": "https://fixture.test/independent", "title": "Synthetic source",
                                             "content": SOURCE}], "kb_results": [], "reflection_score": 0})


def test_positive_external_and_math_current_quality_control(base_state):
    # The external passages, arithmetic endpoint and assumptions were audited
    # manually; the transport is a deterministic expected observation fixture.
    draft = EXTERNAL + "\n\n" + MATH
    inv = _inventory(draft, [_row(EXTERNAL, EXTERNAL), _row(MATH, MATH)])
    observations = [_external_observation(inv["claims"][0], SOURCE.split(" For T>")[0]),
                    _external_observation(inv["claims"][1], SOURCE[SOURCE.index("For T>"):])]
    result = _analyze(draft, inv, observations)
    assert result.success
    state = _state(base_state, draft, inv, result)
    assert [r["status"] for r in result.grounding_report] == ["verified", "verified"]
    assert workflow.verification_eligible(state)
    assert not workflow.gate1_eligible(state)  # never simulate a provider reflection or approval
    assert len(material_review_bundle(state)["claims"]) == 2


def test_corrected_mixed_positive_shadow_cannot_pass_current_external_only_contract(base_state):
    draft = EXTERNAL + "\n\n" + MATH + "\n\n" + FIXED_DRAFT
    inv = _inventory(draft, [_row(EXTERNAL, EXTERNAL), _row(MATH, MATH),
                              _row(SHAPE, SHAPE_ANCHOR, kind="code"),
                              _row(SELECT, SELECT_ANCHOR, kind="code"),
                              _row(LOOP, LOOP_ANCHOR, kind="code")])
    claims = inv["claims"]
    proofs = [shadow_proof(draft, c) for c in claims[2:]]
    assert all(proofs) and {p["claim_id"] for p in proofs} == {c["claim_id"] for c in claims[2:]}
    observations = [_external_observation(claims[0], SOURCE.split(" For T>")[0]),
                    _external_observation(claims[1], SOURCE[SOURCE.index("For T>"):])]
    observations.extend({"claim_id": c["claim_id"], "support_quotes": [], "full_entailment": False,
                         "blockers": []} for c in claims[2:])
    result = _analyze(draft, inv, observations)
    assert result.success
    by_id = {r["claim_id"]: r for r in result.grounding_report}
    assert len(by_id) == len(claims) == len(result.grounding_report)
    assert set(by_id) == {c["claim_id"] for c in claims}
    assert [by_id[c["claim_id"]]["status"] for c in claims] == ["verified", "verified", "unverified", "unverified", "unverified"]
    state = _state(base_state, draft, inv, result)
    assert not workflow.verification_eligible(state)
    # Demonstrate why simply setting verified for a proof is NOT the correction.
    # This is a synthetic forbidden splice in a test, never a production update.
    for row in state["grounding_report"]:
        if row["claim_id"] in {c["claim_id"] for c in claims[2:]}:
            row["status"] = "verified"
    assert not nodes.citation_policy_accepted(state)
    with pytest.raises(EvidenceSignoffError, match="no bound support"):
        material_review_bundle(state)
    # A local ID cannot be smuggled into external quotes.
    observations[2]["support_quotes"] = [{"evidence_id": "LOCAL-001", "quote": SHAPE_ANCHOR}]
    observations[2]["full_entailment"] = True
    assert not _analyze(draft, inv, observations).success


def test_missing_support_and_actual_contradiction_current_contract(base_state):
    unsupported = "This schedule always guarantees convergence."
    contrary = "The multiplier at t=T>0 is one."
    draft = unsupported + "\n\n" + contrary
    inv = _inventory(draft, [_row(unsupported, unsupported), _row(contrary, contrary)])
    a, b = inv["claims"]
    observations = [{"claim_id": a["claim_id"], "support_quotes": [], "full_entailment": False, "blockers": []},
                    {"claim_id": b["claim_id"], "support_quotes": [], "full_entailment": False,
                     "blockers": [{"kind": "contradiction", "explanation": "The endpoint formula is zero.",
                                   "evidence_quotes": [{"evidence_id": "WEB-001", "quote": SOURCE[SOURCE.index("For T>"):]}]}]}]
    result = _analyze(draft, inv, observations)
    assert result.success
    by_id = {r["claim_id"]: r for r in result.grounding_report}
    assert by_id[a["claim_id"]]["blockers"] == []
    assert by_id[b["claim_id"]]["blockers"][0]["kind"] == "contradiction"
    assert not workflow.verification_eligible(_state(base_state, draft, inv, result))


def test_distinct_context_merge_exposes_current_signoff_representation_limit(base_state):
    # Real current binder accepts each exact contextual occurrence then merges
    # the proposition. Gate 1 currently retains only the first anchor_quote,
    # so the second span cannot satisfy its equality assertion.
    first = "First explanation: " + EXTERNAL
    second = "Second explanation: " + EXTERNAL
    draft = first + "\n\n" + second
    inv = _inventory(draft, [_row(EXTERNAL, first), _row(EXTERNAL, second)])
    claim, = inv["claims"]
    assert len(claim["occurrences"]) == 2 and not inventory_critical_failures(inv)
    result = _analyze(draft, inv, [_external_observation(claim, SOURCE.split(" For T>")[0])])
    assert result.success and result.grounding_report[0]["status"] == "verified"
    with pytest.raises(EvidenceSignoffError, match="stale material-claim anchor"):
        material_review_bundle(_state(base_state, draft, inv, result))
