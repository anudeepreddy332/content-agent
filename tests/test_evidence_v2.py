"""Deterministic production V2 controls; no real providers or approvals."""
import copy
import json

import pytest

from agent import anchor_recovery, evidence_v2, nodes, workflow
from agent.claim_inventory import build_claim_inventory
from agent.evidence_signoff import material_review_bundle, receipt_valid
from agent.reviewer_identity import reviewer_context
from tests.signoff_fixtures import supported_signoff
from tests.coverage_fixtures import grouped
from tests.workflow_fixtures import current_quality

SHAPE = "The code calls torch.randn with literal positional arguments (32, 64)."
LOOP = "The loop header uses range(200) and the loop contains a break targeting it."
SELECT = "The selection expression is lrs[int(np.argmin(losses))]."
EXTERNAL = "Selecting the smallest recorded scalar loss minimizes the recorded loss."
CODE = """```python
x = torch.randn(32, 64)
losses = []
# select the steepest sustained drop
for lr in lrs:
    for _ in range(200):
        if not np.isfinite(theta).all():
            break
    losses.append(float(np.sum(theta ** 2)))
best = lrs[int(np.argmin(losses))]
```"""


def row(text, quote, material=True):
    return {"claim_text": text, "anchor_quote": quote, "claim_type": "code",
            "section": "code_snippets", "material": material, "specificity": "substantive",
            "requires_citation": True}


def state_for(*, negative=False):
    sections = {"problem_framing": "A numerical example.",
                "technical_dive": EXTERNAL, "code_snippets": CODE, "takeaways": "Inspect the code."}
    draft = nodes._assemble_markdown("Loss", sections)
    state = current_quality({"run_id": "v2-control", "iterations": 1, "topic": "Loss",
                             "slug": "v2-control", "draft_markdown": draft,
                             "evidence_contract": evidence_v2.V2, "verification_status": "completed",
                             "reflection_score": 8, "total_cost_usd": .01, "latency_ms": {},
                             "error_log": [], "web_sources": [{"title": "Scalar loss", "url":
                                 "https://example.com/loss", "content": EXTERNAL}], "kb_results": []})
    state["draft_sections"] = sections
    raw = [row(SHAPE, "x = torch.randn(32, 64)"), row(LOOP, "for _ in range(200):"),
           row(SELECT, "best = lrs[int(np.argmin(losses))]"),
           {**row(EXTERNAL, EXTERNAL), "section": "technical_dive"}]
    if negative:
        raw += [row("The loop runs exactly 200 iterations.", "for _ in range(200):", False),
                row("The code selects the steepest sustained drop.", "# select the steepest sustained drop", False)]
    inventory = build_claim_inventory(run_id=state["run_id"], iteration=1, draft_markdown=draft,
                                      raw_claims=raw, schema_version=2)
    observations = []
    for c in inventory["claims"]:
        supported = c["claim_text"] == EXTERNAL
        observations.append({"claim": c["claim_text"], "claim_id": c["claim_id"],
                             "analysis_validity": "VALID", "status": "verified" if supported else "unverified",
                             "support_spans": [{"evidence_id": "WEB-001", "start": 0, "end": len(EXTERNAL),
                                                "text": EXTERNAL}] if supported else [],
                             "full_entailment": supported, "blockers": [], "reason_codes": [],
                             "source_kind": "web" if supported else "none", "source_url":
                                 "https://example.com/loss" if supported else None})
    state["claim_inventory"] = inventory
    state["grounding_report"] = evidence_v2.compose(state, inventory, observations)
    state["grounding_score"] = nodes.engine_compat_grounding_score(state["grounding_report"])
    return state, observations


def test_production_mixed_policy_and_gate1_receipt():
    state, _ = state_for()
    assert evidence_v2.valid_state(state)
    assert [r["evidence_authority"] for r in state["grounding_report"]] == ["local"] * 3 + ["external"]
    assert nodes.semantic_verification_accepted(state)
    assert nodes.material_policy_accepted(state)
    assert nodes.citation_policy_accepted(state)
    assert workflow.gate1_eligible(state)
    bundle = material_review_bundle(state)
    assert bundle["contract_version"] == "material-evidence-signoff-v2"
    assert len(bundle["claims"]) == 4
    assert bundle["claims"][0]["local_proof"] and not bundle["claims"][0]["support_spans"]
    with reviewer_context("fixture-reviewer", state["run_id"], review_id="fixture-review"):
        update = nodes.hitl_approve_update(state, supported_signoff(state), submitted_review_id="fixture-review")
    approved = {**state, **update}
    assert approved["hitl_status"] == "approved" and receipt_valid(approved)
    rendered = nodes.html_gen_node(approved)
    assert rendered["html_output"]
    from agent.initial_html_equivalence import receipt_valid as html_equivalence_valid
    assert html_equivalence_valid({**approved, **rendered})
    tampered = copy.deepcopy(approved)
    tampered["gate1_evidence_signoff"]["contract_version"] = "material-evidence-signoff-v1"
    assert not receipt_valid(tampered)


def test_nonmaterial_code_description_defects_still_block():
    state, _ = state_for(negative=True)
    rows = state["grounding_report"]
    assert [r["evidence_authority"] for r in rows[-2:]] == ["local_limitation"] * 2
    assert nodes.has_blocking_semantic_blockers(rows)
    assert not nodes.semantic_verification_accepted(state)
    assert not workflow.gate1_eligible(state)


@pytest.mark.parametrize("mutation", ["proof", "occurrence", "version", "draft", "roster", "source", "claim"])
def test_forged_stale_mixed_or_missing_state_fails_closed(mutation):
    state, _ = state_for()
    if mutation == "proof":
        state["grounding_report"][0]["local_proof"]["version"] = "forged"
    elif mutation == "occurrence":
        state["claim_inventory"]["claims"][0]["occurrences"][0]["quote"] = "forged"
    elif mutation == "version":
        state["evidence_contract"] = evidence_v2.V1
    elif mutation == "draft":
        state["draft_markdown"] += "changed"
    elif mutation == "roster":
        state["grounding_report"].pop()
    elif mutation == "source":
        state["web_sources"][0]["content"] = "changed"
    else:
        state["grounding_report"][0]["claim"] = "a different assertion"
    assert not evidence_v2.valid_state(state)
    assert not nodes.semantic_verification_accepted(state)
    assert not workflow.gate1_eligible(state)
    assert not nodes.citation_policy_accepted(state)


def test_missing_support_is_not_adverse_and_bound_adverse_survives():
    state, external = state_for()
    external[0]["blockers"] = [{"kind": "contradiction", "explanation": "unbound", "evidence_spans": []}]
    with pytest.raises(ValueError, match="unbound_adverse"):
        evidence_v2.compose(state, state["claim_inventory"], external)
    external[0]["blockers"][0]["evidence_spans"] = external[-1]["support_spans"]
    result = evidence_v2.compose(state, state["claim_inventory"], external)
    assert result[0]["status"] == "unverified" and result[0]["blockers"]
    assert nodes.has_blocking_semantic_blockers(result)


def test_unsupported_code_runtime_claim_not_promoted():
    state, external = state_for()
    inventory = state["claim_inventory"]
    claim = inventory["claims"][0]
    claim["claim_text"] = "The tensor has 32 training samples and 64 input features."
    assert claim["claim_id"] not in evidence_v2.derive_proofs(state, inventory)


def test_repeated_anchor_repair_requires_deterministically_unique_context(tmp_path, monkeypatch):
    monkeypatch.setenv("ANCHOR_JOURNAL_PATH", str(tmp_path / "anchor.sqlite"))
    draft = "A uniquely labelled example.\nx = f(2)\nAnother example.\nx = f(2)"
    original = [row("A uniquely labelled example.", "x = f(2)")]
    request = anchor_recovery.unresolved_rows(draft, original)[0]
    def response(quote):
        return json.dumps([{"row_id": 0, "claim_id": request["claim_id"], "anchor_quote": quote}])
    with pytest.raises(ValueError):
        anchor_recovery.repair(draft, original, response("Another example.\nx = f(2)"))
    result = anchor_recovery.repair(draft, original, response("A uniquely labelled example.\nx = f(2)"))
    assert result[0]["claim_text"] == original[0]["claim_text"]
    assert original[0]["anchor_quote"] == "x = f(2)"
    anchor_recovery.reserve("r", "r:1", "d", "roster", 100, .001)
    with pytest.raises(Exception):
        anchor_recovery.reserve("r", "r:2", "d", "roster", 100, .001)
    assert anchor_recovery.lookup("r")["outcome"] == "reserved"
    anchor_recovery.record("r", "r:1", 50, .002, "succeeded")
    assert anchor_recovery.lookup("r")["tokens"] == 50


def test_production_verify_node_v2_full_transport_roster(monkeypatch, tmp_path):
    from tests.conftest import verify_llm_client
    monkeypatch.setenv("ANCHOR_JOURNAL_PATH", str(tmp_path / "anchor.sqlite"))
    state, observations = state_for()
    state.update(card_id="FIX", series_context="", total_tokens=0, total_cost_usd=0.0)
    raw = [row(SHAPE, "x = torch.randn(32, 64)"), row(LOOP, "for _ in range(200):"),
           row(SELECT, "best = lrs[int(np.argmin(losses))]"),
           {**row(EXTERNAL, EXTERNAL), "section": "technical_dive"}]
    payload = {"observations": [{"claim_id": r["claim_id"], "full_entailment": r["full_entailment"],
                                "support_quotes": [{"evidence_id": s["evidence_id"], "quote": s["text"]}
                                                   for s in r["support_spans"]], "blockers": []}
                               for r in observations]}
    client = verify_llm_client(grouped(state["draft_markdown"], raw), json.dumps(payload))
    client._responses[0].choices[0].finish_reason = "stop"
    monkeypatch.setattr(nodes, "_get_client", lambda: client)
    result = nodes.verify_node(state)
    assert result["verification_status"] == "completed"
    assert client.calls == 2 and len(result["grounding_report"]) == 4
    assert result["total_tokens"] == 200
    assert nodes.semantic_verification_accepted({**state, **result})


def test_production_anchor_recovery_accounted_once(monkeypatch, tmp_path):
    from tests.conftest import FakeLLMClient, fake_response
    from agent.claim_inventory import compute_claim_id
    monkeypatch.setenv("ANCHOR_JOURNAL_PATH", str(tmp_path / "anchor.sqlite"))
    proposition = "A uniquely labelled example."
    draft = proposition + "\nx = f(2)\nAnother example.\nx = f(2)"
    state = {"run_id": "recovery", "topic": "Fixture", "card_id": "FIX", "iterations": 1,
             "draft_markdown": draft, "draft_sections": {}, "web_sources": [], "kb_results": [],
             "evidence_contract": evidence_v2.V2, "total_tokens": 0, "total_cost_usd": 0.0}
    claim_id = compute_claim_id(proposition)
    from agent.anchor_index import DocumentIndex
    repaired = fake_response(json.dumps([{"row_id": 0, "claim_id": claim_id,
                                         "anchor_quote": proposition + "\nx = f(2)",
                                         "anchor_block_id": DocumentIndex(draft).blocks[0].label}]))
    repaired.choices[0].finish_reason = "stop"
    initial = fake_response(grouped(draft, [row(proposition, "x = f(2)", False)]))
    initial.choices[0].finish_reason = "stop"
    client = FakeLLMClient(responses=[initial,
                                      repaired,
                                      fake_response(json.dumps({"observations": [{"claim_id": claim_id,
                                          "full_entailment": False, "support_quotes": [], "blockers": []}]}))])
    monkeypatch.setattr(nodes, "_get_client", lambda: client)
    result = nodes.verify_node(state)
    assert result["verification_status"] == "completed" and client.calls == 3
    assert result["total_tokens"] == 300
    assert anchor_recovery.lookup("recovery")["outcome"] == "succeeded"
    replay = nodes.verify_node(state)
    assert replay["terminal_status"] == "execution_failed" and replay["total_tokens"] == 300
    assert client.calls == 3


def test_v2_section_mismatch_and_repeated_occurrences_are_not_guessed():
    from agent.claim_inventory import inventory_critical_failures
    draft = "## Code\n```python\nx = f(2)\n```\n## Takeaways\nx = f(2)\n"
    inventory = build_claim_inventory(run_id="r", iteration=1, draft_markdown=draft, schema_version=2,
                                      raw_claims=[row("A derived claim.", "x = f(2)")])
    assert inventory_critical_failures(inventory)
