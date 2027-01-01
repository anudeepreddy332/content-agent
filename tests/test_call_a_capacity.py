"""V2 production verification path: length is never article-quality feedback."""
import json
from unittest.mock import Mock

import pytest

from agent import call_a, call_b_journal, evidence_v2, graph, nodes, workflow
from tests.conftest import FakeLLMClient, fake_response
from tests.coverage_fixtures import grouped
from tests.test_evidence_v2 import EXTERNAL, state_for, row, SHAPE, LOOP, SELECT


def response(content, finish="stop", tokens=100):
    r = fake_response(content, tokens)
    r.choices[0].finish_reason = finish
    return r


def fixture():
    state, obs = state_for()
    state.update(card_id="FIX", series_context="", total_tokens=0, total_cost_usd=0.0)
    raw = [row(SHAPE, "x = torch.randn(32, 64)"), row(LOOP, "for _ in range(200):"),
           row(SELECT, "best = lrs[int(np.argmin(losses))]"),
           {**row(EXTERNAL, EXTERNAL), "section": "technical_dive"}]
    payload = {"observations": [{"claim_id": r["claim_id"], "full_entailment": r["full_entailment"],
                "support_quotes": [{"evidence_id": s["evidence_id"], "quote": s["text"]} for s in r["support_spans"]],
                "blockers": []} for r in obs]}
    return state, grouped(state["draft_markdown"], raw), json.dumps(payload)


def install(monkeypatch, responses):
    client = FakeLLMClient(responses=responses)
    calls = []
    original = client.chat.completions.create
    def capture(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)
    client.chat.completions.create = capture
    monkeypatch.setattr(nodes, "_get_client", lambda: client)
    return calls


def test_budget_incident_sizes_and_bounds():
    assert call_a.output_budget("x" * 5744) == 20_000
    assert call_a.output_budget("x" * 6268) == 21_000
    assert call_a.output_budget("x") == 12_000
    assert call_a.output_budget("x" * 100_000) == 24_000
    assert call_a.recovery_budget(20_000) == 30_000
    assert call_a.recovery_budget(24_000) == 32_000


@pytest.mark.parametrize("truncated", [True, False])
def test_initial_or_recovery_success_preserves_production_roster(monkeypatch, truncated):
    state, raw, b = fixture()
    initial = [response(raw[:-5], "length", 12000)] if truncated else []
    calls = install(monkeypatch, initial + [response(raw), response(b)])
    result = nodes.verify_node(state)
    assert result["verification_status"] == "completed"
    assert evidence_v2.valid_state({**state, **result})
    from agent.anchor_index import DocumentIndex
    from agent.claim_inventory import build_claim_inventory
    from agent.extraction_coverage import CoverageDirectory
    expected = build_claim_inventory(run_id=state["run_id"], iteration=state["iterations"],
        draft_markdown=state["draft_markdown"], raw_claims=CoverageDirectory(DocumentIndex(state["draft_markdown"])).parse(json.loads(raw))[0],
        brief_requirements=state.get("brief_requirements"), schema_version=2,
        anchor_index=DocumentIndex(state["draft_markdown"]))
    assert result["claim_inventory"] == expected
    assert [c["claim_id"] for c in expected["claims"]] == [c["claim_id"] for c in state["claim_inventory"]["claims"]]
    assert result["total_tokens"] == 200 + (12000 if truncated else 0)
    assert result["total_cost_usd"] == pytest.approx(result["total_tokens"] / 2 * (0.27 + 1.10) / 1e6)
    assert len(calls) == 2 + truncated
    if truncated:
        assert calls[0]["messages"] == calls[1]["messages"]
        assert calls[0]["max_tokens"] < calls[1]["max_tokens"]
        assert calls[1]["timeout"] <= calls[0]["timeout"]
        assert [a["outcome"] for a in result["semantic_trace"]["call_a_attempts"]] == ["provider_length", "completed"]
    replay = nodes.verify_node(state)
    assert replay["total_tokens"] == result["total_tokens"] and len(calls) == 2 + truncated


@pytest.mark.parametrize("parseable", [True, False])
def test_persistently_truncated_graph_stops_without_redraft_or_call_b(monkeypatch, base_state, parseable):
    state, raw, _ = fixture()
    content = raw if parseable else raw[:-5]
    calls = install(monkeypatch, [response(content, "length"), response(content, "length")])
    draft = Mock(return_value={"draft_sections": state["draft_sections"], "draft_markdown": state["draft_markdown"], "draft_status": "valid"})
    monkeypatch.setattr(graph, "retrieve_node", lambda state: {})
    monkeypatch.setattr(graph, "draft_node", draft)
    result = graph.build_graph().invoke({**base_state, "evidence_contract": evidence_v2.V2})
    assert result["iterations"] == result["quality_attempts"] == 1
    assert result["terminal_status"] == "execution_failed"
    assert "output capacity exhausted" in result["terminal_message"]
    assert result["claim_inventory"] is None and not result["grounding_report"]
    assert len(calls) == 2 and result["total_tokens"] == 200
    draft.assert_called_once()
    assert call_b_journal.lookup(base_state["run_id"], "initial", nodes._verify_request_id(result)) is None
    diagnostics = result["semantic_trace"]["iterations"][0]["output_diagnostics"]
    assert [d["parse"]["status"] for d in diagnostics] == ["ok" if parseable else "failed"] * 2


@pytest.mark.parametrize("content,finish,category", [("[", "stop", "malformed_json"),
    ('[{"unexpected": 1}]', "stop", "coverage_failed"), ("[]", "stop", "coverage_failed"),
    ("[]", "content_filter", "incomplete_finish")])
def test_other_extraction_failure_no_length_recovery(monkeypatch, content, finish, category):
    state, _, _ = fixture()
    calls = install(monkeypatch, [response(content, finish)])
    result = nodes.verify_node(state)
    assert result["terminal_status"] == "execution_failed" and category in result["terminal_message"]
    assert len(calls) == 1 and result["total_tokens"] == 100


def test_parseable_length_initial_never_reused(monkeypatch):
    state, raw, _ = fixture()
    calls = install(monkeypatch, [response(raw, "length"), response("[", "stop")])
    result = nodes.verify_node(state)
    assert result["claim_inventory"] is None and result["terminal_status"] == "execution_failed"
    assert "malformed_json" in result["terminal_message"] and len(calls) == 2


def test_cost_preflight_and_length_recovery_cost(monkeypatch):
    state, raw, _ = fixture()
    calls = install(monkeypatch, [response(raw, "length", 12000)])
    state["total_cost_usd"] = .08
    result = nodes.verify_node(state)
    assert len(calls) == 1 and "length_blocked_cost" in result["terminal_message"]
    assert result["total_tokens"] == 12000
    state["run_id"] = "cost-initial"
    state["total_cost_usd"] = .095
    result = nodes.verify_node(state)
    assert len(calls) == 1 and result["terminal_status"] == "resource_exhausted"


def test_durable_recovery_slot_and_unknown_restart(monkeypatch):
    state, _, _ = fixture()
    key = nodes._verify_request_id(state)
    call_a.reserve(state["run_id"], key, "initial", "digest", 12000)
    call_a.record(state["run_id"], key, "initial", "provider_length", {"prompt_tokens": 100, "completion_tokens": 12000}, 12100, .013227, "length", 10)
    call_a.reserve(state["run_id"], key, "recovery", "digest", 20000)
    calls = install(monkeypatch, [])
    result = nodes.verify_node(state)
    assert not calls and result["total_tokens"] == 12100 and result["provider_usage_status"] == "unknown"
    assert result["total_cost_usd"] == pytest.approx(.013227)
    again = nodes.verify_node({**state, **result})
    assert again["total_tokens"] == 12100
    with pytest.raises(Exception):
        call_a.reserve(state["run_id"], "another-key", "recovery", "digest", 24000)


def test_unknown_transport_does_not_retry(monkeypatch):
    state, _, _ = fixture()
    client = FakeLLMClient(errors=[RuntimeError("sensitive diagnostic")])
    monkeypatch.setattr(nodes, "_get_client", lambda: client)
    result = nodes.verify_node(state)
    assert result["terminal_status"] == "execution_failed" and result["provider_usage_status"] == "unknown"
    assert client.calls == 1 and "sensitive diagnostic" not in str(result)


def test_deadline_prevents_recovery(monkeypatch):
    state, raw, _ = fixture()
    clock = iter([0, 0, 0, 1, 120, 121])
    # Deterministic elapsed stage budget (no actual sleeping).
    monkeypatch.setattr(call_a.time, "monotonic", lambda: next(clock, 121))
    calls = install(monkeypatch, [response(raw, "length")])
    result = nodes.verify_node(state)
    assert len(calls) == 1 and "length_blocked_deadline" in result["terminal_message"]


def test_known_recovery_usage_on_privacy_rejection(monkeypatch):
    state, raw, _ = fixture()
    calls = install(monkeypatch, [response(raw, "length"), response("secret-like response")])
    from agent.runtime_guardrails import GuardrailViolation
    original = call_a.require_safe_provider_response
    def screen(r):
        if r.choices[0].message.content == "secret-like response":
            raise GuardrailViolation("credential_pattern")
        return original(r)
    monkeypatch.setattr(call_a, "require_safe_provider_response", screen)
    result = nodes.verify_node(state)
    assert len(calls) == 2 and result["terminal_status"] == "policy_blocked"
    assert result["total_tokens"] == 200 and "secret-like response" not in str(result)
    assert call_a.lookup(state["run_id"], nodes._verify_request_id(state))[-1]["total_tokens"] == 100


def test_recovery_cap_applies_across_iterations(monkeypatch):
    state, raw, _ = fixture()
    call_a.reserve(state["run_id"], "previous-iteration", "recovery", "digest", 20000)
    calls = install(monkeypatch, [response(raw, "length")])
    result = nodes.verify_node(state)
    assert len(calls) == 1 and "length_retry_cap" in result["terminal_message"]


def test_null_content_length_still_uses_bounded_recovery(monkeypatch):
    state, raw, b = fixture()
    calls = install(monkeypatch, [response(None, "length"), response(raw), response(b)])
    result = nodes.verify_node(state)
    assert result["verification_status"] == "completed" and result["total_tokens"] == 300
    assert len(calls) == 3 and calls[0]["messages"] == calls[1]["messages"]
    assert result["semantic_trace"]["call_a_attempts"][0]["outcome"] == "provider_length"
