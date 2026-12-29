"""Incident-shaped Call B capacity and bounded recovery (no real provider)."""
from __future__ import annotations

import json

import pytest

from agent import call_b_journal, nodes, workflow
from agent.claim_inventory import compute_claim_id
from agent.semantic_analyzer.provider import (
    analyze_semantic_evidence,
    call_b_length_retry_budget,
    call_b_output_budget,
)
from tests.conftest import FakeLLMClient, fake_response


@pytest.mark.parametrize("count,expected", [(0, 8000), (1, 8000), (22, 8064),
                                           (40, 13824), (50, 16000),
                                           (60, 16000), (120, 16000)])
def test_initial_and_retry_budgets_are_bounded(count, expected):
    assert call_b_output_budget(count) == expected
    assert call_b_length_retry_budget(expected) == min(24000, expected * 2)


@pytest.mark.parametrize("bad_budget", [0, -1, 24001, True, 1.5])
def test_transport_rejects_invalid_explicit_budget(bad_budget):
    with pytest.raises(ValueError, match="invalid Call B output budget"):
        analyze_semantic_evidence(request_id="invalid", draft_text="", claims=[],
                                  llm_call=lambda **_: pytest.fail("provider called"),
                                  model="deepseek-flash", max_tokens=bad_budget)


def _workload(base_state, count):
    claims = [f"Method {i} requires condition {i} before operation." for i in range(count)]
    support = [f"For method {i}, condition {i} is mandatory before operation, including validation."
               for i in range(count)]
    inventory = [
        {"claim_text": text, "anchor_quote": text, "section": "technical_dive",
         "claim_type": "factual", "material": True,
         "materiality_reason_code": "core_technical_conclusion",
         "materiality_rationale": "Necessary for operation.", "satisfies_req_ids": [],
         "specificity": "substantive", "requires_citation": True}
        for text in claims
    ]
    observations = [
        {"claim_id": compute_claim_id(claim), "support_quotes": [
            {"evidence_id": "WEB-001", "quote": claim},
            {"evidence_id": "KB-001", "quote": support[i]},
        ], "full_entailment": True, "blockers": []}
        for i, claim in enumerate(claims)
    ]
    draft = "\n".join(claims)
    state = {**base_state, "run_id": "call-b-capacity", "iterations": 1,
             "quality_episode": 1, "quality_attempts": 1, "draft_status": "valid",
             "draft_markdown": draft,
             "draft_sections": {k: draft for k in ("problem_framing", "technical_dive",
                                                  "code_snippets", "takeaways")},
             "web_sources": [{"url": "https://fixture.invalid/support", "title": "fixture",
                              "content": draft, "score": 0.9}],
             "kb_results": [{"text": "\n".join(support), "source": "fixture.md",
                             "chunk_index": 0, "distance": 0.1}]}
    return state, inventory, observations


def _response(content, completion, finish="stop", prompt=10_659):
    r = fake_response(content)
    r.choices[0].finish_reason = finish
    r.usage.prompt_tokens = prompt
    r.usage.completion_tokens = completion
    r.usage.total_tokens = prompt + completion
    return r


def _client(monkeypatch, inventory, *responses):
    a = fake_response(json.dumps(inventory), tokens=10_000)
    client = FakeLLMClient(responses=[a, *responses])
    calls = []
    create = client.chat.completions.create

    def capture(**kwargs):
        calls.append(kwargs)
        return create(**kwargs)

    client.chat.completions.create = capture
    monkeypatch.setattr(nodes, "_get_client", lambda: client)
    return client, calls, a


@pytest.mark.parametrize("count", [50, 60])
def test_large_roster_uses_16k_and_preserves_all_quotes(base_state, monkeypatch, count):
    state, inventory, observations = _workload(base_state, count)
    b = _response(json.dumps({"observations": observations}), 12_000)
    client, calls, a = _client(monkeypatch, inventory, b)
    result = nodes.verify_node(state)
    assert client.calls == 2 and calls[1]["max_tokens"] == 16_000
    assert result["verification_status"] == "completed"
    assert {x["claim_id"] for x in result["grounding_report"]} == {x["claim_id"] for x in observations}
    assert all(x["status"] == "verified" for x in result["grounding_report"])
    assert result["total_tokens"] == a.usage.total_tokens + b.usage.total_tokens
    assert result["total_cost_usd"] == pytest.approx(nodes._cost(a.usage) + nodes._cost(b.usage))
    assert call_b_journal.lookup(state["run_id"], "retry") is None
    diag = result["semantic_trace"]["iterations"][0]["semantic_analyzer"]
    assert diag["claim_count"] == count and diag["usage"]["completion_tokens"] == 12_000
    assert diag["retry_outcome"] == "not_needed"


@pytest.mark.parametrize("count,parseable", [(50, False), (60, True)])
def test_length_recovery_reuses_exact_input_and_accounts_for_both_calls(
    base_state, monkeypatch, count, parseable,
):
    state, inventory, observations = _workload(base_state, count)
    content = json.dumps({"observations": observations})
    first = _response(content if parseable else content[:-20], 16_000, "length")
    last = _response(content, 19_000)
    client, calls, a = _client(monkeypatch, inventory, first, last)
    result = nodes.verify_node(state)
    assert client.calls == 3
    assert [c["max_tokens"] for c in calls[1:]] == [16_000, 24_000]
    assert calls[1]["messages"] == calls[2]["messages"]
    assert calls[1]["extra_body"] == calls[2]["extra_body"] == {"thinking": {"type": "disabled"}}
    inp = json.loads(calls[1]["messages"][1]["content"])
    assert len(inp["claims"]) == count and len(inp["evidence_manifest"]) == 2
    assert result["verification_status"] == "completed"
    assert len(result["grounding_report"]) == count
    assert result["total_tokens"] == sum(r.usage.total_tokens for r in (a, first, last))
    assert result["total_cost_usd"] == pytest.approx(sum(nodes._cost(r.usage) for r in (a, first, last)))
    trace = result["semantic_trace"]
    attempts = trace["call_b_observation_attempts"]
    assert [x["finish_reason"] for x in attempts] == ["length", "stop"]
    assert [x["max_tokens"] for x in attempts] == [16_000, 24_000]
    assert [x["usage"]["completion_tokens"] for x in attempts] == [16_000, 19_000]
    assert all(x["claim_count"] == count and x["latency_ms"] >= 0 for x in attempts)
    assert not attempts[0]["success"] and attempts[1]["success"]
    assert trace["iterations"][0]["semantic_analyzer"]["retry_outcome"] == "succeeded"
    assert result["latency_ms"]["verify"] >= 0
    first_row = call_b_journal.lookup(state["run_id"], "initial", nodes._verify_request_id(state))
    retry_row = call_b_journal.lookup(state["run_id"], "retry")
    for field in ("draft_sha256", "roster_sha256", "manifest_sha256"):
        assert first_row[field] == retry_row[field]


@pytest.mark.parametrize("second_content", ["length", "missing", "malformed", "privacy"])
def test_recovery_exhaustion_never_accepts_partial_json_or_redrafts(
    base_state, monkeypatch, second_content,
):
    state, inventory, observations = _workload(base_state, 60)
    content = json.dumps({"observations": observations})
    first = _response(content[:-1], 16_000, "length")
    # Synthetic placeholder represents a credential-shaped provider output;
    # guardrails reject it before retaining unsafe response fields.
    outputs = {
        "length": _response(content, 24_000, "length"),
        "missing": _response(json.dumps({"observations": observations[:-1]}), 12_000),
        "malformed": _response("{broken", 100),
        "privacy": _response('{"value":"Bearer ' + 'x' * 48 + '"}', 100),
    }
    client, _, a = _client(monkeypatch, inventory, first, outputs[second_content])
    result = workflow.verify_step(state, run=nodes.verify_node)
    assert client.calls == 3
    assert result["terminal_status"] == ("policy_blocked" if second_content == "privacy" else "execution_failed")
    assert result["grounding_report"] == []
    assert not workflow.gate1_eligible({**state, **result})
    assert result["total_tokens"] == sum(r.usage.total_tokens for r in (a, first, outputs[second_content]))
    assert result["total_cost_usd"] == pytest.approx(sum(nodes._cost(r.usage) for r in (a, first, outputs[second_content])))
    assert "Bearer " + "x" * 48 not in json.dumps(result)


def test_length_retry_refused_when_projected_cost_would_cross_gate(base_state, monkeypatch):
    state, inventory, observations = _workload(base_state, 60)
    state["total_cost_usd"] = 0.06
    first = _response('{"observations":[', 16_000, "length")
    client, _, _ = _client(monkeypatch, inventory, first)
    result = nodes.verify_node(state)
    assert client.calls == 2
    assert result["terminal_status"] == "resource_exhausted"
    assert result["semantic_trace"]["iterations"][0]["semantic_analyzer"]["retry_outcome"] == "blocked_cost"
    assert call_b_journal.lookup(state["run_id"], "retry") is None


@pytest.mark.parametrize("later_failure", ["length", "quote"])
def test_length_shares_existing_one_retry_slot_across_iterations(base_state, monkeypatch, later_failure):
    state, inventory, observations = _workload(base_state, 50)
    content = json.dumps({"observations": observations})
    client, _, _ = _client(monkeypatch, inventory,
                           _response(content[:-1], 16_000, "length"), _response(content, 10_000))
    result = nodes.verify_node(state)
    assert client.calls == 3 and result["verification_status"] == "completed"
    row = call_b_journal.lookup(state["run_id"], "retry")
    next_state = {**state, "iterations": 2, "call_b_accounted_requests": result["call_b_accounted_requests"]}
    if later_failure == "quote":
        observations[0]["support_quotes"][0]["quote"] = "not in the evidence"
        later = _response(json.dumps({"observations": observations}), 10_000)
    else:
        later = _response(content[:-1], 16_000, "length")
    client, _, _ = _client(monkeypatch, inventory, later)
    result = nodes.verify_node(next_state)
    assert client.calls == 2 and result["terminal_status"] == "execution_failed"
    assert result["semantic_trace"]["iterations"][0]["semantic_analyzer"]["retry_outcome"] == "blocked_retry_cap"
    assert call_b_journal.lookup(state["run_id"], "retry") == row



def test_length_recovery_refuses_changed_manifest(base_state, monkeypatch):
    state, inventory, observations = _workload(base_state, 60)
    first = _response('{"observations":[', 16_000, "length")
    client, _, _ = _client(monkeypatch, inventory, first)
    original = client.chat.completions.create

    def mutate_after_dispatch(**kwargs):
        response = original(**kwargs)
        if client.calls == 2:
            state["kb_results"][0]["text"] += " Changed."
        return response

    client.chat.completions.create = mutate_after_dispatch
    result = nodes.verify_node(state)
    assert client.calls == 2 and result["terminal_status"] == "execution_failed"
    assert call_b_journal.lookup(state["run_id"], "retry") is None
    assert result["grounding_report"] == []
