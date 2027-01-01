"""Production indexed anchoring and controlled graph qualification; zero provider I/O."""
import copy
import json
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent import anchor_recovery, evidence_v2, nodes, workflow
from agent.anchor_index import DocumentIndex
from agent.claim_inventory import (ANCHOR_AMBIGUOUS, ANCHOR_BOUND, ANCHOR_CONFLICT,
    ANCHOR_FAILED, build_claim_inventory, compute_claim_id, inventory_critical_failures)
from agent.reviewer_identity import reviewer_context
from tests.conftest import FakeLLMClient, fake_response
from tests.coverage_fixtures import grouped
from tests.signoff_fixtures import supported_signoff
from tests.test_evidence_v2 import state_for


def row(claim, quote, block=None, section=None, kind="code"):
    return dict(claim_text=claim, anchor_quote=quote, anchor_block_id=block,
                section=section, claim_type=kind, material=True, requires_citation=True,
                specificity="substantive")


def label(index, quote, occurrence=0):
    from agent.claim_inventory import bind_anchor_occurrences
    start, end = bind_anchor_occurrences(index.draft, quote)[occurrence]
    return index.origin(start, end).label


def build(index, rows):
    return build_claim_inventory(run_id="test", iteration=1, draft_markdown=index.draft,
                                 raw_claims=rows, schema_version=2, anchor_index=index)


def test_unicode_nested_markdown_and_prose_only():
    draft = "# Καλημέρα\r\n\r\n- café and 🧪.\r\n  - Nested idea: naïve.\r\n\r\n> A quotation.\r\n"
    idx = DocumentIndex(draft)
    q = "naïve"
    r = row("A nested idea.", q, label(idx, q), kind="factual")
    inv = build(idx, [r])
    assert not inventory_critical_failures(inv)
    o = inv["claims"][0]["occurrences"][0]
    assert draft[o["start"]:o["end"]] == q
    assert draft.encode()[o["byte_start"]:o["byte_end"]].decode() == q
    assert o["byte_start"] > o["start"]
    assert DocumentIndex(draft).directory() == idx.directory()
    assert DocumentIndex(draft + "\n").resolve(r)[0] == ANCHOR_CONFLICT


def test_no_equations_or_code_and_multiblock():
    draft = "A paragraph.\n\nA second paragraph.\n"
    idx = DocumentIndex(draft)
    q = "A paragraph.\n\nA second paragraph."
    c = build(idx, [row("A pair of paragraphs.", q, label(idx, q), kind="factual")])["claims"][0]
    assert c["anchor_validity"] == ANCHOR_BOUND
    assert len(c["occurrences"][0]["covered_blocks"]) == 2


def test_missing_repeated_conflict_distinct():
    d = "## A\n\nThe result is 4.\n\n## B\n\nThe result is 4.\n"
    idx = DocumentIndex(d)
    q = "The result is 4."
    assert idx.resolve(row("A result.", "absent", kind="factual"))[0] == ANCHOR_FAILED
    assert idx.resolve(row("A result.", q, label(idx, q), kind="factual"))[0] == ANCHOR_AMBIGUOUS
    assert idx.resolve(row("A result.", q, "forged", kind="factual"))[0] == ANCHOR_CONFLICT
    assert idx.resolve(row("A result.", q, label(idx, "## A"), kind="factual"))[0] == ANCHOR_CONFLICT


def fence(text):
    return f"```python\n{text}\n```\n\n"


def test_contiguous_examples_and_named_scope():
    d = "## Illustrations\n\n" + fence("x = f(2)") + fence("def measure():\n    x = f(2)") + fence("x = f(2)")
    idx = DocumentIndex(d)
    q = "x = f(2)"
    first = row("The first code example computes x as f(2).", q, label(idx, q))
    third = row("The third code example computes x as f(2).", q, label(idx, q, 2))
    named = row("The measure function computes x as f(2).", q, label(idx, q, 1))
    for r, n in [(first, 0), (named, 1), (third, 2)]:
        assert idx.resolve(r)[0] == ANCHOR_BOUND
        assert idx.resolve({**r, "anchor_block_id": label(idx, q, (n+1)%3)})[0] == ANCHOR_CONFLICT
    inv = build(idx, [first, third, named])
    assert len(inv["claims"]) == 3 and not inventory_critical_failures(inv)


def test_explicit_ordinals_not_fence_order_and_nested_ambiguity():
    q = "x = f(2)"
    d = "## Example 2\n\n" + fence(q) + "## Example 1\n\n" + fence(q)
    idx = DocumentIndex(d)
    first = row("The first code example computes x as f(2).", q, label(idx, q, 1))
    assert idx.resolve(first)[0] == ANCHOR_BOUND
    assert idx.resolve({**first, "anchor_block_id": label(idx, q, 0)})[0] == ANCHOR_CONFLICT
    prose_labelled = DocumentIndex("Example 2 is shown before Example 1.\n\n" + fence(q) + fence(q))
    assert prose_labelled.resolve(row(first["claim_text"], q, label(prose_labelled, q)))[0] == ANCHOR_CONFLICT
    nested = DocumentIndex("## Examples\n\n- Nested:\n\n  ```python\n  x = f(2)\n  ```\n\n" + fence(q))
    assert nested.resolve(row(first["claim_text"], q, label(nested, q)))[0] == ANCHOR_CONFLICT
    unique = DocumentIndex("- Nested:\n\n  ```python\n  x = f(7)\n  ```\n")
    # Source location remains valid; unsupported lexical/semantic proof not minted.
    assert unique.resolve(row("The code contains a call.", "x = f(7)", label(unique, "x = f(7)")))[0] == ANCHOR_BOUND


def test_repeated_same_scope_and_wrong_section():
    d = "## Code\n\n" + fence("def measure():\n    x = f(2)\n    x = f(2)") + "## Takeaways\n\nA claim.\n"
    idx = DocumentIndex(d)
    q = "x = f(2)"
    r = row("The measure function computes x as f(2).", q, label(idx, q), "code_snippets")
    assert idx.resolve(r)[0] == ANCHOR_AMBIGUOUS
    assert idx.resolve(row("A claim.", "A claim.", label(idx, "A claim."), "code_snippets", "factual"))[0] == ANCHOR_CONFLICT


def test_recovery_corrects_wrong_label_but_not_arbitrary_referent():
    idx = DocumentIndex(fence("x = f(2)") + fence("x = f(2)"))
    q = "x = f(2)"
    claim = "The second code example computes x as f(2)."
    r = row(claim, q, label(idx, q))
    def payload(block_id, quote=q):
        return json.dumps([{"row_id": 0, "claim_id": compute_claim_id(claim),
                            "anchor_quote": quote, "anchor_block_id": block_id}])
    with pytest.raises(ValueError):
        anchor_recovery.repair(idx.draft, [r], payload(label(idx, q)), index=idx)
    fixed = anchor_recovery.repair(idx.draft, [r], payload(label(idx, q, 1)), index=idx)
    assert fixed[0] == {**r, "anchor_block_id": label(idx, q, 1)}
    assert not inventory_critical_failures(build(idx, fixed))
    r = {**r, "claim_text": "An unqualified example computes x."}
    with pytest.raises(ValueError):
        anchor_recovery.repair(idx.draft, [r], json.dumps([{"row_id": 0,
            "claim_id": compute_claim_id(r["claim_text"]), "anchor_quote": q,
            "anchor_block_id": label(idx, q, 1)}]), index=idx)


def test_cross_section_duplicates_retained_in_one_claim():
    draft = "## Technical Deep-Dive\n\nThe value is 4.\n\n## Takeaways\n\nThe value is 4.\n"
    idx = DocumentIndex(draft)
    q = "The value is 4."
    rows = [row("The value equals four.", q, label(idx, q), "technical_dive", "factual"),
            row("The value equals four.", q, label(idx, q, 1), "takeaways", "factual")]
    inv = build(idx, rows)
    assert not inventory_critical_failures(inv)
    assert len(inv["claims"]) == 1 and len(inv["claims"][0]["occurrences"]) == 2
    bad = build(idx, [rows[0], {**rows[1], "anchor_block_id": label(idx, q)}])
    assert inventory_critical_failures(bad)[0]["anchor_validity"] == ANCHOR_CONFLICT


def response(content, finish="stop"):
    r = fake_response(content)
    r.choices[0].finish_reason = finish
    return r


def graph_case(monkeypatch, base_state, tmp_path, *, reflection_finish="stop", corrupt=False, repair=False):
    import agent.graph as graph_mod
    fixture, observations = state_for()
    draft = fixture["draft_markdown"]
    idx = DocumentIndex(draft)
    source = fixture["claim_inventory"]["claims"]
    rows = [row(c["claim_text"], c["anchor_quote"], label(idx, c["anchor_quote"]),
                c["section"], c["claim_type"]) for c in source]
    if corrupt or repair:
        rows[0]["anchor_block_id"] = "forged"
    payload = {"observations": [{"claim_id": r["claim_id"], "full_entailment": r["full_entailment"],
        "support_quotes": [{"evidence_id": s["evidence_id"], "quote": s["text"]} for s in r["support_spans"]],
        "blockers": []} for r in observations]}
    responses = [response(grouped(draft, rows))]
    if corrupt or repair:
        # Bounded recovery returns the same misleading label; fail before Call B.
        responses += [response(json.dumps([{"row_id": 0, "claim_id": source[0]["claim_id"],
                       "anchor_quote": source[0]["anchor_quote"], "anchor_block_id": (label(idx, source[0]["anchor_quote"]) if repair else "forged")}]))]
    if not corrupt:
        responses += [response(json.dumps(payload)), response('{"score":8,"notes":"Specific review."}', reflection_finish)]
    client = FakeLLMClient(responses=responses)
    monkeypatch.setattr(nodes, "_get_client", lambda: client)
    monkeypatch.setenv("ANCHOR_JOURNAL_PATH", str(tmp_path / "anchor.sqlite"))
    monkeypatch.setenv("HITL_MODE", "api")
    monkeypatch.setenv("HITL_AUTO_APPROVE", "0")
    monkeypatch.setenv("GIT_PUSH_ENABLED", "false")
    monkeypatch.setattr(graph_mod, "retrieve_node", lambda _: {"web_sources": fixture["web_sources"], "kb_results": []})
    monkeypatch.setattr(graph_mod, "draft_node", lambda _: {"draft_sections": fixture["draft_sections"],
                        "draft_markdown": draft, "draft_status": "valid"})
    git = Mock(return_value={"git_status": "dry_run"})
    monkeypatch.setattr(graph_mod, "git_node", git)
    graph = graph_mod.build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "indexed-graph"}}
    state = {**base_state, "evidence_contract": evidence_v2.V2, "run_id": "indexed-graph",
             "topic": fixture["topic"], "brief_requirements": [], "iterations": 0}
    return graph, config, state, client, git


@pytest.mark.parametrize("repair", [False, True])
def test_production_graph_both_approval_boundaries(monkeypatch, base_state, tmp_path, repair):
    graph, cfg, state, client, git = graph_case(monkeypatch, base_state, tmp_path, repair=repair)
    result = graph.invoke(state, cfg)
    assert result["__interrupt__"][0].value["type"] == "hitl_review"
    current = graph.get_state(cfg).values
    assert workflow.gate1_eligible(current) and client.calls == 3 + repair and not git.called
    assert current["claim_inventory"]["anchor_index_version"] == "document-anchor-v1"
    forged = copy.deepcopy(current)
    forged["claim_inventory"]["claims"][0]["occurrences"][0]["block_id"] = "forged"
    assert not workflow.gate1_eligible(forged)
    stripped = copy.deepcopy(current)
    stripped["release_identity"] = {"anchor_index_version": "document-anchor-v1"}
    stripped["claim_inventory"].pop("anchor_index_version")
    assert not workflow.gate1_eligible(stripped)
    with reviewer_context("offline-reviewer", state["run_id"], review_id="fixture-gate1"):
        result = graph.invoke(Command(resume={"action": "approve", "review_id": "fixture-gate1",
                                             "signoff": supported_signoff(current)}), cfg)
    assert result["__interrupt__"][0].value["type"] == "hitl_html_review"
    assert result["hitl_status"] == "approved" and not git.called
    with reviewer_context("offline-reviewer", state["run_id"], review_id="fixture-gate2"):
        result = graph.invoke(Command(resume={"action": "approve"}), cfg)
    assert result["html_review_status"] == "approved"
    assert git.call_count == 1 and client.calls == 3 + repair


@pytest.mark.parametrize("corrupt,finish,calls", [(True, "stop", 2), (False, "length", 3)])
def test_production_graph_anchor_and_reflection_fail_closed(monkeypatch, base_state, tmp_path, corrupt, finish, calls):
    graph, cfg, state, client, git = graph_case(monkeypatch, base_state, tmp_path, reflection_finish=finish, corrupt=corrupt)
    result = graph.invoke(state, cfg)
    assert result["terminal_status"] == "execution_failed" and "__interrupt__" not in result
    assert client.calls == calls and not git.called
    assert not workflow.gate1_eligible(result)


def test_isolated_anchor_only_stops_before_call_b(monkeypatch):
    state, _ = state_for()
    idx = DocumentIndex(state["draft_markdown"])
    rows = [row(c["claim_text"], c["anchor_quote"], label(idx, c["anchor_quote"]),
                c["section"], c["claim_type"]) for c in state["claim_inventory"]["claims"]]
    state.update(card_id="FIX", series_context="", total_tokens=0, total_cost_usd=0.0)
    client = FakeLLMClient(responses=[response(grouped(state["draft_markdown"], rows))])
    monkeypatch.setattr(nodes, "_get_client", lambda: client)
    result = nodes.verify_node(state, anchor_only=True)
    assert client.calls == 1 and result["anchor_qualification_status"] == "resolved"
    assert result["verification_status"] == "not_started" and not result["grounding_report"]
    assert not workflow.gate1_eligible({**state, **result})
