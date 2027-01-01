"""Grouped V2 Call A controls, all transports mocked and no code executed."""
import copy
import json

import pytest

from agent import anchor_recovery, call_a, call_b_journal, evidence_v2, nodes
from agent.anchor_index import DocumentIndex
from agent.claim_inventory import build_claim_inventory
from agent.extraction_coverage import CoverageDirectory, CoverageError, VERSION
from scripts.qualify_call_a_coverage import evaluate
from tests.conftest import FakeLLMClient, fake_response


DRAFT = """# Demo

A discontinuity prevents differentiability, which makes fitting more difficult but can reduce sensitivity.

The value is 2.5. Formula: $x^2+1$. `obj.call()` is literal.

- A nested fact.
  - Another fact.

| A | B |
| -- | -- |
| 1 | 2 |

## Example 1

```python
z = pkg.array([1.5, -2.0])
fit(z)
```

## Example 2

```python
z = pkg.array([1.5, -2.0])
show(z)
```
"""


def directory(draft=DRAFT):
    return CoverageDirectory(DocumentIndex(draft))


def row(text, quote, unit, kind="code", material=True):
    return {"claim_text": text, "anchor_quote": quote, "anchor_block_id": unit.block_id,
            "claim_type": kind, "material": material, "specificity": "substantive", "requires_citation": True}


def payload(d, mapping):
    return {"contract": VERSION, "groups": [{"unit_id": u.id, "rows": mapping.get(u.id, [])} for u in d.units]}


def good(d):
    required=[u for u in d.units if u.required]
    assert len(required)==2
    quote=d.index.draft[required[0].start:required[0].end]
    return {u.id:[row(f"The {ordinal} code example assigns the literal array [1.5, -2.0] to z.",quote,u)]
            for u,ordinal in zip(required,("first","second"))}


def test_units_draft_bound_and_source_preserving():
    d=directory(); again=directory(); edited=directory(DRAFT+"\n")
    assert d.serialized==again.serialized and d.sha256==again.sha256
    assert set(d.by_id).isdisjoint(edited.by_id)
    assert any("which makes" in d.index.draft[u.start:u.end] for u in d.units)
    # Every non-whitespace source character in an indexed block is represented.
    covered={i for u in d.units for i in range(u.start,u.end)}
    assert all(i in covered or DRAFT[i].isspace() for b in d.index.blocks for i in range(b.start,b.end))
    assert len(covered)==sum(u.end-u.start for u in d.units)
    assert len([u for u in d.units if u.required])==2


@pytest.mark.parametrize("draft", ["A prose-only article. It works.", "# Math\n\n$$a^2+b^2=c^2$$\n",
    "- café 🧪\n  - 1.25 is positive.\n", "```javascript\nconst a = 1;\n```\n",
    "```python\nif ready:\n    z = [[1.0], [2.0]]\n    print(z)\n```\n",
    "```python\n# unsupported Unicode\nx = 'λ'\n```\n"])
def test_varied_source_shapes(draft):
    d=directory(draft)
    assert d.units and all(draft[u.start:u.end].strip() for u in d.units)
    assert not any(u.required for u in d.units)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "unknown", "version", "flat", "empty", "wrong_group", "missing_block"])
def test_roster_and_scope_fail_closed(defect):
    d=directory(); m=good(d); p=payload(d,m); groups=p["groups"]
    required=[g for g in groups if g["rows"]]
    if defect=="missing": groups.pop()
    elif defect=="duplicate": groups[-1]=copy.deepcopy(groups[0])
    elif defect=="unknown": groups[-1]["unit_id"]="u-forged"
    elif defect=="version": p["contract"]="old"
    elif defect=="flat": p=[r for rs in m.values() for r in rs]
    elif defect=="empty": required[-1]["rows"]=[]
    elif defect=="wrong_group": required[0]["rows"],required[1]["rows"]=required[1]["rows"],required[0]["rows"]
    elif defect=="missing_block": del required[0]["rows"][0]["anchor_block_id"]
    with pytest.raises(CoverageError): d.parse(p)


@pytest.mark.parametrize("defect",["neighbor", "broad", "wrong_example", "wrong_values", "context_only_values", "negated"])
def test_required_occurrence_cannot_be_satisfied_by_substitution(defect):
    d=directory(); m=good(d); key=list(m)[-1]; u=d.by_id[key]; r=m[key][0]
    if defect=="neighbor": r.update(claim_text="The second code example shows z.", anchor_quote="show(z)")
    elif defect=="broad":
        b=d.index.labels[u.block_id]; r["anchor_quote"]=DRAFT[b.start:b.end].strip()
    elif defect=="wrong_example": r["claim_text"]=r["claim_text"].replace("second","first")
    elif defect=="wrong_values": r["claim_text"]=r["claim_text"].replace("-2.0","3.0")
    elif defect=="context_only_values": r.update(claim_text="The second code example shows z, with array [1.5, -2.0].", anchor_quote="z = pkg.array([1.5, -2.0])\nshow(z)")
    elif defect=="negated": r["claim_text"]="The second code example never assigns the literal array [1.5, -2.0] to z."
    with pytest.raises(CoverageError): d.parse(payload(d,m))


def test_rephrasing_exact_context_and_semantic_completeness_stay_separate():
    d=directory(); m=good(d); key=list(m)[-1]; m[key][0]["claim_text"]="The second code example sets z to the array [1.5, -2.0]."
    m[key][0]["anchor_quote"]+="\nshow(z)"  # valid minimal identifying context
    rows,ids=d.parse(payload(d,m)); assert d.validate_bindings(rows,ids)["structural_status"]=="passed"
    causal=next(u for u in d.units if DRAFT[u.start:u.end].startswith("which makes"))
    obligation={"id":"cause","alternatives":[[{"texts":["Non-differentiability makes fitting more difficult."],"span":[causal.start,causal.end],"block":causal.block_id,"type":"factual","material":True}]]}
    def inv(rows):return build_claim_inventory(run_id="test",iteration=1,draft_markdown=DRAFT,raw_claims=rows,schema_version=2,anchor_index=d.index)
    assert evaluate(inv(rows),d,[obligation])=={"cause":False}
    # Same full sentence anchor may support independently atomic claims.
    m[causal.id]=[row("Non-differentiability makes fitting more difficult.", DRAFT[7:DRAFT.index("\n\nThe value")].strip(),causal,"factual")]
    rows,ids=d.parse(payload(d,m)); assert evaluate(inv(rows),d,[obligation])=={"cause":True}
    m[causal.id][0]["material"]=False
    rows,ids=d.parse(payload(d,m)); assert evaluate(inv(rows),d,[obligation])=={"cause":False}
    assert nodes.CLAIM_COMPLETENESS=="unknown"


def test_recovery_cannot_move_original_unit():
    d=directory(); m=good(d)
    prose=[u for u in d.units if u.kind=="prose"]
    u=prose[0]; r=row("A source claim.","not found",u,"factual"); r["anchor_block_id"]=u.block_id
    m[u.id]=[r]; rows,ids=d.parse(payload(d,m))
    i=ids.index(u.id); other=next(v for v in prose if v.block_id!=u.block_id)
    rows[i].update(anchor_quote=DRAFT[other.start:other.end], anchor_block_id=other.block_id)
    with pytest.raises(CoverageError,match="coverage_wrong_unit_binding"):d.validate_bindings(rows,ids)


def test_structural_failure_is_accounted_without_recovery_or_call_b(monkeypatch, tmp_path):
    monkeypatch.setenv("ANCHOR_JOURNAL_PATH", str(tmp_path / "anchor.sqlite"))
    d=directory(); m=good(d); m[list(m)[-1]]=[]
    response=fake_response(json.dumps(payload(d,m))); response.choices[0].finish_reason="stop"
    client=FakeLLMClient(responses=[response]); monkeypatch.setattr(nodes,"_get_client",lambda:client)
    state={"run_id":"coverage-failure","iterations":1,"topic":"Demo","card_id":"FIX","draft_markdown":DRAFT,
           "draft_sections":{},"web_sources":[],"kb_results":[],"total_tokens":0,"total_cost_usd":0.0,"evidence_contract":evidence_v2.V2}
    result=nodes.verify_node(state)
    assert result["terminal_status"]=="execution_failed" and "coverage_failed" in result["terminal_message"]
    assert result["total_tokens"]==100 and client.calls==1 and result["provider_usage_status"]=="known"
    assert anchor_recovery.lookup(state["run_id"]) is None
    assert call_b_journal.lookup(state["run_id"],"initial",nodes._verify_request_id(state)) is None
    assert call_a.lookup(state["run_id"],nodes._verify_request_id(state))[0]["outcome"]=="coverage_failed"


def test_historical_flat_requires_explicit_adapter():
    with pytest.raises(ValueError,match="call_a_response_contract"):
        call_a.extract(state={},verify_key="x",draft="x",messages=[],model="x",transport=None,account=None)


def test_recovered_anchor_cannot_cross_unit_in_production(monkeypatch, tmp_path):
    monkeypatch.setenv("ANCHOR_JOURNAL_PATH", str(tmp_path / "anchor.sqlite"))
    draft="First context. x = f(2). Second unique context. x = f(2)."
    d=directory(draft); quote="x = f(2)"; first=next(u for u in d.units if quote in draft[u.start:u.end])
    r=row("Second unique context.",quote,first,"factual")
    response=fake_response(json.dumps(payload(d,{first.id:[r]}))); response.choices[0].finish_reason="stop"
    from agent.claim_inventory import compute_claim_id
    fix=fake_response(json.dumps([{"row_id":0,"claim_id":compute_claim_id(r["claim_text"]),
        "anchor_quote":"Second unique context. x = f(2)","anchor_block_id":first.block_id}]))
    fix.choices[0].finish_reason="stop"
    client=FakeLLMClient(responses=[response,fix]); monkeypatch.setattr(nodes,"_get_client",lambda:client)
    state={"run_id":"coverage-repair","iterations":1,"topic":"Demo","card_id":"FIX","draft_markdown":draft,
           "draft_sections":{},"web_sources":[],"kb_results":[],"total_tokens":0,"total_cost_usd":0.0,"evidence_contract":evidence_v2.V2}
    result=nodes.verify_node(state)
    assert result["terminal_status"]=="execution_failed" and "structural coverage" in result["terminal_message"]
    assert client.calls==2 and result["total_tokens"]==200
    assert anchor_recovery.lookup(state["run_id"])["outcome"]=="coverage_failed"
    assert call_b_journal.lookup(state["run_id"],"initial",nodes._verify_request_id(state)) is None


def test_same_literal_twice_in_one_block_needs_distinct_context():
    draft="## Example 1\n\n```python\nz = [1.0]\nf(z)\nz = [1.0]\n```\n\n## Example 2\n\n```python\nz = [1.0]\n```\n"
    d=directory(draft); required=[u for u in d.units if u.required]; assert len(required)==3
    assert not d._required_span(required[0],(required[0].start,required[1].end))
