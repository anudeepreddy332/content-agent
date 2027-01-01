"""Offline-only coverage controls and admission preflight for private artifacts.

Reviewed alternatives are finite, case-specific and supplied privately. A pass
is not general semantic completeness. No provider transport is constructed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import anchor_index, call_a, evidence_v2, extraction_coverage, nodes
from agent.claim_inventory import (ANCHOR_BOUND, ANCHOR_BOUND_MULTIPLE, ClaimExtractorRow,
                                   build_claim_inventory, canonical_claim_text)
from scripts.replay_call_a_exhaustion import reconstruct
from config import COST_GATE_USD


def read(path):
    return json.loads(path.read_text())


def projection(inventory, directory):
    """Canonical saved projection, not original provider rows."""
    rows = []
    for c in inventory["claims"]:
        for o in c["occurrences"]:
            row = {k: c[k] for k in ClaimExtractorRow.model_fields if k in c}
            row.update(anchor_quote=o["quote"], anchor_block_id=o["block_id"], section=o["section"])
            rows.append(row)
    return rows


def group_projection(rows, directory):
    """Test-only mapping from already-resolved anchors to overlapping units."""
    groups = {u.id: [] for u in directory.units}
    for row in rows:
        status, spans = directory.index.resolve(row)
        if status not in (ANCHOR_BOUND, ANCHOR_BOUND_MULTIPLE) or len(spans) != 1:
            raise ValueError("fixture_projection_unresolved")
        a, b = spans[0]
        candidates = [u for u in directory.units if directory._intersects(u, (a, b))]
        u = max(candidates, key=lambda u: (u.required and row["claim_type"] == "code"
                    and extraction_coverage._assignment_witness(row["claim_text"], u), min(u.end,b)-max(u.start,a)))
        groups[u.id].append(row)
    return {"contract": extraction_coverage.VERSION, "groups": [{"unit_id": k, "rows": v} for k,v in groups.items()]}


def evaluate(inventory, directory, obligations):
    """Finite independently reviewable oracle; match complete alternative sets.

    All parts require independently valid binding, exact source-span inclusion,
    materiality (where specified) and type. Never match quotations/rationales
    as propositions or claim IDs as semantic equivalence.
    """
    if inventory["draft_sha256"] != directory.index.sha256:
        raise ValueError("fixture_draft_identity")
    def part_matches(part):
        allowed = {canonical_claim_text(t) for t in part["texts"]}
        start, end = part["span"]
        for c in inventory["claims"]:
            if (canonical_claim_text(c["claim_text"]) not in allowed or c["claim_type"] != part["type"]
                    or ("material" in part and c["material"] is not part["material"])
                    or c["anchor_validity"] not in (ANCHOR_BOUND, ANCHOR_BOUND_MULTIPLE)):
                continue
            for o in c["occurrences"]:
                block = directory.index.labels.get(o.get("block_id"))
                if (block and block.label == part["block"] and o["start"] <= start < end <= o["end"]
                        and directory.index.draft[o["start"]:o["end"]] == o["quote"]
                        and directory.index.occurrence(o["start"], o["end"]) == o):
                    return True
        return False
    return {o["id"]: any(all(part_matches(p) for p in alternative) for alternative in o["alternatives"])
            for o in obligations}


def check_structure(rows, directory):
    try:
        parsed, assignments = directory.parse(group_projection(rows, directory))
        directory.validate_bindings(parsed, assignments)
        return "passed"
    except extraction_coverage.CoverageError as exc:
        return str(exc)


def run_controls(q1, draft, specification):
    directory = extraction_coverage.CoverageDirectory(anchor_index.DocumentIndex(draft))
    inv = q1["inventory"]
    base = projection(inv, directory)
    obligations = specification["obligations"]
    result = {"actual_q1": {"semantic": evaluate(inv, directory, obligations),
                             "structural": check_structure(base, directory)}}
    for test in specification["cases"]:
        rows = [r for r in base if r["claim_text"] not in test.get("remove", [])] + test.get("add", [])
        inventory = build_claim_inventory(run_id=inv["run_id"], iteration=inv["iteration"], draft_markdown=draft,
            raw_claims=rows, schema_version=2, anchor_index=directory.index, brief_requirements=inv["brief_requirements"])
        semantic = evaluate(inventory, directory, obligations)
        structural = check_structure(rows, directory)
        result[test["id"]] = {"semantic": semantic, "structural": structural}
        if semantic != test["expected_semantic"] or (structural == "passed") != test["expected_structural"]:
            raise ValueError("control_expectation_failed:" + test["id"])
    if any(result["actual_q1"]["semantic"].values()) or result["actual_q1"]["structural"] == "passed":
        raise ValueError("negative_fixture_not_rejected")
    return result


def preflight(audit, iteration):
    run = audit / "original-incident/runs/afbd05d6-43ad-4e66-9419-88b1137be313.json"
    state, draft, historical, diagnostic = reconstruct(run, audit / "original-incident/checkpoints.sqlite", iteration)
    index = anchor_index.DocumentIndex(draft)
    directory = extraction_coverage.CoverageDirectory(index)
    old_messages = [{"role":"system", "content":historical[0]["content"] + anchor_index.PROMPT},
                    {"role":"user", "content": index.user_message(historical[1]["content"])}]
    messages = [{"role":"system", "content":old_messages[0]["content"] + nodes.CALL_A_COVERAGE_SYSTEM},
                {"role":"user", "content":directory.user_message(old_messages[1]["content"])}]
    saved = read(audit / f"indexed-rebound-i{iteration}.json")["inventory"]
    if saved["draft_sha256"] != index.sha256:
        raise ValueError("historical_draft_identity")
    rows = projection(saved, directory)
    flat = extraction_coverage.compact(rows)
    grouped = extraction_coverage.compact(group_projection(rows, directory))
    import tiktoken
    encoder = tiktoken.get_encoding("cl100k_base")  # local tokenizer proxy, not provider exact
    response_overhead = len(encoder.encode(grouped)) - len(encoder.encode(flat))
    initial = call_a.output_budget(draft)
    recovery = call_a.recovery_budget(initial)
    prior = state["total_cost_usd"]
    first = call_a.projected_cost(messages, initial)
    retry = call_a.projected_cost(messages, recovery)
    historical_saved = read(audit / f"saved-replays/call-a-incident3-i{iteration}.json.result.json")
    attempts = historical_saved.get("summary", {}).get("attempts") or historical_saved.get("attempts", [])
    measured = next((a["completion_tokens"] for a in reversed(attempts) if a.get("outcome") == "completed"), None)
    estimated_completion = measured + response_overhead if measured is not None else len(encoder.encode(grouped))
    result = {"iteration": iteration, "draft_sha256": index.sha256, "units": len(directory.units),
        "required_units": sum(u.required for u in directory.units), "directory_sha256": directory.sha256,
        "directory_bytes": len(directory.serialized.encode()),
        "added_request_bytes": sum(len(m["content"].encode()) for m in messages)-sum(len(m["content"].encode()) for m in old_messages),
        "input_token_proxy_delta": sum(len(encoder.encode(m["content"])) for m in messages)-sum(len(encoder.encode(m["content"])) for m in old_messages),
        "grouped_response_bytes": len(grouped.encode()), "flat_response_bytes": len(flat.encode()),
        "response_token_proxy_delta": response_overhead, "historical_completion_tokens": measured,
        "estimated_completion_tokens": estimated_completion, "prior_cost": prior,
        "initial_budget": initial, "recovery_budget": recovery, "initial_projected_cost": first,
        "recovery_projected_cost": retry, "both_plus_prior": prior+first+retry,
        "admission_pass": prior+first+retry < COST_GATE_USD and estimated_completion <= initial}
    return draft, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-dir", type=Path, required=True)
    p.add_argument("--q1-result", type=Path, required=True)
    p.add_argument("--review-controls", type=Path, required=True)
    args = p.parse_args()
    if hashlib.sha256(args.q1_result.read_bytes()).hexdigest() != "099e9c658f4f87cfa2d08f2358247d8f38f62a17df38c4479446d24b754c52b4":
        raise ValueError("q1_fixture_identity")
    _, one = preflight(args.audit_dir, 1)
    draft, two = preflight(args.audit_dir, 2)
    controls = run_controls(read(args.q1_result), draft, read(args.review_controls))
    print(json.dumps({"mode":"offline_zero_provider", "preflight":[one,two], "controls":controls}, indent=2))
    return int(not (one["admission_pass"] and two["admission_pass"]))


if __name__ == "__main__":
    raise SystemExit(main())
