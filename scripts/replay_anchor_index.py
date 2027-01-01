"""Read-only incident replay or explicitly authorized isolated Call-A qualification.

The saved canonical inventories are projections, not original provider rows.
No paid call unless --execute-paid is supplied. Never dispatch Call B.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import anchor_index, evidence_v2, nodes
from agent.claim_inventory import (ANCHOR_UNRESOLVED, ClaimExtractorRow,
                                   build_claim_inventory, inventory_critical_failures)
from agent.release_identity import current_identity
from agent.runtime_guardrails import require_safe_output
from scripts.replay_call_a_exhaustion import reconstruct
from scripts.replay_call_b_incident import write_private_result


def replay(saved, draft, reviewed):
    inventory = saved["inventory"]
    index = anchor_index.DocumentIndex(draft)
    if inventory["schema_version"] != 2 or inventory["draft_sha256"] != index.sha256:
        raise ValueError("saved_inventory_identity")
    rows = []
    expected = {}
    reviewed = {x["claim_id"]: x for x in reviewed}
    used = set()
    for claim in inventory["claims"]:
        row = {k: claim[k] for k in ClaimExtractorRow.model_fields if k in claim}
        occurrences = claim["occurrences"]
        for o in occurrences:
            if not evidence_v2.occurrence_valid(draft, o):
                raise ValueError("saved_occurrence_identity")
        if claim["anchor_validity"] in ANCHOR_UNRESOLVED:
            status, spans = index.resolve(row)
            if status in ANCHOR_UNRESOLVED:
                raise ValueError("unresolved_incident_projection")
            chosen = [o for o in occurrences if (o["start"], o["end"]) in spans]
            # Independently reviewed cross-section repetitions are retained
            # explicitly, not inferred equivalent from a repeated substring.
            if claim["claim_id"] in reviewed:
                entry = reviewed[claim["claim_id"]]
                if (entry["draft_sha256"] != index.sha256 or entry["claim_text"] != claim["claim_text"]
                        or entry["occurrences"] != [[o["start"], o["end"]] for o in occurrences]):
                    raise ValueError("reviewed_repetition_identity")
                chosen = occurrences
                used.add(claim["claim_id"])
        else:
            chosen = occurrences
        if not chosen:
            raise ValueError("saved_occurrence_missing")
        expected[claim["claim_id"]] = [(o["start"], o["end"]) for o in chosen]
        for o in chosen:
            b = index.origin(o["start"], o["end"])
            if b is None:
                raise ValueError("saved_occurrence_unmapped")
            rows.append({**row, "anchor_quote": o["quote"], "section": o["section"], "anchor_block_id": b.label})
    if used != set(reviewed):
        raise ValueError("unused_reviewed_repetition")
    rebound = build_claim_inventory(run_id=inventory["run_id"], iteration=inventory["iteration"],
        draft_markdown=draft, raw_claims=rows, brief_requirements=inventory["brief_requirements"],
        schema_version=2, anchor_index=index)
    identity_fields = ("claim_id", "claim_text", "claim_type", "material", "materiality_reason_code",
        "materiality_rationale", "materiality_override", "requires_citation", "satisfies_req_ids", "specificity", "call_b_eligible")
    if (len(rebound["claims"]) != len(inventory["claims"]) or inventory_critical_failures(rebound)
            or rebound["satisfied_req_ids"] != inventory["satisfied_req_ids"]):
        raise ValueError("rebound_roster_failed")
    for old, new in zip(inventory["claims"], rebound["claims"]):
        if any(old[k] != new[k] for k in identity_fields):
            raise ValueError("rebound_claim_identity")
        if [(x["start"], x["end"]) for x in new["occurrences"]] != expected[old["claim_id"]]:
            raise ValueError("rebound_occurrence_identity")
    return rebound


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-json", required=True, type=Path)
    p.add_argument("--checkpoints", required=True, type=Path)
    p.add_argument("--iteration", required=True, type=int)
    p.add_argument("--saved-inventory", required=True, type=Path)
    p.add_argument("--reviewed-repetitions", type=Path, help="Private explicit prior manual repetition decisions.")
    p.add_argument("--result-json", type=Path)
    p.add_argument("--execute-paid", action="store_true")
    args = p.parse_args()
    state, draft, _, _ = reconstruct(args.run_json, args.checkpoints, args.iteration)
    saved = json.loads(args.saved_inventory.read_text())
    if saved["inventory"]["iteration"] != args.iteration or saved["inventory"]["run_id"] != state["run_id"]:
        raise ValueError("saved_run_mismatch")
    reviewed = json.loads(args.reviewed_repetitions.read_text()) if args.reviewed_repetitions else []
    require_safe_output("saved_anchor_replay", saved, reviewed)
    rebound = replay(saved, draft, reviewed)
    summary = {"mode": "offline", "draft_sha256": rebound["draft_sha256"],
               "counts": rebound["counts"], "prior_unresolved": len(inventory_critical_failures(saved["inventory"])),
               "reviewed_repetitions": len(reviewed), "usage": "zero_provider"}
    print(json.dumps(summary, sort_keys=True))
    if not args.execute_paid:
        if args.result_json:
            write_private_result(args.result_json, {"summary": summary, "inventory": rebound})
        return 0
    if (args.result_json is None or os.environ.get("CONTENT_EVIDENCE_CONTRACT") != evidence_v2.V2
            or os.environ.get("PUBLISH_TARGET", "") or os.environ.get("GIT_PUSH_ENABLED", "").lower() != "false"
            or os.environ.get("LANGSMITH_TRACING", "").lower() not in ("0", "false")):
        raise ValueError("invalid_paid_replay_config")
    state["release_identity"] = current_identity(evidence_v2.V2)
    paths = {name: args.result_json.with_suffix(args.result_json.suffix + suffix)
             for name, suffix in [("CALL_A_JOURNAL_PATH", ".call-a.sqlite"),
                                  ("ANCHOR_JOURNAL_PATH", ".anchor.sqlite"),
                                  ("CALL_B_JOURNAL_PATH", ".call-b.sqlite")]}
    if any(p.exists() for p in paths.values()):
        raise ValueError("replay_journal_exists")
    write_private_result(args.result_json, {"status": "reserved", "iteration": args.iteration})
    for name, path in paths.items():
        os.environ[name] = str(path)
    result = nodes.verify_node(state, anchor_only=True)
    current = result.get("claim_inventory") or {}
    old_ids = {c["claim_id"] for c in rebound["claims"]}
    new_ids = {c["claim_id"] for c in current.get("claims", [])}
    terminal = {"mode": "paid_anchor_only", "outcome": result.get("anchor_qualification_status"),
                "terminal_message": result.get("terminal_message"), "counts": current.get("counts"),
                "new_tokens": result.get("total_tokens", 0) - state.get("total_tokens", 0),
                "new_cost_usd": result.get("total_cost_usd", 0) - state.get("total_cost_usd", 0),
                "removed_ids": sorted(old_ids-new_ids), "added_ids": sorted(new_ids-old_ids)}
    write_private_result(args.result_json.with_suffix(args.result_json.suffix + ".result.json"),
                         {"summary": terminal, "inventory": current, "trace": result.get("semantic_trace")})
    print(json.dumps(terminal, sort_keys=True))
    # Changed coverage requires human audit. Never present anchor-only as E2E.
    return int(result.get("anchor_qualification_status") != "resolved" or old_ids != new_ids)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"success": False, "error_class": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1)
