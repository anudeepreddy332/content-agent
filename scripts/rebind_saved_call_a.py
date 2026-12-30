"""Offline rebind of a private, one-row-per-claim V2 Call A result.

No provider transport, no checkpoint mutation, no raw-response reconstruction
claim. The prior runner retained the validated inventory, not provider JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.claim_inventory import (
    ANCHOR_AMBIGUOUS, ClaimExtractorRow, bind_anchor_occurrences,
    build_claim_inventory, compute_claim_id, inventory_counts,
    inventory_critical_failures,
)
from agent.runtime_guardrails import require_safe_output
from agent.semantic_analyzer.status_engine import sha256_utf8
from scripts.replay_call_a_incident import reconstruct
from scripts.replay_call_b_incident import write_private_result


def rebind_saved(result, original, draft):
    require_safe_output("saved_call_a_rebind", result, draft)
    before = result["inventory"]
    claims = before["claims"]
    # Only this precisely recoverable artifact shape: no merged extractor rows,
    # no materiality override, no missing quote or uncertain row provenance.
    if (result["finish_reason"] != "stop" or before["schema_version"] != 2
            or before["draft_sha256"] != sha256_utf8(draft)
            or before["draft_sha256"] != original["draft_sha256"]
            or before["run_id"] != original["run_id"]
            or before["iteration"] != original["iteration"]
            or before["brief_requirements"] != original["brief_requirements"]
            or result["raw_row_count"] != len(claims)
            or len({c["claim_id"] for c in claims}) != len(claims)
            or before["counts"] != inventory_counts(claims)):
        raise ValueError("saved_inventory_identity_mismatch")
    rows = []
    for claim in claims:
        quote = claim["anchor_quote"]
        occurrences = claim["occurrences"]
        expected = bind_anchor_occurrences(draft, quote)
        if (claim["claim_id"] != compute_claim_id(claim["claim_text"])
                or claim.get("materiality_override") is not None
                or not occurrences
                or [(o["start"], o["end"]) for o in occurrences] != expected
                or any(o["quote"] != quote or o["sha256"] != sha256_utf8(quote)
                       or draft[o["start"]:o["end"]] != quote for o in occurrences)):
            raise ValueError("saved_occurrence_identity_mismatch")
        rows.append(ClaimExtractorRow.model_validate(
            {k: claim[k] for k in ClaimExtractorRow.model_fields if k in claim}
        ).model_dump())
    after = build_claim_inventory(
        run_id=before["run_id"], iteration=before["iteration"],
        draft_markdown=draft, raw_claims=rows,
        brief_requirements=before["brief_requirements"], schema_version=2,
    )
    if {k: v for k, v in before.items() if k not in ("claims", "counts")} != {
            k: v for k, v in after.items() if k not in ("claims", "counts")}:
        raise ValueError("rebound_inventory_metadata_changed")
    changes = []
    for old, new in zip(claims, after["claims"], strict=True):
        if {k: v for k, v in old.items() if k not in ("occurrences", "anchor_validity")} != {
                k: v for k, v in new.items() if k not in ("occurrences", "anchor_validity")}:
            raise ValueError("rebound_claim_metadata_changed")
        if old == new:
            continue
        if (old["anchor_validity"] != ANCHOR_AMBIGUOUS or new["anchor_validity"] != "bound"
                or len(new["occurrences"]) != 1 or new["occurrences"][0] not in old["occurrences"]):
            raise ValueError("unexpected_anchor_change")
        changes.append({"claim_id": old["claim_id"],
                        "before": [[o["start"], o["end"]] for o in old["occurrences"]],
                        "after": [[o["start"], o["end"]] for o in new["occurrences"]]})
    require_safe_output("rebound_inventory", after)
    return after, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-json", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--saved-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New private rebind artifact (never overwrite)")
    args = parser.parse_args()
    try:
        original, draft, _, _ = reconstruct(args.run_json, args.checkpoints, args.iteration)
        saved = json.loads(args.saved_result.read_text())
        after, changes = rebind_saved(saved, original, draft)
        remaining = [c["claim_id"] for c in inventory_critical_failures(after)]
        summary = {"mode": "offline_saved_inventory_rebind", "run_id": after["run_id"],
                   "draft_sha256": after["draft_sha256"], "counts_before": saved["inventory"]["counts"],
                   "counts_after": after["counts"], "unchanged_claim_metadata": True,
                   "changed_anchors": changes, "unresolved_ids": remaining,
                   "provider_requests": 0}
        print(json.dumps(summary, sort_keys=True))
        if args.output:
            write_private_result(args.output, {"summary": summary, "inventory": after})
        return int(bool(remaining))
    except Exception as exc:
        print(json.dumps({"success": False, "error_class": type(exc).__name__}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
