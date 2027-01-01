"""Read-only incident Call A replay. Default is offline; paid mode is opt-in.

Never resumes the application or changes original artifacts. A successful
transport/binding is NOT a semantic quality or publication approval.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.sqlite import SqliteSaver
from agent.claim_inventory import build_claim_inventory, inventory_critical_failures, parse_claim_inventory_rows
from agent.runtime_guardrails import require_safe_output, require_safe_provider_response, require_safe_run_input
from agent.semantic_analyzer.status_engine import sha256_utf8
from scripts.replay_call_b_incident import _copy_sqlite, write_private_result
from config import DEEPSEEK_MODEL


def reconstruct(run_path, checkpoint_path, iteration):
    run = json.loads(run_path.read_text())
    run_id = run["run_id"]
    slot, = [s for s in run["semantic_trace_v1"]["iterations"] if s["iteration"] == iteration]
    draft = slot["draft"]["draft_markdown"]
    original = slot["claim_inventory"]
    verifier = slot["verifier_input"]
    raw = slot["verifier_raw"]
    diagnostic, = [d for d in slot["output_diagnostics"] if d["stage"] == "claim_inventory"]
    if (diagnostic["response"]["finish_reason"] != "stop"
            or sha256_utf8(draft) != original["draft_sha256"]
            or sha256_utf8(draft) != verifier["draft_sha256"]
            or sha256_utf8(verifier["user_message"]) != verifier["user_message_sha256"]
            or sha256_utf8(raw["raw_response"]) != raw["raw_sha256"]):
        raise ValueError("incident identity or finish reason mismatch")
    rows = parse_claim_inventory_rows(raw["raw_response"])
    rebuilt = build_claim_inventory(run_id=run_id, iteration=iteration, draft_markdown=draft,
                                    raw_claims=rows, brief_requirements=original["brief_requirements"])
    if rebuilt != original:
        raise ValueError("replayed inventory differs from original")
    with tempfile.TemporaryDirectory(prefix="call-a-replay-") as scratch:
        cp = Path(scratch) / "checkpoint.sqlite"
        _copy_sqlite(checkpoint_path, cp)
        with sqlite3.connect(cp) as db:
            for checkpoint in SqliteSaver(db).list({"configurable": {"thread_id": run_id}}):
                state = checkpoint.checkpoint.get("channel_values", {})
                if (state.get("iterations") == iteration and state.get("draft_markdown") == draft
                        and state.get("claim_inventory") == original):
                    require_safe_run_input(state)
                    require_safe_output("verification_state", draft, state.get("draft_sections"))
                    require_safe_output("provider_request", verifier["user_message"])
                    return original, draft, verifier["user_message"], diagnostic
    raise ValueError("no exact matching checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-json", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--result-json", type=Path, help="Private, new local audit artifact (paid only)")
    parser.add_argument("--v2", action="store_true", help="Use reviewed V2 extraction and occurrence contract")
    parser.add_argument("--execute-paid", action="store_true",
                        help="One logical Call A; requires separate explicit owner approval")
    args = parser.parse_args()
    try:
        original, draft, user_message, diagnostic = reconstruct(args.run_json, args.checkpoints, args.iteration)
        print(json.dumps({"run_id": original["run_id"], "iteration": args.iteration,
                          "identity": "verified", "counts": original["counts"],
                          "unresolved_ids": [r["claim_id"] for r in inventory_critical_failures(original)],
                          "mode": "paid" if args.execute_paid else "offline_preflight"}, sort_keys=True))
        if not args.execute_paid:
            return 0
        if (os.getenv("PUBLISH_TARGET", "") or os.getenv("GIT_PUSH_ENABLED", "").lower() != "false"
                or os.getenv("LANGSMITH_TRACING", "").lower() not in ("0", "false")):
            raise ValueError("require explicit no-publish and tracing-off environment")
        if args.result_json is None or args.result_json.exists():
            raise ValueError("paid replay requires a new private result path")
        if DEEPSEEK_MODEL != diagnostic["request"]["model"]:
            raise ValueError("configured model differs from original workload")
        from agent.nodes import _get_client, _llm_call, _cost, CLAIM_INVENTORY_SYSTEM, CLAIM_INVENTORY_MAX_TOKENS
        from agent.evidence_v2 import PROMPT, V2
        if args.v2:
            from agent.release_identity import current_identity
            if os.getenv("CONTENT_EVIDENCE_CONTRACT") != V2:
                raise ValueError("V2 must be explicitly selected")
            current_identity(V2)
            write_private_result(args.result_json, {"status": "reserved", "control": "call-a-v2"})
        started = time.monotonic()
        response = _llm_call(_get_client(), model=DEEPSEEK_MODEL, temperature=0.1,
                             max_tokens=CLAIM_INVENTORY_MAX_TOKENS,
                             extra_body={"thinking": {"type": "disabled"}},
                             messages=[{"role": "system", "content": CLAIM_INVENTORY_SYSTEM + (PROMPT if args.v2 else "")},
                                       {"role": "user", "content": user_message}])
        finish = response.choices[0].finish_reason
        print(json.dumps({"finish_reason": finish if finish in ("stop", "length") else None,
                          "max_tokens": CLAIM_INVENTORY_MAX_TOKENS,
                          "completion_tokens": response.usage.completion_tokens,
                          "total_tokens": response.usage.total_tokens,
                          "estimated_cost_usd": _cost(response.usage),
                          "latency_ms": round((time.monotonic() - started) * 1000)}, sort_keys=True))
        require_safe_provider_response(response)
        if finish != "stop":
            return 1
        rows = parse_claim_inventory_rows(response.choices[0].message.content.strip())
        result = build_claim_inventory(run_id=original["run_id"], iteration=args.iteration,
                                       draft_markdown=draft, raw_claims=rows,
                                       brief_requirements=original["brief_requirements"], schema_version=2 if args.v2 else 1)
        before = {c["claim_id"] for c in original["claims"]}
        after = {c["claim_id"] for c in result["claims"]}
        print(json.dumps({"counts": result["counts"], "unresolved_ids": [
            r["claim_id"] for r in inventory_critical_failures(result)],
            "removed_claim_ids": sorted(before - after), "added_claim_ids": sorted(after - before)},
            sort_keys=True))
        result_path = args.result_json.with_suffix(args.result_json.suffix + ".result.json") if args.v2 else args.result_json
        write_private_result(result_path, {
            "inventory": result, "raw_row_count": len(rows),
            "finish_reason": finish, "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens, "estimated_cost_usd": _cost(response.usage),
        })
        # Changed identities require explicit proposition-coverage audit; never
        # report success on count alone. This is only a candidate stage result.
        return 0 if after == before and not inventory_critical_failures(result) else 1
    except Exception as exc:
        print(json.dumps({"success": False, "error_class": type(exc).__name__}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
