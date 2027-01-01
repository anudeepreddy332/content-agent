"""Reconstruct exact exhausted V2 Call A workload; offline default, one opt-in stage."""
import argparse
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langgraph.checkpoint.sqlite import SqliteSaver
from agent import call_a, evidence_v2, nodes
from agent.claim_inventory import build_claim_inventory, inventory_critical_failures
from agent.runtime_guardrails import require_safe_run_input, require_safe_output
from agent.semantic_analyzer.status_engine import sha256_utf8
from scripts.replay_call_b_incident import _copy_sqlite, write_private_result
from config import DEEPSEEK_MODEL


def reconstruct(run_path, checkpoint_path, iteration):
    run = json.loads(run_path.read_text())
    slot, = [s for s in run["semantic_trace_v1"]["iterations"] if s["iteration"] == iteration]
    diagnostic, = [d for d in slot["output_diagnostics"] if d["stage"] == "claim_inventory"]
    draft, vin, raw = slot["draft"]["draft_markdown"], slot["verifier_input"], slot["verifier_raw"]
    system = nodes.CLAIM_INVENTORY_SYSTEM + evidence_v2.PROMPT
    if (diagnostic["response"]["finish_reason"] != "length" or slot["claim_inventory"] is not None
            or not vin["consumed"] or vin["source_context"] != ""
            or diagnostic["request"]["temperature"] != 0.1
            or sha256_utf8(draft) != vin["draft_sha256"] or sha256_utf8(draft) != slot["draft"]["draft_sha256"]
            or sha256_utf8(vin["user_message"]) != vin["user_message_sha256"]
            or sha256_utf8(system) != vin["verify_system_sha256"]
            or sha256_utf8(raw["raw_response"]) != raw["raw_sha256"]
            or raw["raw_sha256"] != diagnostic["content"]["parser_input"]["sha256"]):
        raise ValueError("exhaustion_identity_mismatch")
    with tempfile.TemporaryDirectory(prefix="call-a-exhaustion-") as temp:
        cp = Path(temp) / "checkpoint.sqlite"
        _copy_sqlite(checkpoint_path, cp)
        with sqlite3.connect(cp) as db:
            for checkpoint in SqliteSaver(db).list({"configurable": {"thread_id": run["run_id"]}}):
                state = checkpoint.checkpoint.get("channel_values", {})
                if (state.get("iterations") == iteration and state.get("draft_markdown") == draft
                        and state.get("verification_status") == "not_started"
                        and state.get("claim_inventory") is None and evidence_v2.contract(state) == evidence_v2.V2
                        and nodes._claim_inventory_user_message(state, draft) == vin["user_message"]):
                    require_safe_run_input(state)
                    require_safe_output("exhaustion_replay", draft, vin["user_message"], raw["raw_response"])
                    return state, draft, [{"role": "system", "content": system},
                                          {"role": "user", "content": vin["user_message"]}], diagnostic
    raise ValueError("matching_pre_verify_checkpoint_missing")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-json", required=True, type=Path)
    p.add_argument("--checkpoints", required=True, type=Path)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--execute-paid", action="store_true")
    p.add_argument("--result-json", type=Path)
    args = p.parse_args()
    state, draft, messages, diagnostic = reconstruct(args.run_json, args.checkpoints, args.iteration)
    initial = call_a.output_budget(draft)
    retry = call_a.recovery_budget(initial)
    print(json.dumps({"mode": "paid" if args.execute_paid else "offline", "identity": "verified",
        "iteration": args.iteration, "draft_sha256": sha256_utf8(draft), "draft_bytes": len(draft.encode()),
        "original_prompt_tokens": diagnostic["usage"]["prompt_tokens"], "original_budget": diagnostic["request"]["max_tokens"],
        "initial_budget": initial, "recovery_budget": retry, "conservative_initial_cost_usd": call_a.projected_cost(messages, initial),
        "conservative_recovery_cost_usd": call_a.projected_cost(messages, retry), "historical_prior_cost": state["total_cost_usd"]}))
    if not args.execute_paid:
        return 0
    if (os.environ.get("CONTENT_EVIDENCE_CONTRACT") != evidence_v2.V2 or os.environ.get("PUBLISH_TARGET", "")
            or os.environ.get("GIT_PUSH_ENABLED", "").lower() != "false"
            or os.environ.get("LANGSMITH_TRACING", "").lower() not in ("0", "false")
            or diagnostic["request"]["model"] != DEEPSEEK_MODEL or args.result_json is None):
        raise ValueError("invalid_paid_replay_config")
    from agent.release_identity import current_identity
    state["release_identity"] = current_identity(evidence_v2.V2)
    # Dedicated new private path per separately authorized workload. No graph,
    # no Call B, no provider replay on an already reserved path.
    write_private_result(args.result_json, {"status": "reserved", "iteration": args.iteration})
    journal = args.result_json.with_suffix(args.result_json.suffix + ".sqlite")
    if journal.exists():
        raise ValueError("replay_journal_exists")
    os.environ["CALL_A_JOURNAL_PATH"] = str(journal)
    result = call_a.extract(state=state, verify_key=nodes._verify_request_id(state), draft=draft,
        messages=messages, model=DEEPSEEK_MODEL, transport=nodes._get_client().chat.completions.create,
        account=nodes._journal_usage, historical_flat=True)
    inventory = None
    if result.outcome == "completed":
        inventory = build_claim_inventory(run_id=state["run_id"], iteration=args.iteration,
            draft_markdown=draft, raw_claims=result.rows, brief_requirements=state.get("brief_requirements"), schema_version=2)
    unresolved = [c["claim_id"] for c in inventory_critical_failures(inventory)] if inventory else []
    summary = {"outcome": result.outcome, "attempts": result.attempts, "total_tokens": result.tokens,
               "estimated_cost_usd": result.cost, "usage_known": result.usage_known,
               "counts": inventory["counts"] if inventory else None, "unresolved": unresolved}
    write_private_result(args.result_json.with_suffix(args.result_json.suffix + ".result.json"),
                         {"summary": summary, "inventory": inventory})
    print(json.dumps(summary, sort_keys=True))
    return int(not inventory or bool(unresolved) or not inventory.get("claims"))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"success": False, "error_class": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1)
