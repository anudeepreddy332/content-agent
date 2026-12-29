"""Opt-in, one-logical-request Call B replay; default is strictly offline.

Reconstruct from a local, trusted run artifact and checkpoint. Verify all
identities against the durable journal; never restore/resume the graph or write
to the original run. Do not run the paid mode without explicit owner approval.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.sqlite import SqliteSaver
from agent.call_b_journal import digest
from agent.claim_inventory import call_b_roster, inventory_critical_failures, parse_claim_inventory_rows
from agent.runtime_guardrails import require_safe_evidence, require_safe_output, require_safe_run_input
from agent.semantic_analyzer.contract import build_evidence_manifest
from agent.semantic_analyzer.provider import analyze_semantic_evidence, call_b_output_budget
from agent.semantic_analyzer.status_engine import sha256_utf8
from config import DEEPSEEK_INPUT_COST_PER_M, DEEPSEEK_OUTPUT_COST_PER_M, DEEPSEEK_MODEL


def _copy_sqlite(source: Path, destination: Path) -> None:
    # Copy into a private temp directory, never open the original with a
    # writable checkpointer. A concurrent/incomplete copy fails identity checks.
    shutil.copyfile(source, destination)
    wal = source.with_name(source.name + "-wal")
    if wal.exists():
        shutil.copyfile(wal, destination.with_name(destination.name + "-wal"))


def write_private_result(path: Path, payload: dict) -> None:
    """Opt-in local evidence only, privacy-checked and never overwrite."""
    require_safe_output("isolated_stage_result", payload)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        json.dump(payload, out, indent=2, ensure_ascii=False)


def reconstruct(run_path: Path, checkpoint_path: Path, journal_path: Path, iteration: int, *, completed_quality_audit: bool = False):
    run = json.loads(run_path.read_text())
    run_id = run["run_id"]
    slot, = [x for x in run["semantic_trace_v1"]["iterations"] if x["iteration"] == iteration]
    diagnostic = slot["semantic_analyzer"]
    request_id = diagnostic["request_id"]
    expected_finish = "stop" if completed_quality_audit else "length"
    if (diagnostic["finish_reason"] != expected_finish
            or request_id != f"{run_id}:{iteration}:verify"
            or (completed_quality_audit and diagnostic["success"] is not True)
            or (not completed_quality_audit and diagnostic["failure_detail"] != "provider_length")):
        raise ValueError("incident response does not match selected replay mode")
    inventory = slot["claim_inventory"]
    if inventory_critical_failures(inventory):
        raise ValueError("invalid original claim inventory")
    raw_rows = parse_claim_inventory_rows(slot["verifier_raw"]["raw_response"])
    roster = call_b_roster(inventory)
    draft = slot["draft"]["draft_markdown"]
    if not roster or len(roster) != inventory["counts"]["call_b_eligible"]:
        raise ValueError("invalid original roster")
    with tempfile.TemporaryDirectory(prefix="call-b-replay-") as scratch:
        checkpoint_copy = Path(scratch) / "checkpoint.sqlite"
        journal_copy = Path(scratch) / "journal.sqlite"
        _copy_sqlite(checkpoint_path, checkpoint_copy)
        _copy_sqlite(journal_path, journal_copy)
        with sqlite3.connect(journal_copy) as journal, sqlite3.connect(checkpoint_copy) as db:
            journal.row_factory = sqlite3.Row
            original = journal.execute(
                "SELECT * FROM call_b_requests WHERE run_id=? AND kind='initial' AND verify_key=?",
                (run_id, request_id),
            ).fetchone()
            if original is None or original["finish_reason"] != expected_finish:
                raise ValueError("original journal response not found")
            if (sha256_utf8(draft) != original["draft_sha256"]
                    or digest(roster) != original["roster_sha256"]):
                raise ValueError("draft or roster digest mismatch")
            for checkpoint in SqliteSaver(db).list({"configurable": {"thread_id": run_id}}):
                state = checkpoint.checkpoint.get("channel_values", {})
                if (state.get("iterations") != iteration
                        or state.get("draft_markdown") != draft):
                    continue
                manifest = build_evidence_manifest(
                    request_id=request_id, web_sources=state.get("web_sources"),
                    kb_results=state.get("kb_results"),
                )
                if digest(manifest) != original["manifest_sha256"]:
                    continue
                require_safe_run_input(state)
                require_safe_evidence(state)
                require_safe_output("verification_state", draft, state.get("draft_sections"))
                return run_id, diagnostic, draft, roster, state, len(manifest), len(raw_rows)
    raise ValueError("no checkpoint matches original evidence-manifest digest")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-json", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--journal", required=True, type=Path)
    parser.add_argument("--iteration", required=True, type=int)
    parser.add_argument("--completed-quality-audit", action="store_true",
                        help="Replay a completed original Call B for quality audit, not length recovery")
    parser.add_argument("--result-json", type=Path, help="Private, new local audit artifact (paid only)")
    parser.add_argument("--execute-paid", action="store_true",
                        help="One real Call B, only after separate owner authorization")
    args = parser.parse_args()
    try:
        run_id, original, draft, roster, state, manifest_count, raw_count = reconstruct(
            args.run_json, args.checkpoints, args.journal, args.iteration,
            completed_quality_audit=args.completed_quality_audit,
        )
        budget = call_b_output_budget(len(roster))
        prompt_tokens = original["usage"]["prompt_tokens"]
        estimate = (prompt_tokens * DEEPSEEK_INPUT_COST_PER_M
                    + budget * DEEPSEEK_OUTPUT_COST_PER_M) / 1_000_000
        print(json.dumps({
            "run_id": run_id, "iteration": args.iteration, "claim_count": len(roster),
            "inventory_parser_rows": raw_count, "evidence_count": manifest_count,
            "draft_roster_manifest_identity": "verified", "max_tokens": budget,
            "estimated_max_cost_usd_at_original_prompt_usage": round(estimate, 6),
            "mode": "paid" if args.execute_paid else "offline_preflight",
        }, sort_keys=True))
        if not args.execute_paid:
            return 0
        if (os.getenv("PUBLISH_TARGET", "") or os.getenv("GIT_PUSH_ENABLED", "").lower() != "false"
                or os.getenv("LANGSMITH_TRACING", "").lower() not in ("0", "false")):
            raise ValueError("require explicit no-publish and tracing-off environment")
        if args.completed_quality_audit and args.result_json is None:
            raise ValueError("completed-quality audit requires a new private result path")
        if args.result_json is not None and args.result_json.exists():
            raise ValueError("result path already exists")
        if DEEPSEEK_MODEL != original["returned_model"]:
            raise ValueError("configured model differs from original workload")
        from agent.nodes import _get_client, _make_semantic_llm_transport, _journal_usage
        result = analyze_semantic_evidence(
            request_id=original["request_id"], draft_text=draft, claims=roster,
            web_sources=state.get("web_sources"), kb_results=state.get("kb_results"),
            llm_call=_make_semantic_llm_transport(_get_client()), model=DEEPSEEK_MODEL,
            max_tokens=budget,
        )
        tokens, cost = _journal_usage(result.usage)
        print(json.dumps({
            "success": result.success, "failure_kind": result.failure_kind,
            "provider_length": result.failure_detail == "provider_length",
            "finish_reason": result.finish_reason if result.finish_reason in ("stop", "length") else None,
            "parser_status": result.parser_status,
            "status_counts": {status: sum(row.get("status") == status for row in result.grounding_report)
                              for status in ("verified", "weak", "unverified")},
            "blocker_counts": {kind: sum(b.get("kind") == kind for row in result.grounding_report
                                         for b in row.get("blockers", []))
                               for kind in ("contradiction", "limitation")},
            "claim_count": len(roster), "grounding_rows": len(result.grounding_report),
            "completion_tokens": (result.usage or {}).get("completion_tokens"),
            "total_tokens": tokens, "estimated_cost_usd": cost,
            "max_tokens": budget, "latency_ms": result.latency_ms,
        }, sort_keys=True))
        if args.result_json is not None and result.success:
            write_private_result(args.result_json, {
                "run_id": run_id, "iteration": args.iteration,
                "grounding_report": result.grounding_report,
                "usage": result.usage, "finish_reason": result.finish_reason,
                "max_tokens": budget, "estimated_cost_usd": cost,
            })
        # Isolated Call B contract result only; not quality or publication approval.
        return 0 if result.success and len(result.grounding_report) == len(roster) else 1
    except Exception as exc:
        # Never print exception arguments, original content or credential values.
        print(json.dumps({"success": False, "error_class": type(exc).__name__}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
