"""Read-only local terminal, authenticated receipt and exact archive check."""
import argparse
import hashlib
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langgraph.checkpoint.sqlite import SqliteSaver
from agent import workflow
from agent.evidence_signoff import receipt_valid
from agent.initial_html_equivalence import receipt_valid as html_valid
from agent.release_identity import current_identity
from agent.reviewer_identity import approval_origin_valid
from agent.runtime_guardrails import require_safe_output
from scripts.replay_call_b_incident import _copy_sqlite


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    args = p.parse_args()
    import uuid
    if str(uuid.UUID(args.run_id)) != args.run_id:
        raise ValueError("invalid run ID")
    with tempfile.TemporaryDirectory(prefix="qualified-run-inspect-") as temp:
        cp = Path(temp) / "checkpoint.sqlite"
        _copy_sqlite(Path("outputs/checkpoints.sqlite"), cp)
        with sqlite3.connect(cp) as db:
            checkpoint = SqliteSaver(db).get_tuple({"configurable": {"thread_id": args.run_id}})
            if checkpoint is None:
                raise ValueError("checkpoint not found")
            state = checkpoint.checkpoint["channel_values"]
    require_safe_output("qualification_inspection", state)
    if (state.get("evidence_contract") != "evidence-v2"
            or state.get("release_identity") != current_identity("evidence-v2")
            or workflow.terminal_api_status(state) != "complete" or state.get("git_status") != "dry_run"
            or state.get("hitl_status") != "approved" or state.get("html_review_status") != "approved"
            or not all(approval_origin_valid(state, gate, publishing=True) for gate in (1, 2))
            or not receipt_valid(state, publishing=True) or not html_valid(state)):
        raise ValueError("qualification gates not satisfied")
    filename = state["html_filename"]
    if Path(filename).name != filename:
        raise ValueError("invalid archive name")
    archive = Path("outputs/articles") / filename
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != state["approved_html_sha256"] or actual != state["html_sha256"]:
        raise ValueError("archive integrity failure")
    telemetry = json.loads((Path("outputs/runs") / (args.run_id + ".json")).read_text())
    if telemetry.get("release_identity") != state["release_identity"]:
        raise ValueError("telemetry identity mismatch")
    print(json.dumps({"run_id": args.run_id, "git_sha": state["release_identity"]["git_sha"],
                      "archive": str(archive), "archive_sha256": actual, "both_authenticated": True,
                      "terminal": "complete", "total_tokens": state.get("total_tokens"),
                      "estimated_cost_usd": state.get("total_cost_usd"), "latency_ms": state.get("latency_ms"),
                      "note": "Archive integrity check; independently audit live provider provenance and technical quality."},
                     sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"qualification": "rejected", "error_class": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1)
