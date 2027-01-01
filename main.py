"""
Content agent CLI entry point

Usage:

# Minimal — drops straight into Learning Log
    uv run python main.py run --topic "Gradient Descent"

# With series (for supervised-learning-models.html cards)
    uv run python main.py run --topic "Linear & Logistic Regression" \
      --card-id "01-A" \
      --series "Family 01 — Linear Models · supervised-learning-models.html"

# Benchmark mode
uv run python main.py run --topic "Gradient Descent" --auto

"""

import os
import click
import uuid
import json
from pathlib import Path
from agent.graph import build_graph
from agent.runtime_guardrails import GuardrailViolation, require_safe_input, require_safe_output, safe_exception
from agent.nodes import semantic_verification_accepted
from agent.semantic_trace import (
    embed_semantic_trace,
    empty_trace,
    reread_validate_trace,
)
from config import PROMPT_VERSION, PROMPT_HASHES
from observability.logger import get_logger
from observability.tracing import setup_langsmith_tracing, privacy_tracing_context
import re
import datetime


def _write_telemetry(state: dict):
    """Write telemetry results to outputs/runs/<run_id>.json."""
    run_id = state.get("run_id", "unknown")
    out_path = Path(f"outputs/runs/{run_id}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def blocked_record():
        # Separate diagnostic; never rewrite an existing exact trace.
        blocked_path = out_path.with_name(f"{run_id}.privacy-blocked.json")
        blocked_path.write_text(json.dumps({"run_id": run_id, "terminal_status": "policy_blocked",
                                           "diagnostic": "unsafe_telemetry_not_persisted"}), encoding="utf-8")
        return blocked_path

    try:
        require_safe_output("telemetry_state", state)
    except GuardrailViolation:
        return blocked_record()

    # Pre-compute slices once — used for both aggregate counts and breakdown
    report = state.get("grounding_report", [])
    unverified = [r for r in report if r.get("status") == "unverified"]
    verified = [r for r in report if r.get("status") == "verified"]


    record = {
        "run_id": run_id,
        "topic": state.get("topic"),
        "slug": state.get("slug"),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prompt_version": state.get("prompt_version", "unknown"),
        "evidence_contract": state.get("evidence_contract", "evidence-v1"),
        "release_identity": state.get("release_identity"),
        "evidence_authority_counts": {authority: sum(r.get("evidence_authority") == authority for r in report)
                                     for authority in ("external", "local", "local_limitation")},
        "fully_verified_rate": len(verified) / len(report) if report else None,

        # Per-file prompt hashes (M6a). Read from config, not state: the hashes
        # are a property of the checkout at write time, and this guarantees the
        # crash-path telemetry carries them too. Comparability rule: grounding/SV
        # metrics are comparable across runs iff verify_system hashes match.
        "prompt_hashes": PROMPT_HASHES,

        "iterations": state.get("iterations", 0),
        "quality_episode": state.get("quality_episode"),
        "quality_attempts": state.get("quality_attempts"),
        "content_feedback_count": state.get("content_feedback_count"),
        "html_revision_attempts": state.get("html_revision_attempts"),
        "terminal_status": state.get("terminal_status"),
        "terminal_message": state.get("terminal_message"),
        # M4: per-iteration verify metrics + experiment toggles. The independent
        # variable must be visible in every run record (preflight rule).
        "iteration_metrics": state.get("iteration_metrics", []),
        "m4_feedback_claims": state.get("m4_feedback_claims", 0),
        "experiment_flags": {
            "m4_force_revise": os.environ.get("M4_FORCE_REVISE", "0"),
            "m4_grounding_feedback": os.environ.get("M4_GROUNDING_FEEDBACK", "0"),
            "m4_freeze_cache": os.environ.get("M4_FREEZE_CACHE", "0"),
        },

        "reflection_score": state.get("reflection_score"),
        "reflection_notes": state.get("reflection_notes", ""),
        "reflection_provenance": state.get("reflection_provenance", {}),
        "grounding_score": state.get("grounding_score"),
        # Unknown is deliberate for historical or partial states. Benchmark code
        # must not infer a completed verification from a missing status.
        "verification_status": state.get("verification_status", "unknown"),
        # Phase 4 Slice 2A audit: draft-versioned claim inventory (summary).
        "claim_inventory_summary": (
            {
                "draft_sha256": state["claim_inventory"].get("draft_sha256"),
                "counts": state["claim_inventory"].get("counts"),
                "satisfied_req_ids": state["claim_inventory"].get("satisfied_req_ids", []),
            }
            if isinstance(state.get("claim_inventory"), dict) else None
        ),
        "hitl_status": state.get("hitl_status"),
        "html_review_status": state.get("html_review_status"),
        "git_status": state.get("git_status"),
        # Publish audit fields are written again after an explicit /publish
        # attempt, so a future 409 can be reconstructed without inferring the
        # remote's state from local refs.
        "publish_expected_remote_sha": state.get("publish_expected_remote_sha"),
        "publish_observed_remote_sha": state.get("publish_observed_remote_sha"),
        "publish_status": state.get("publish_status"),
        "publish_error": state.get("publish_error"),
        "published_remote_sha": state.get("published_remote_sha"),
        "published_live_url": state.get("published_live_url"),
        "total_tokens": state.get("total_tokens", 0),
        "total_cost_usd": round(state.get("total_cost_usd", 0), 5),
        "provider_usage_status": state.get("provider_usage_status", "known"),
        "latency_ms": state.get("latency_ms", {}),
        "error_log": state.get("error_log", []),
        # Structural policy evidence only; raw rejected provider output is
        # deliberately discarded at the HTML boundary.
        "policy_diagnostics": state.get("policy_diagnostics", []),
        "claims_verified": sum(1 for r in state.get("grounding_report", [])
                               if r.get("status") == "verified"),
        "claims_weak": sum(1 for r in state.get("grounding_report", [])
                           if r.get("status") == "weak"),
        "claims_unverified": sum(1 for r in state.get("grounding_report", [])
                                 if r.get("status") == "unverified"),

        # Categorised breakdown: directly answers "why did grounding fail?"
        #   unverified_no_source  → retrieval gap (Tavily never found a relevant source)
        #   unverified_has_source → precision mismatch or hallucination
        #   mean_confidence_*     → verify model calibration signal
        "grounding_breakdown": {
            "unverified_no_source": sum(1 for r in unverified if not r.get("source_url")),
            "unverified_has_source": sum(1 for r in unverified if r.get("source_url")),
            "weak_count": sum(1 for r in report if r.get("status") == "weak"),
            "mean_confidence_verified": round(
                sum(r.get("confidence", 0) for r in verified) / max(len(verified), 1), 3,
            ),
            "mean_confidence_unverified": round(
                sum(r.get("confidence", 0) for r in unverified) / max(len(unverified), 1), 3,
            ),
        },
        # Grounded-depth metric (M3): rewards substantive claims that are verified.
        #   SV = substantive AND verified (the objective to maximize)
        #   unverified_fraction = UVR (the grounding gate; must stay <= 0.15)
        "grounded_depth": {
            "SV": sum(1 for r in report
                      if r.get("specificity") == "substantive" and r.get("status") == "verified"),
            "S": sum(1 for r in report if r.get("specificity") == "substantive"),
            "V": len(verified),
            "N": len(report),
            "verified_fraction": round(len(verified) / len(report), 3) if report else None,
            "unverified_fraction": round(len(unverified) / len(report), 3) if report else None,
        },
        # Full claim-level evidence
        "grounding_report": report,
        "web_sources_count": len(state.get("web_sources", []) or []),
        "kb_results_count": len(state.get("kb_results", []) or []),

        "web_sources": [
            {"url": s.get("url"), "score": s.get("score"),
             "content": (s.get("content") or "")[:2000]}
            for s in (state.get("web_sources", []) or [])
        ],
        # M5: persist the retrieved KB set with chunk identity — without this,
        # KB-verified claims were not reconstructable (only a count was stored).
        "kb_results": [
            {"source": k.get("source"), "chunk_index": k.get("chunk_index", 0),
             "distance": k.get("distance"), "rrf_score": k.get("rrf_score"),
             "text": (k.get("text") or "")[:2000]}
            for k in (state.get("kb_results", []) or [])
        ],

        # M5: attribution resolution summary. unresolved > 0 means the verifier
        # cited a source not in the retrieved set — surface it, don't hide it.
        "attribution": {
            "web": sum(1 for r in report if r.get("source_kind") == "web"),
            "kb": sum(1 for r in report if r.get("source_kind") == "kb"),
            "none": sum(1 for r in report if r.get("source_kind") == "none"),
            "unresolved": sum(1 for r in report if r.get("source_kind") == "unresolved"),
        },
    }

    embed_semantic_trace(
        record,
        state,
        semantic_accepted=semantic_verification_accepted(state),
    )
    try:
        require_safe_output("telemetry_record", record)
    except GuardrailViolation:
        return blocked_record()
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    reread_validate_trace(out_path, record, state)
    return out_path


def _make_slug(topic: str) -> str:
    """B1: allowlist sanitization. The slug reaches the filesystem
        (../themachinist-website/<slug>.html) and git branch/tag names, so it must
        be incapable of path traversal or ref injection BY CONSTRUCTION:
        only [a-z0-9-] survives, length-capped. Caller rejects empty results."""
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower().replace("&", "and"))
    return re.sub(r"-{2,}", "-", slug).strip("-")[:80]




def _build_initial_state(
    topic,
    slug,
    card_id,
    series,
    run_id,
    category="concept-exploration",
    brief_requirements=None,
):
    """Canonical AgentState seed. Used by the CLI and the API server so the
    state shape is defined in exactly one place (LangGraph merges silently on
    key drift — see graph.py docstring).

    ``brief_requirements`` is the persistent required-content denominator (Slice
    2b). When omitted or empty, behavior matches the pre-wiring default. When
    supplied, requirements are normalized once at seed time and never silently
    discarded."""
    from agent.claim_inventory import normalize_brief_requirements
    from agent.evidence_v2 import V1, V2

    evidence_contract = os.environ.get("CONTENT_EVIDENCE_CONTRACT", V1)
    if evidence_contract not in (V1, V2):
        raise ValueError("Unknown evidence contract")
    from agent.release_identity import current_identity
    release_identity = current_identity(evidence_contract)

    require_safe_input("run_submission", topic, card_id, series, category, brief_requirements)
    return {
        "topic": topic,
        "slug": slug,
        "card_id": card_id,
        "category": category,
        "series_context": series,
        "draft_sections": {},
        "draft_markdown": "",
        "web_sources": [],
        "kb_results": [],
        "grounding_report": [],
        "grounding_score": 0.0,
        "verification_status": "not_started",
        "claim_inventory": None,
        "evidence_contract": evidence_contract,
        "release_identity": release_identity,
        "brief_requirements": normalize_brief_requirements(brief_requirements),
        "reflection_score": 0,
        "reflection_notes": "",
        "reflection_provenance": {
            "origin": "unavailable",
            "reason": "not_run",
            "provider_called": False,
            "parse_status": "not_started",
        },
        "iterations": 0,
        "quality_episode": 0, "quality_attempts": 0,
        "content_feedback_count": 0, "html_revision_attempts": 0,
        "draft_status": "not_started", "verification_identity": None,
        "reflection_identity": None, "approved_draft_identity": None,
        "terminal_status": None, "terminal_message": None,
        "hitl_status": "pending",
        "hitl_feedback": None,
        "gate1_reviewer_id": None,
        "gate2_reviewer_id": None,
        "gate1_review_origin": None,
        "gate2_review_origin": None,
        "gate1_evidence_signoff": None,
        "html_review_status": None,
        "html_feedback": None,
        "html_output": None,
        "html_filename": None,
        "article_body_html": None,
        "html_sha256": None,
        "html_policy_version": None,
        "approved_html_sha256": None,
        "git_commit_sha": None,
        "publish_expected_remote_sha": None,
        "publish_observed_remote_sha": None,
        "publish_status": None,
        "publish_error": None,
        "published_remote_sha": None,
        "published_live_url": None,
        "branch_name": None,
        "git_status": None,
        "iteration_metrics": [],
        "m4_feedback_claims": 0,
        "run_id": run_id,
        "prompt_version": PROMPT_VERSION,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
        "provider_usage_status": "known",
        "call_b_accounted_requests": [],
        "latency_ms": {},
        "error_log": [],
        "policy_diagnostics": [],
        "semantic_trace": empty_trace({"run_id": run_id, "topic": topic,
                                       "prompt_version": PROMPT_VERSION}),
    }


@click.group()
def cli():
    pass

@cli.command()
@click.option("--topic", required=True, help="Article topic")
@click.option("--card-id", default="standalone",
              show_default=True,
              help="Card ID e.g. 01-A. Defaults to 'standalone' for Learning Log articles.")
@click.option("--series", default="Learning Log",
              show_default=True,
              help="Series context string. Defaults to 'Learning Log'.")

@click.option("--auto", is_flag=True, default=False,
              help="Auto-approve HITL (benchmark mode only)")
@click.option(
    "--brief-requirements-json",
    default=None,
    type=click.Path(exists=True, dir_okay=False, readable=True),
    help="Optional JSON file: array of brief requirement objects (req_id, kind, mandatory, description).",
)

def run(topic, card_id, series, auto, brief_requirements_json):
    if auto:
        from agent.reviewer_identity import test_auto_reviewer_id
        if test_auto_reviewer_id() is None:
            raise click.UsageError("--auto requires isolated test identity and disabled publishing")
    # Validate required credentials before doing any work.
    # Fail here instead of mid-pipeline with a cryptic API error.
    missing = [v for v in ("DEEPSEEK_API_KEY", "TAVILY_API_KEY") if not os.getenv(v)]
    if missing:
        raise click.UsageError(
            f"Missing required environment variables: {', '.join(missing)}\n"
            f"Copy .env.example to .env and fill in the missing values."
        )

    brief_reqs = None
    if brief_requirements_json:
        try:
            brief_reqs = json.loads(Path(brief_requirements_json).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise click.UsageError("Invalid brief requirements JSON.") from None
    try:
        require_safe_input("cli_submission", topic, card_id, series, brief_reqs)
    except GuardrailViolation as exc:
        raise click.UsageError(str(exc)) from None

    os.environ["HITL_AUTO_APPROVE"] = "1" if auto else "0"

    # Auto-on, OFF by default — see observability/tracing.py. Enables when
    # LANGCHAIN_API_KEY + LANGCHAIN_PROJECT are set; LANGSMITH_TRACING=0 forces off.
    setup_langsmith_tracing()

    slug = _make_slug(topic)
    if not slug:
        raise click.UsageError("Topic produces an empty slug.")
    run_id = str(uuid.uuid4())

    initial_state = _build_initial_state(
        topic, slug, card_id, series, run_id, brief_requirements=brief_reqs,
    )

    # KB warmup (M5): warm the selected CSWP backend BEFORE the graph runs so
    # latency_ms.retrieve_kb measures steady-state query cost only.
    from agent.kb_backend import warmup as kb_warmup
    from agent.kb_backend.selector import abort_on_invalid_kb_backend

    abort_on_invalid_kb_backend()
    warmup_times = kb_warmup()
    get_logger("main").info("kb.warmup", run_id=run_id, **warmup_times)


    graph = build_graph()
    try:
        with privacy_tracing_context(run_id):
            result = graph.invoke(initial_state)
    except Exception as e:
        initial_state["error_log"] = [f"pipeline crash: {safe_exception(e)}"]
        initial_state["verification_status"] = "upstream_failed"
        initial_state["terminal_status"] = "execution_failed"
        _write_telemetry(initial_state)
        raise click.ClickException(f"Pipeline failed: {safe_exception(e)}") from None

    from agent.workflow import project_terminal, terminal_api_status
    result = project_terminal(result)
    try:
        require_safe_output("cli_result", result)
    except GuardrailViolation:
        result = {"run_id": run_id, "grounding_report": [], "terminal_status": "policy_blocked",
                  "terminal_message": "Content rejected by privacy guardrail."}
    telemetry_path = _write_telemetry(result)
    status = terminal_api_status(result)
    if status == "complete":
        click.echo(f"\nRun complete. Telemetry: {telemetry_path}")
    else:
        click.echo(f"\nRun ended: {status}. Telemetry: {telemetry_path}")
        click.echo(result.get("terminal_message") or status.replace("_", " "))
    click.echo(
        f"Cost: ${result['total_cost_usd']:.4f} | "
        f"Grounding: {result['grounding_score']:.2f} | "
        f"Git: {result.get('git_status', 'n/a')}"
    )
    click.echo(f"RUN_ID={result['run_id']}")


@cli.command()
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", default=8000, show_default=True, type=int)
def serve(host, port):
    """Launch the HITL API server (FastAPI). Requires API_BEARER_TOKEN in env."""
    import uvicorn
    uvicorn.run("api.server:app", host=host, port=port, log_level="info")



if __name__ == "__main__":
    cli()
