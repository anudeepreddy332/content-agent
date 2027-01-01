"""One isolated V2 Call B control. Offline by default, no graph or publication.

Negative: exact original 69-claim roster and source manifest.
Positive: separate, explicitly corrected narrow mixed-evidence workload
derived from the incident (not a shortened accepted original draft).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent import evidence_v2, nodes
from agent.claim_inventory import build_claim_inventory, call_b_roster, parse_claim_inventory_rows
from agent.runtime_guardrails import require_safe_output
from agent.semantic_analyzer.provider import analyze_semantic_evidence, call_b_output_budget
from config import DEEPSEEK_MODEL, DEEPSEEK_INPUT_COST_PER_M, DEEPSEEK_OUTPUT_COST_PER_M
from scripts.replay_call_b_incident import reconstruct, write_private_result

EXTERNAL = "Exponential decay is eta_t = eta_0 * gamma^t."
COSINE = "Cosine annealing is eta_t = eta_min + 0.5 * (eta_max - eta_min) * (1 + cos(pi * t / T))."
POSITIVE = [
    ("The code calls torch.randn with literal positional arguments (32, 64).",
     "x = torch.randn(32, 64)"),
    ("The loop header uses range(200) and the loop contains a break targeting it.",
     "for _ in range(200):"),
    ("The selection expression is lrs[int(np.argmin(losses))].",
     "best = lrs[int(np.argmin(losses))]"),
]
DRAFT = EXTERNAL + "\n\n" + COSINE + "\n\n```python\nx = torch.randn(32, 64)\nlosses = []\nfor lr in lrs:\n    for _ in range(200):\n        if not np.isfinite(theta).all():\n            break\n    losses.append(float(np.sum(theta ** 2)))\nbest = lrs[int(np.argmin(losses))]\n```\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("run-json", "checkpoints", "journal"):
        p.add_argument("--" + flag, required=True, type=Path)
    p.add_argument("--control", required=True, choices=("negative", "positive"))
    p.add_argument("--execute-paid", action="store_true")
    p.add_argument("--result-json", type=Path)
    args = p.parse_args()
    run_id, original, draft, roster, state, _, _ = reconstruct(
        args.run_json, args.checkpoints, args.journal, 1, completed_quality_audit=True)
    slot = next(s for s in json.loads(args.run_json.read_text())["semantic_trace_v1"]["iterations"]
                if s["iteration"] == 1)
    raw = parse_claim_inventory_rows(slot["verifier_raw"]["raw_response"])
    observations = slot["post_processing"]["post_attribution_rows"]
    if args.control == "positive":
        draft = DRAFT
        raw = [{"claim_text": text, "anchor_quote": quote, "claim_type": "code" if text != quote else "factual",
                "section": "code_snippets" if text != quote else "technical_dive", "material": True,
                "specificity": "substantive"} for text, quote in POSITIVE + [(EXTERNAL, EXTERNAL), (COSINE, COSINE)]]
    state = {**state, "draft_markdown": draft, "evidence_contract": evidence_v2.V2}
    inventory = build_claim_inventory(run_id=run_id, iteration=1, draft_markdown=draft,
                                      raw_claims=raw, schema_version=2)
    roster = call_b_roster(inventory)
    if args.control == "negative" and len(roster) != 69:
        raise ValueError("negative_control_roster_mismatch")
    if args.control == "positive":
        by_claim = {r["claim"]: r for r in observations}
        observations = [by_claim[c["claim_text"]] if c["claim_text"] in (EXTERNAL, COSINE)
                        else {"claim": c["claim_text"], "claim_id": c["claim_id"],
                              "status": "unverified", "analysis_validity": "VALID",
                              "full_entailment": False, "support_spans": [], "blockers": [],
                              "reason_codes": []} for c in inventory["claims"]]
    state["claim_inventory"] = inventory
    budget = call_b_output_budget(len(roster))
    usage = None
    latency = None
    cost = None
    finish = None
    proof_count = len(evidence_v2.derive_proofs(state, inventory))
    estimate = (original["usage"]["prompt_tokens"] * DEEPSEEK_INPUT_COST_PER_M
                + budget * DEEPSEEK_OUTPUT_COST_PER_M) / 1_000_000
    require_safe_output("v2_control", draft, raw)
    if args.execute_paid:
        if (os.getenv("PUBLISH_TARGET", "") or os.getenv("GIT_PUSH_ENABLED", "").lower() != "false"
                or os.getenv("LANGSMITH_TRACING", "").lower() not in ("0", "false")
                or os.getenv("CONTENT_EVIDENCE_CONTRACT") != evidence_v2.V2):
            raise ValueError("require explicit V2, no-publish, tracing-off environment")
        from agent.release_identity import current_identity
        current_identity(evidence_v2.V2)
        if args.result_json is None or args.result_json.exists():
            raise ValueError("require new private result path")
        if DEEPSEEK_MODEL != original["returned_model"]:
            raise ValueError("configured model differs")
        # Reserve the one-shot result path before dispatch; a crash must not
        # silently authorize another request with this path.
        write_private_result(args.result_json, {"status": "reserved", "control": args.control})
        client = nodes._get_client()
        def transport(**kwargs):
            return client.chat.completions.create(**{k: v for k, v in kwargs.items() if v is not None},
                extra_body={"thinking": {"type": "disabled"}})
        result = analyze_semantic_evidence(
            request_id=original["request_id"], draft_text=draft, claims=roster,
            web_sources=state.get("web_sources"), kb_results=state.get("kb_results"),
            llm_call=transport, model=DEEPSEEK_MODEL, max_tokens=budget,
            system_prompt=Path("prompts/semantic_analyzer_system.md").read_text() + evidence_v2.CALL_B_PROMPT)
        usage, latency, finish = result.usage, result.latency_ms, result.finish_reason
        _, cost = nodes._journal_usage(usage)
        print(json.dumps({"provider_success": result.success, "finish_reason": finish,
                          "usage": usage, "estimated_cost_usd": cost, "latency_ms": latency,
                          "failure_kind": result.failure_kind}, sort_keys=True))
        if not result.success:
            return 1
        observations = result.grounding_report
    report = evidence_v2.compose(state, inventory, observations)
    state.update(grounding_report=report, verification_status="completed")
    state.pop("citation_plan", None)
    sem = nodes.semantic_verification_accepted(state)
    mat = nodes.material_policy_accepted(state)
    cite = nodes.citation_policy_accepted(state)
    valid = evidence_v2.valid_state(state)
    local_v = sum(r.get("evidence_authority") == "local" for r in report)
    local_bad = sum(r.get("evidence_authority") == "local_limitation" for r in report)
    expected = valid and (local_bad == 2 and not sem if args.control == "negative"
                          else local_v == 3 and sem and mat and cite)
    summary = {"control": args.control, "mode": "paid" if args.execute_paid else "offline",
               "claims": len(roster), "rows": len(report), "proof_candidates": proof_count,
               "local_verified": local_v, "local_limitations": local_bad, "identity_valid": valid,
               "semantic": sem, "material": mat, "citation": cite, "expected_outcome": expected,
               "budget": budget, "estimate_at_original_prompt_usage_usd": estimate,
               "usage": usage, "cost": cost, "finish": finish, "latency_ms": latency}
    print(json.dumps(summary, sort_keys=True))
    if args.execute_paid:
        detail = args.result_json.with_suffix(args.result_json.suffix + ".result.json")
        write_private_result(detail, {"summary": summary, "grounding_report": report})
    return 0 if expected else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"success": False, "error_class": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1)
