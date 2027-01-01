""""
agent/nodes.py
--------------
All node and edge functions for the content-agent pipeline.

Each node signature: (state: AgentState) -> dict
    Nodes return ONLY the keys they update.
    LangGraph merges the return dict into the existing state.
    Never return the full state — only the changes.

"""

import os
import json
import time
import copy
import hashlib
import secrets
import subprocess
from pathlib import Path
from openai import OpenAI, RateLimitError, APIConnectionError, APITimeoutError, InternalServerError
from dotenv import load_dotenv
from agent import workflow
from agent import anchor_recovery, evidence_v2, call_a, anchor_index, extraction_coverage
from agent.runtime_guardrails import (
    GuardrailViolation, require_safe_run_input, require_safe_evidence, screen_evidence,
    require_safe_output, require_safe_provider_response, safe_exception,
)
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
load_dotenv()

from agent.state import AgentState, DraftSections
from agent.reviewer_identity import (
    InvalidReviewerCredential,
    ReviewerConfigurationError,
    authenticate_reviewer,
    current_reviewer_id,
    current_reviewer_origin,
    current_review_id,
    approval_origin_valid,
    reviewer_context,
    test_auto_reviewer_id,
)
from agent.html_policy import (
    HTML_POLICY_VERSION,
    PolicyError,
    assemble_trusted_article,
    build_citation_items,
    normalize_citation_url,
    reassemble_from_body,
    render_citations_html,
    render_markdown_review_html,
    render_publication_markdown,
    sanitize_fragment,
    sha256_utf8,
)
from tools.web_search import web_search
from config import (
    DEEPSEEK_MODEL,
    DEEPSEEK_BASE_URL,
    DRAFT_TEMPERATURE,
    MAX_ITERATIONS,
    UVR_THRESHOLD,
    COST_GATE_USD,
    DEEPSEEK_INPUT_COST_PER_M,
    DEEPSEEK_OUTPUT_COST_PER_M,
    TAVILY_MIN_AVG_SCORE,
    LLM_TIMEOUT_S,
)
from observability.logger import get_logger
from observability.tracing import is_tracing_enabled
from agent.semantic_trace import (
    copy_trace,
    finish_output_diagnostic,
    new_output_diagnostic,
    record_draft,
    record_hitl_event,
    record_output_diagnostic,
    record_semantic_analyzer,
    record_verify,
)
from agent.semantic_analyzer.contract import (
    engine_compat_grounding_score,
)
from agent.semantic_analyzer.provider import (
    analyze_semantic_evidence, call_b_output_budget, call_b_length_retry_budget,
)
from agent.semantic_analyzer.contract import build_evidence_manifest
from agent import call_b_journal
from agent.claim_inventory import (
    build_claim_inventory,
    call_b_roster,
    eligible_claims,
    inventory_critical_failures,
    parse_claim_inventory_rows,
)
from agent.evidence_signoff import (  # noqa: E402 - load_dotenv precedes project imports
    EvidenceSignoffError, material_review_bundle, receipt_valid, validate_submission,
)
from agent.initial_html_equivalence import (  # noqa: E402 - load_dotenv precedes project imports
    assert_section_equivalent,
    receipt_for_article as initial_equivalence_receipt,
    receipt_valid as initial_equivalence_valid,
    source_identity as initial_source_identity,
    visible_key as initial_visible_key,
    content_key as initial_content_key,
)
from agent.material_policy import (
    MaterialPolicyResult,
    evaluate_material_policy,
    format_required_content_feedback,
    material_policy_passed,
    unknown_requirement_obligations,
)
from agent.citation_policy import (
    CitationPolicyResult,
    bibliography_items,
    build_evidence_registry,
    citation_policy_passed,
    evaluate_citation_policy,
    evidence_numbering,
    occurrence_marked_markdown,
    replace_rendered_occurrence_markers,
)
import html as html_module
import re
import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError

VERIFY_SYSTEM = Path("prompts/verify_system.md").read_text()  # historical; evals only
CLAIM_INVENTORY_SYSTEM = Path("prompts/claim_inventory_system.md").read_text()
CALL_A_COVERAGE_SYSTEM = Path("prompts/call_a_coverage_v1.md").read_text()
CLAIM_INVENTORY_MAX_TOKENS = 12_000
REFLECT_SYSTEM = Path("prompts/reflect_system.md").read_text()

# DeepSeek client
# Initialized once at module load. api_key read at call time (not cached at import)
# so that test_resilience.py invalid-key tests work correctly (Phase 3 lesson).

def _get_client() -> OpenAI:
    client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=DEEPSEEK_BASE_URL,
        timeout=LLM_TIMEOUT_S,
        max_retries=0,  # tenacity owns retries; SDK-internal retries would stack (3x2=6 attempts)
    )
    return client


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((
        RateLimitError,
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
    )),
    reraise=True,
)

def _llm_call(client: OpenAI, **kwargs):
    """
    Thin retry wrapper around client.chat.completions.create().

    Retries up to 3 times on transient errors only:
        RateLimitError     — 429, back off and retry
        APIConnectionError — network failure, retry
        APITimeoutError    — request timed out, retry
        InternalServerError — 500, server-side transient, retry

    Does NOT retry:
        AuthenticationError — wrong API key, will never succeed
        BadRequestError     — malformed prompt, will never succeed

    reraise=True: after 3 failures the original exception propagates to
    main.py's crash handler, which writes telemetry and re-raises.

    Wait schedule: 2s → 4s → 8s (capped at 10s). Max total wait: ~14s.
    """
    require_safe_output("provider_request", kwargs.get("messages"))
    response = client.chat.completions.create(**kwargs)
    if is_tracing_enabled() and response.usage is not None:
        _attach_usage_to_current_run(response.usage)
    return response


def _attach_usage_to_current_run(usage) -> None:
    """Layer DeepSeek's actual per-token price (DEEPSEEK_INPUT_COST_PER_M /
    DEEPSEEK_OUTPUT_COST_PER_M) onto the current LangSmith run's usage_metadata.
    Capture numeric usage and estimated cost without wrapping the raw provider SDK."""
    from langsmith.run_helpers import get_current_run_tree

    run = get_current_run_tree()
    if run is None:
        return
    existing = (run.metadata or {}).get("usage_metadata") or {}
    run.metadata["usage_metadata"] = {
        **existing,
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "total_cost": _cost(usage),
    }



def _load_system_prompt() -> str:
    """Load draft system prompt from prompts/draft_system.md."""
    prompt_path = Path("prompts/draft_system.md")
    if not prompt_path.exists():
        raise FileNotFoundError(f"Draft system prompt not found at {prompt_path}")

    # Strip the comment header lines (lines starting with #) before the actual prompt
    lines = prompt_path.read_text(encoding="utf-8").splitlines()
    content_lines = [l for l in lines if not l.startswith("#")]
    return "\n".join(content_lines).strip()


def _extract_json_array(raw: str) -> list:
    """
    Tolerant JSON-array extraction for verifier output.

    Layer 1: strip code fences, json.loads (the original path).
    Layer 2: slice from first '[' to last ']' and parse — recovers outputs
             with preamble/postamble text around a valid array.
    Raises ValueError/JSONDecodeError if no array can be recovered.

    Parsing robustness only — does NOT touch the verify rubric. Any change
    here must re-pass evals/verifier_golden_test.py (>=11/12, >=10/12).
    """
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("```")[1]
        if s.startswith("json"):
            s = s[4:]
        s = s.strip()
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    start, end = s.find("["), s.rfind("]")
    if start != -1 and end > start:
        parsed = json.loads(s[start:end + 1])
        if isinstance(parsed, list):
            return parsed
    raise ValueError("no JSON array found in verifier output")


class _VerifierVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    source_url: str | None
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["verified", "weak", "unverified"]
    specificity: Literal["substantive", "generic"]


def _parse_verifier_verdicts(raw: str, *, expected_count: int | None = None) -> list[dict]:
    """Strictly parse verifier output; malformed or incomplete results fail loudly."""
    items = _extract_json_array(raw)
    if expected_count is not None and len(items) != expected_count:
        raise ValueError(f"expected {expected_count} verifier verdict(s), got {len(items)}")
    return [_VerifierVerdict.model_validate(item).model_dump() for item in items]


def _cost(usage) -> float:
    """Compute DeepSeek API cost from a usage object."""
    return (
        usage.prompt_tokens / 1_000_000 * DEEPSEEK_INPUT_COST_PER_M
        +
        usage.completion_tokens / 1_000_000 * DEEPSEEK_OUTPUT_COST_PER_M
    )


def _draft_total_tokens(usage) -> tuple[int, str]:
    """Use the provider total, or the exact sum of two valid component counts."""
    total = getattr(usage, "total_tokens", None)
    if type(total) is int and total >= 0:
        return total, "provider"
    if total is not None:
        raise ValueError("invalid draft total token count")
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    if (type(prompt) is int and prompt >= 0
            and type(completion) is int and completion >= 0):
        return prompt + completion, "component_sum"
    raise ValueError("incomplete draft token usage")


def _cost_from_usage(usage) -> float:
    """Compute cost from OpenAI usage object or analyzer transport dict."""
    if usage is None:
        return 0.0
    if isinstance(usage, dict):
        return (
            int(usage.get("prompt_tokens") or 0) / 1_000_000 * DEEPSEEK_INPUT_COST_PER_M
            + int(usage.get("completion_tokens") or 0) / 1_000_000 * DEEPSEEK_OUTPUT_COST_PER_M
        )
    return _cost(usage)


def _usage_total_tokens(usage) -> int:
    if usage is None:
        return 0
    if isinstance(usage, dict):
        return int(usage.get("total_tokens") or 0)
    return int(getattr(usage, "total_tokens", 0) or 0)


def _journal_usage(usage: dict | None) -> tuple[int | None, float | None]:
    """Only complete provider usage is known; missing fields are never zero."""
    if not isinstance(usage, dict):
        return None, None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if type(prompt) is not int or prompt < 0 or type(completion) is not int or completion < 0:
        return None, None
    if total is None:
        total = prompt + completion
    if type(total) is not int or total < 0:
        return None, None
    cost = (prompt / 1_000_000 * DEEPSEEK_INPUT_COST_PER_M
            + completion / 1_000_000 * DEEPSEEK_OUTPUT_COST_PER_M)
    return total, cost


def _journal_recovery_update(state: AgentState, verify_key: str) -> dict:
    """Fail closed on replay; reconcile only journaled known usage once."""
    rows = [call_b_journal.lookup(state["run_id"], "initial", verify_key)]
    retry = call_b_journal.lookup(state["run_id"], "retry")
    if retry is not None and retry["verify_key"] == verify_key:
        rows.append(retry)
    rows = [row for row in rows if row is not None]
    accounted = set(state.get("call_b_accounted_requests") or [])
    known_tokens = 0
    known_cost = 0.0
    unknown = state.get("provider_usage_status") == "unknown"
    for row in rows:
        if row["kind"] == "initial" and row["request_id"] + ":call_a" not in accounted:
            if row["call_a_tokens"] is None or row["call_a_cost_usd"] is None:
                unknown = True
            else:
                known_tokens += row["call_a_tokens"]
                known_cost += row["call_a_cost_usd"]
            accounted.add(row["request_id"] + ":call_a")
        if row["request_id"] + ":" + row["kind"] not in accounted:
            if (row["usage_status"] == "known" and row["total_tokens"] is not None
                    and row["estimated_cost_usd"] is not None):
                known_tokens += row["total_tokens"]
                known_cost += row["estimated_cost_usd"]
            else:
                unknown = True
            accounted.add(row["request_id"] + ":" + row["kind"])
    return {
        "grounding_report": [],
        "grounding_score": 0.0,
        "verification_status": "verification_error",
        "provider_usage_status": "unknown" if unknown else "known",
        "total_tokens": state.get("total_tokens", 0) + known_tokens,
        "total_cost_usd": state.get("total_cost_usd", 0.0) + known_cost,
        "call_b_accounted_requests": sorted(accounted),
        "error_log": [*(state.get("error_log") or []),
                      f"[verify] durable_call_b_replay_terminal run_id={state['run_id']} "
                      f"provider_outcome=UNKNOWN usage={'UNKNOWN' if unknown else 'known'}"],
        **workflow.terminal("execution_failed", "Call B outcome cannot be safely replayed."),
    }

def _assemble_markdown(topic: str, sections: DraftSections) -> str:
    """
    Combine DraftSections into a single markdown string.
    Used by verify_node and reflect_node for full-text analysis.
    """
    return (
        f"# {topic}\n\n"
        f"## Problem Framing\n{sections['problem_framing']}\n\n"
        f"## Technical Deep-Dive\n{sections['technical_dive']}\n\n"
        f"## Code\n{sections['code_snippets']}\n\n"
        f"## Takeaways\n{sections['takeaways']}\n"
    )


# Nodes
# Draft Node

def draft_node(state: AgentState) -> dict:
    """
    Generate the structured article draft using DeepSeek.

    Input state keys used:
        topic, series_context, card_id, hitl_feedback (if revision loop),
        iterations, total_tokens, total_cost_usd, latency_ms

    What happens inside:
        1. Builds user message from topic + series context + optional HITL feedback
        2. Calls DeepSeek with draft_system.md as system prompt
        3. Parses JSON response into DraftSections TypedDict
        4. Assembles draft_markdown from sections
        5. Tracks tokens, cost, latency

    Output keys returned:
        draft_sections, draft_markdown, iterations,
        total_tokens, total_cost_usd, latency_ms

    Failure modes:
        - DeepSeek returns malformed JSON: fallback DraftSections with error message
        - API timeout or rate limit: existing transport retries, then execution failure
        - Cost/episode allowance: enforced by the production graph draft wrapper
    """
    require_safe_run_input(state)
    require_safe_evidence(state)
    log = get_logger("draft_node")
    t_start = time.time()
    workflow.mark_draft_failure_phase("client_prompt_initialization")
    client = _get_client()
    system_prompt = _load_system_prompt()
    if evidence_v2.contract(state) == evidence_v2.V2:
        system_prompt += evidence_v2.PROMPT
    workflow.mark_draft_failure_phase("source_context_construction")

    # Build user message
    feedback_block = ""
    if state.get("hitl_feedback"):
        feedback_block = f"\n\nREVISION FEEDBACK FROM HUMAN REVIEWER:\n{state['hitl_feedback']}\nAddress this feedback specifically in the new draft."

    # Grounding-report feedback on revision (M4 PASS, locked 2026-06-11):
    # every revision pass feeds the previous iteration's unverified claims back
    # with ground/generalize/cut instructions. Evidence: M4 (18 runs, frozen
    # cache) — Multi-Agent UVR2 0.230 vs control 0.341 with no SV loss; the
    # blind re-roll control regressed UVR on 2/3 topics. Fires on both the
    # reflect-loop and HITL-feedback revision paths (iterations >= 1 in both).
    # Field name m4_feedback_claims kept deliberately for telemetry continuity:
    # it still counts UNVERIFIED claims only. Phase 4 Slice 1 adds a separate
    # targeted block for blocker-bearing rows (weak OR unverified) carrying the
    # exact claim, status, blocker kind/explanation, and adverse/supporting
    # evidence quotes, so the drafter knows WHAT to repair and WHY.
    m4_feedback_claims = 0
    grounding_feedback_block = ""
    blocker_obligations: list[dict] = []
    if state.get("iterations", 0) >= 1 and state.get("grounding_report"):
        unverified_claims = [
            (r.get("claim") or "").strip()
            for r in state["grounding_report"]
            if r.get("status") == "unverified" and (r.get("claim") or "").strip()
        ]
        if unverified_claims:
            m4_feedback_claims = len(unverified_claims)
            claims_list = "\n".join(f"- {c}" for c in unverified_claims)
            grounding_feedback_block = (
                "\n\nREVISION — GROUNDING REPORT FEEDBACK:\n"
                "Your previous draft contained the following claims that could NOT "
                "be verified against the provided sources:\n"
                f"{claims_list}\n\n"
                "For EACH claim above, do exactly one of the following in the new draft:\n"
                "1. GROUND IT: keep it only if one of the GROUNDING SOURCES below "
                "actually contains that specific detail.\n"
                "2. GENERALIZE IT: replace it with a general statement that drops the "
                "unsourceable specifics (figures, names, mechanisms).\n"
                "3. CUT IT: remove it entirely if it adds little.\n"
                "Do NOT invent new specific claims to replace them. Keep all other "
                "content — especially specific claims that WERE verifiable — intact."
            )
        blocker_block, blocker_obligations = _format_semantic_blocker_feedback(
            state["grounding_report"]
        )
        grounding_feedback_block += blocker_block
        # Phase 4 Slice 2B: targeted material / required-content feedback. Only
        # repairable failures (revision_required) emit a block; UNKNOWN
        # materiality and integrity failures terminate, rather than revising, so
        # they do NOT produce draft feedback (no stochastic retry-to-green).
        material_feedback = format_required_content_feedback(
            material_policy_result(state)
        )
        if material_feedback:
            grounding_feedback_block += "\n\n" + material_feedback


    source_block = ""
    if state.get("web_sources") or state.get("kb_results"):
        web_sources = state.get("web_sources", []) or []
        kb_results = state.get("kb_results", []) or []
        if web_sources or kb_results:
            from agent.qualified_rag import build_drafter_kb_context, is_qualified_kb

            web_context = _build_web_source_context(web_sources[:6])
            if is_qualified_kb(kb_results):
                kb_context = build_drafter_kb_context(kb_results)
            else:
                kb_context = _build_legacy_kb_source_context(kb_results[:3])
            source_context = (
                "\n\n".join(part for part in (web_context, kb_context) if part)
                or "No sources available."
            )
            source_block = (
                "\n\nGROUNDING SOURCES (retrieved for this topic):\n"
                f"{source_context}\n\n"
                "Use these sources to make SPECIFIC, substantive technical claims — mechanisms, "
                "conditions, tradeoffs, failure modes, concrete details — but ONLY where a source "
                "actually contains that specific detail. For well-known background NOT covered by "
                "these sources, state it in general terms and do NOT attach specific figures, names, "
                "or mechanisms you cannot source. When choosing between a specific claim you cannot "
                "source and a general statement you can support, choose the general one. Do NOT "
                "extrapolate or combine sources into new specific claims they do not individually support."
            )

    user_message = f"""Write a technical article for The Machinist on the following topic.

                        Topic: {state['topic']}
                        Card ID: {state['card_id']}
                        Series context: {state['series_context']}

                        This article will be published on themachinist.org under the Learning Log section.
                        The audience is engineers learning ML and agentic AI — they are smart but new to this specific topic.
                        {feedback_block}
                        {grounding_feedback_block}
                        {source_block}

                        Return ONLY the JSON object as specified in your instructions. No markdown wrapper."""


    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    if grounding_feedback_block:
        log.info("draft.grounding_feedback_injected", run_id=state["run_id"],
                 claims=m4_feedback_claims,
                 blocker_obligations=len(blocker_obligations),
                 block_chars=len(grounding_feedback_block),
                 in_user_message=grounding_feedback_block in user_message)

    workflow.mark_draft_failure_phase("provider_request")
    response = _llm_call(
        client,
        model=DEEPSEEK_MODEL,
        messages=messages,
        temperature=DRAFT_TEMPERATURE,
        max_tokens=4000,
        extra_body={"thinking": {"type": "disabled"}},
    )
    workflow.mark_draft_failure_phase("provider_response_handling")
    try:
        require_safe_provider_response(response)
    except GuardrailViolation:
        return {
            "draft_status": "invalid",
            "total_tokens": state.get("total_tokens", 0) + _draft_total_tokens(response.usage)[0],
            "total_cost_usd": state.get("total_cost_usd", 0) + _cost(response.usage),
            **workflow.terminal("policy_blocked", "Provider output rejected by privacy guardrail."),
        }
    diagnostic = new_output_diagnostic(
        stage="draft", iteration=state.get("iterations", 0) + 1,
        quality_episode=state.get("quality_episode"),
        quality_attempt=(state["quality_attempts"] + 1 if isinstance(state.get("quality_attempts"), int) else None),
        requested_model=DEEPSEEK_MODEL, temperature=DRAFT_TEMPERATURE,
        max_tokens=4000, response_format=None, response=response,
    )
    workflow.mark_draft_response_diagnostic(diagnostic)

    latency = int((time.time() - t_start) * 1000)
    run_cost = _cost(response.usage)
    accounted_tokens, token_source = _draft_total_tokens(response.usage)
    diagnostic["usage"]["accounted_total_tokens"] = accounted_tokens
    diagnostic["usage"]["total_tokens_source"] = token_source

    # Parse JSON response
    raw = response.choices[0].message.content.strip()

    # Strip markdown code fences if model wraps JSON anyway
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    workflow.mark_draft_failure_phase("json_parsing_validation")
    parse_error = None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict) or not all(
            isinstance(parsed.get(k), str) and parsed[k].strip()
            for k in ("problem_framing", "technical_dive", "code_snippets", "takeaways")
        ):
            raise ValueError("draft must contain four nonempty string sections")
        draft_status = "valid"
        sections: DraftSections = {
            "problem_framing": parsed.get("problem_framing", ""),
            "technical_dive": parsed.get("technical_dive", ""),
            "code_snippets": parsed.get("code_snippets", ""),
            "takeaways": parsed.get("takeaways", ""),
        }

    except (json.JSONDecodeError, ValueError) as e:
        parse_error = e
        draft_status = "invalid"
        sections: DraftSections = {
            "problem_framing": "",
            "technical_dive": "",
            "code_snippets": "",
            "takeaways": "",
        }
    finish_output_diagnostic(diagnostic, raw, parse_error)
    if diagnostic["response"]["finish_reason"] == "length":
        draft_status = "invalid"
    if draft_status == "invalid":
        reason = "parse_failed" if parse_error is not None else "provider_length"
        diagnostic["rejection"] = {
            "reason": reason,
            "failure_phase": "json_parsing_validation" if parse_error else "provider_response_handling",
            "exception_class": type(parse_error).__name__ if parse_error else None,
            "run_id": state["run_id"],
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        content_identity = diagnostic["content"]["original"]
        log.error(
            "draft.parse_failed" if parse_error is not None else "draft.length_rejected",
            run_id=state["run_id"], failure_phase=diagnostic["rejection"]["failure_phase"],
            error_class=diagnostic["rejection"]["exception_class"],
            response_length=content_identity["length"],
            response_sha256=content_identity["sha256"],
            finish_reason=diagnostic["response"]["finish_reason"],
            usage=diagnostic["usage"],
        )
        sections = {key: "" for key in (
            "problem_framing", "technical_dive", "code_snippets", "takeaways",
        )}

    workflow.mark_draft_failure_phase("post_response_accounting_telemetry")
    # Rejected provider text is never a draft or a reconstructable trace body.
    draft_markdown = _assemble_markdown(state['topic'], sections) if draft_status == "valid" else ""

    # Merge latency into existing latency dict
    existing_latency = state.get("latency_ms", {})
    existing_latency["draft"] = latency

    iteration = state.get("iterations", 0) + 1
    revision_linkage = None
    if state.get("iterations", 0) >= 1:
        targeted = [
            (r.get("claim") or "").strip()
            for r in (state.get("grounding_report") or [])
            if r.get("status") == "unverified" and (r.get("claim") or "").strip()
        ]
        revision_linkage = {
            "source_iteration": state.get("iterations", 0),
            "next_iteration": iteration,
            "targeted_unverified_claims": targeted,
            "semantic_obligations": blocker_obligations,
            "grounding_feedback_block": grounding_feedback_block,
            "hitl_feedback": state.get("hitl_feedback"),
        }
    trace = copy_trace(state)
    record_draft(
        trace,
        iteration=iteration,
        draft_markdown=draft_markdown,
        revision_linkage=revision_linkage,
    )
    record_output_diagnostic(trace, iteration=iteration, diagnostic=diagnostic)

    log.info(
        "draft.complete",
        run_id=state["run_id"],
        tokens=accounted_tokens,
        cost=round(run_cost, 5),
        latency_ms=latency,
        sections_count=len([v for v in sections.values() if v])
    )

    return {
        "draft_sections": sections,
        "draft_status": draft_status,
        "draft_markdown": draft_markdown,
        "m4_feedback_claims": m4_feedback_claims,
        "iterations": iteration,
        "total_tokens": state.get("total_tokens", 0) + accounted_tokens,
        "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
        "latency_ms": existing_latency,
        "semantic_trace": trace,
    }

def retrieve_node(state: AgentState) -> dict:
    """
        Retrieve supporting sources from web (Tavily) and local KB (ChromaDB).

        Input state keys used:
            topic, draft_markdown, latency_ms

        What happens inside:
            1. Generates 3 targeted search queries from the topic
            2. Runs each query through Tavily web search (5 results each, deduped)
            3. Queries ChromaDB KB with topic + key terms
            4. Returns combined results

        Why 3 queries instead of 1:
            A single query on "Linear & Logistic Regression" returns mostly intro articles.
            Three targeted queries (intuition, failure modes, production use) return
            more diverse, deeper sources — better grounding coverage.

        Output keys returned:
            web_sources, kb_results, latency_ms

        Failure modes:
            - Tavily returns 0 results: web_sources = [] — verify_node handles this
            - KB is empty: kb_results = [] — verify_node handles this
            - Both empty: draft proceeds to HITL with a low grounding score — human sees it
            - Tavily rate limit: web_search() returns [] and logs, does not crash
    """
    log = get_logger("retrieve_node")

    t_start = time.time()

    try:
        require_safe_run_input(state)
        require_safe_output("retrieval_preview", state.get("draft_sections", {}).get("problem_framing"))
    except GuardrailViolation:
        return workflow.terminal("policy_blocked", "Input rejected by runtime guardrail.")
    topic = state["topic"]

    # Generate targeted search queries
    # Why hardcoded patterns instead of LLM-generated queries?
    # Speed and cost. LLM query generation adds a full round-trip for marginal gain.
    # These three angles cover 90% of what the verify_node needs.


    queries = [
        f"{topic} explained technical",
        f"{topic} failure modes limitations production",
        f"{topic} implementation Python example",
    ]

    # Web search - deduplicate by URL across all queries
    seen_urls = set()
    web_sources = []
    excluded_count = 0

    # Declare before the first loop so Tavily errors can be captured there too
    new_error_log = list(state.get("error_log", []))


    for query in queries:
        try:
            results = web_search(query, max_results=5)
        except Exception as e:
            new_error_log.append(f"[retrieve] Tavily error: {safe_exception(e)}")
            log.warning("retrieve.tavily_error",
                        run_id=state["run_id"], error=safe_exception(e))
            continue

        safe_results = screen_evidence(results, kind="web")
        excluded_count += len(results) - len(safe_results)
        for r in safe_results:
            if r["url"] not in seen_urls:
                seen_urls.add(r["url"])
                web_sources.append(r)

    # Source quality gate: force cache bypass if first-pass sources are sparse OR low-scoring.
    # COUNT check (< 3): catches empty/near-empty returns.
    # SCORE check (avg < TAVILY_MIN_AVG_SCORE): catches the stale-cache case where the
    #   cache has entries (bypassing the count check) but they are off-topic or outdated.
    #   Confirmed by benchmark 20260604: Topic 1 retrieve=118ms (cache hit), grounding=0.636;
    #   Topics 2 & 3 retrieve=6000ms+ (live), grounding=0.86+.
    # A second pass with force_refresh=True overwrites the cache entry with fresh results.

    avg_score = (
        sum(r.get("score", 0.0) for r in web_sources) / len(web_sources)
        if web_sources else 0.0
    )
    needs_refresh = len(web_sources) < 3 or avg_score < TAVILY_MIN_AVG_SCORE


    if needs_refresh:
        refresh_reason = (
            f"count={len(web_sources)}" if len(web_sources) < 3
            else f"avg_score={round(avg_score, 3)} < {TAVILY_MIN_AVG_SCORE}"
        )
        log.warning("retrieve.low_quality_sources",
                    run_id=state["run_id"],
                    count=len(web_sources),
                    avg_score=round(avg_score, 3),
                    reason=refresh_reason,
                    action="forcing_refresh")

        web_sources = []
        seen_urls = set()
        for query in queries:
            try:
                results = web_search(query, max_results=5, force_refresh=True)
            except Exception as e:
                new_error_log.append(
                    f"[retrieve] Tavily force_refresh error: {safe_exception(e)}"
                )
                log.warning("retrieve.tavily_refresh_error",
                            run_id=state["run_id"], error=safe_exception(e))
                continue

            safe_results = screen_evidence(results, kind="web")
            excluded_count += len(results) - len(safe_results)
            for r in safe_results:
                if r["url"] not in seen_urls:
                    seen_urls.add(r["url"])
                    web_sources.append(r)

        new_error_log.append(
            f"retrieve: low quality sources on first pass ({refresh_reason}), "
            f"forced refresh — post-refresh count={len(web_sources)}"
        )
    # Sort by Tavily relevance score descending, then keep top 10
    web_sources.sort(key=lambda x: x.get("score", 0), reverse=True)
    web_sources = web_sources[:10]

    t_web = int((time.time() - t_start) * 1000)

    # KB query — use topic + first 100 chars of problem_framing for richer context
    problem_framing_preview = state.get("draft_sections", {}).get("problem_framing", "")[:100]
    kb_query = f"{topic} {problem_framing_preview}".strip()
    require_safe_output("kb_query", kb_query)
    from agent.kb_backend import retrieve_kb

    qualified = retrieve_kb(kb_query, n_seeds=5)
    kb_results = screen_evidence(qualified["kb_results"], kind="kb")
    excluded_count += len(qualified["kb_results"]) - len(kb_results)
    # Recheck the actual combined sequence after deduplication/ranking, before
    # evidence IDs or graph state are assigned. Accepted objects stay untouched.
    combined = screen_evidence(web_sources + kb_results, kind="final")
    keep = {id(row) for row in combined}
    excluded_count += len(web_sources) + len(kb_results) - len(combined)
    web_sources = [row for row in web_sources if id(row) in keep]
    kb_results = [row for row in kb_results if id(row) in keep]

    latency = int((time.time() - t_start) * 1000)
    existing_latency = state.get("latency_ms", {})
    existing_latency["retrieve"] = latency
    existing_latency["retrieve_web"] = t_web
    existing_latency["retrieve_kb"] = latency - t_web

    log.info(
        "retrieve.complete",
        run_id=state["run_id"],
        web_sources=len(web_sources),
        kb_results=len(kb_results),
        guardrail_excluded_count=excluded_count,
        kb_backend=qualified.get("kb_backend"),
        collection_name=qualified.get("collection_name"),
        qdrant_reads=qualified.get("qdrant_reads", 0),
        latency_ms=latency,
    )


    return {
        "web_sources": web_sources,
        "kb_results": kb_results,
        "latency_ms": existing_latency,
        "error_log": new_error_log,
        **(workflow.terminal("terminal_quality_exhausted")
           if excluded_count and not web_sources and not kb_results else {}),
    }


def _build_web_source_context(web_sources: list) -> str:
    """Format web sources for draft grounding (unchanged Tavily truncation)."""

    WEB_CHARS = 1500
    parts = []
    for source in web_sources[:5]:
        parts.append(f"[WEB] {source['url']}\n{source['content'][:WEB_CHARS]}")
    return "\n\n".join(parts)


def _build_legacy_kb_source_context(kb_results: list) -> str:
    """Legacy KB clip path retained only for non-qualified fallback states."""

    KB_CHARS = 2000
    parts = []
    for item in kb_results[:5]:
        parts.append(f"[KB] {item['source']}\n{item['text'][:KB_CHARS]}")
    return "\n\n".join(parts)


def _build_source_context(web_sources: list, kb_results: list) -> str:
    """Format sources into a compact string (verify / legacy paths)."""

    from agent.qualified_rag import build_drafter_kb_context, is_qualified_kb

    web_context = _build_web_source_context(web_sources)
    if is_qualified_kb(kb_results):
        kb_context = build_drafter_kb_context(kb_results)
    else:
        kb_context = _build_legacy_kb_source_context(kb_results)
    return (
        "\n\n".join(part for part in (web_context, kb_context) if part)
        or "No sources available."
    )

def _build_citations(grounding_report: list, web_sources: list, kb_results: list | None = None) -> str:
    """Trusted citation HTML. Verifier strings are not URL authority."""
    items = build_citation_items(grounding_report, web_sources, kb_results)
    return render_citations_html(items)


def _citations_html_for_state(state: AgentState) -> str:
    """Bibliography for the current artifact.

    When a claim inventory is present, Slice 2c cited-only bibliography is
    authoritative (no retrieved-source stuffing). Pre-2A / hand-built states
    keep the historical grounding_report path.
    """
    if state.get("claim_inventory") is None:
        return _build_citations(
            state.get("grounding_report", []),
            state.get("web_sources", []),
            state.get("kb_results", []),
        )
    result = evaluate_citation_policy(state=state)
    items = bibliography_items(sorted(result.attached_evidence_ids), build_evidence_registry(state))
    if not items:
        items = bibliography_items(sorted(result.required_evidence_ids), build_evidence_registry(state))
    return render_citations_html(items)


def _capture_remote_main_sha() -> str | None:
    """Read the selected remote's live main parent when remote publish is enabled.

    This deliberately does not fall back to a local tracking ref or local main:
    either the approved parent came from the selected remote or the later local
    merge must fail closed.
    """
    if os.environ.get("GIT_PUSH_ENABLED", "false").lower() != "true":
        return None

    from agent.publish_target import evaluate_publish_target
    from config import THEMACHINIST_REPO_PATH

    repo_path = Path(THEMACHINIST_REPO_PATH).resolve()
    decision = evaluate_publish_target(
        repo_path=str(repo_path),
        require_push_enabled=True,
    )
    if not decision.allowed:
        raise RuntimeError(f"publish target denied: {decision.reason}")

    remote = os.environ.get("PUBLISH_REMOTE", "origin")
    try:
        proc = subprocess.run(
            ["git", "ls-remote", remote, "refs/heads/main"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"could not read remote main: {safe_exception(exc)}") from exc
    if proc.returncode != 0:
        raise RuntimeError("git ls-remote failed")

    line = (proc.stdout or "").splitlines()[0] if proc.stdout else ""
    parts = line.split()
    if len(parts) != 2 or parts[1] != "refs/heads/main" or not re.fullmatch(r"[0-9a-f]{40}", parts[0]):
        raise RuntimeError("could not read a valid remote main SHA")
    return parts[0]


def _atomic_write_utf8(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _deduplicate_grounding_report(
    report: list[dict],
    run_id: str,
    dropped_out: list | None = None,
) -> list[dict]:
    """
    Remove near-exact duplicate claims from grounding_report.

    Uses difflib.SequenceMatcher (stdlib, no dependency) at threshold 0.85.
    Keeps the first occurrence; discards subsequent near-exact duplicates.

    Threshold rationale:
        - Known duplicate pair (STFT recommendation): ratio = 0.851  → caught
        - Known false-positive tests (different claims): ratio ≤ 0.53 → safe
        - Pair 1 (frequency resolution, semantic duplicate): ratio = 0.41
          → NOT caught by code; handled by verify_system.md instruction instead.
          Lowering threshold below 0.55 to catch it risks merging distinct claims.

    Evidence: FFT benchmark 2026-06-05 showed 2 duplicate pairs inflating
    unverified count. All verified benchmarks showed 0 false-positive merges
    at this threshold.
    """
    import difflib
    log = get_logger("verify_node")

    seen: list[str] = []
    unique: list[dict] = []
    dropped = 0

    for entry in report:
        claim_text = (entry.get("claim") or "").lower().strip()
        if not claim_text:
            if dropped_out is not None:
                dropped_out.append({
                    "row": copy.deepcopy(entry),
                    "reason": "empty_claim",
                    "matched_claim": None,
                })
            continue
        matched = None
        for seen_claim in seen:
            if difflib.SequenceMatcher(None, claim_text, seen_claim).ratio() >= 0.85:
                matched = seen_claim
                break
        if matched is not None:
            dropped += 1
            if dropped_out is not None:
                dropped_out.append({
                    "row": copy.deepcopy(entry),
                    "reason": "near_duplicate",
                    "matched_claim": matched,
                })
        else:
            seen.append(claim_text)
            unique.append(entry)

    if dropped:
        log.info("verify.dedup", run_id=run_id, dropped=dropped,
                 before=len(report), after=len(unique))

    return unique



def _resolve_attributions(report: list[dict], web_sources: list, kb_results: list) -> list[dict]:
    """
       Annotate each grounding_report entry with resolved attribution (M5).

       The verifier's source_url is free text — never validated against the actual
       retrieved set until now. This resolves it post-hoc, with ZERO change to the
       verify prompt or source context (no metric re-baseline).

       Adds to each entry:
           source_kind: "web" | "kb" | "none" | "unresolved"
               none       = verifier attached no source (expected for unverified)
               unresolved = verifier emitted a source_url not in the retrieved set
                            (hallucinated attribution — a signal, not silently passed)
           source_ref:  canonical URL (web) or "kb:<file>" (kb); null otherwise
           kb_chunk_candidates: chunk_index list for the matched KB file (kb only) —
               exact-chunk disambiguation is deferred to M5b (requires verifier-
               visible source tagging, which re-baselines metrics).

       Web matching uses html_policy.normalize_citation_url only: scheme/host
       case folding, IDNA, default port 443, empty path → `/`, exact path and
       query, no fragment. Trailing-slash and path-case differences do not match.
       """
    web_index: dict[str, str] = {}
    for source in web_sources:
        key = normalize_citation_url(str(source.get("url") or ""))
        if key:
            web_index[key] = key
    kb_index: dict[str, list[int]] = {}
    for k in kb_results:
        kb_index.setdefault(k.get("source", "unknown"), []).append(k.get("chunk_index", 0))

    def _kb_key(name: str) -> str:
        return (name or "").strip().lower()

    for entry in report:
        su = entry.get("source_url")
        if not su:
            entry["source_kind"] = "none"
            entry["source_ref"] = None
            continue
        web_key = normalize_citation_url(str(su))
        if web_key and web_key in web_index:
            entry["source_kind"] = "web"
            entry["source_ref"] = web_index[web_key]
            continue
        nsu = _kb_key(str(su))
        kb_match = next(
            (src for src in kb_index if nsu == _kb_key(src) or _kb_key(src) in nsu or nsu in _kb_key(src)),
            None,
        )
        if kb_match:
            entry["source_kind"] = "kb"
            entry["source_ref"] = f"kb:{kb_match}"
            entry["kb_chunk_candidates"] = sorted(set(kb_index[kb_match]))
            continue
        entry["source_kind"] = "unresolved"
        entry["source_ref"] = None

    return report


# NODE: verify_node

def _verify_request_id(state: AgentState) -> str:
    return f"{state['run_id']}:{state.get('iterations', 0)}:verify"


def _claim_inventory_user_message(state: AgentState, draft_markdown: str) -> str:
    """Call-A (claim inventory + materiality) user message.

    The extractor sees the exact current draft plus topic/brief/card context
    needed to classify relevance and materiality — and NO evidence/sources, so
    retrieval cannot influence what is extracted as a claim."""
    requirements = state.get("brief_requirements") or []
    req_block = json.dumps(requirements, ensure_ascii=True) if requirements else "none provided"
    return (
        f"Topic: {state['topic']}\n"
        f"Card ID: {state['card_id']}\n"
        f"Series context: {state.get('series_context', '')}\n"
        f"Brief requirements (JSON): {req_block}\n\n"
        f"Draft (exact current version) to inventory:\n{draft_markdown}\n\n"
        "Return ONLY the JSON array specified in your instructions."
    )


def _specificity_by_claim_id_from_inventory(inventory: dict | None) -> dict[str, str]:
    """Descriptive metadata from Call A — not semantic authority."""
    return {
        claim["claim_id"]: claim.get("specificity", "generic")
        for claim in (inventory or {}).get("claims", [])
    }


def _attach_inventory_fields(grounding_report: list[dict], inventory: dict | None) -> None:
    """Copy descriptive inventory fields onto grounding rows (audit/UI only —
    no effect on status derivation, which the engine owns)."""
    by_id = {c["claim_id"]: c for c in (inventory or {}).get("claims", [])}
    for row in grounding_report:
        claim = by_id.get(row.get("claim_id"))
        if not claim:
            continue
        row["material"] = claim.get("material")
        row["claim_type"] = claim.get("claim_type")
        row["section"] = claim.get("section")
        row["anchor_quote"] = claim.get("anchor_quote")
        row["occurrences"] = copy.deepcopy(claim.get("occurrences") or [])
        row["requires_citation"] = claim.get("requires_citation")


def _order_grounding_report_by_draft(grounding_report: list[dict], inventory: dict | None) -> list[dict]:
    """Restore draft/document order for review output.

    The status engine iterates claim_ids in sorted order; with content-derived
    hash IDs that is no longer document order. Reordering rows is presentation
    only — statuses and content are untouched."""
    order = {c["claim_id"]: i for i, c in enumerate((inventory or {}).get("claims", []))}
    return sorted(
        grounding_report,
        key=lambda r: order.get(r.get("claim_id"), len(order)),
    )


def _attach_specificity(grounding_report: list[dict], specificity_by_id: dict[str, str]) -> None:
    for row in grounding_report:
        row["specificity"] = specificity_by_id.get(row.get("claim_id"), "generic")


def _make_semantic_llm_transport(client: OpenAI):
    """Inject production ``_llm_call`` into the Slice-2 analyzer adapter."""

    def transport(
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, str] | None = None,
    ):
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        return _llm_call(client, **kwargs)

    return transport


def _append_verify_iteration_metrics(
    state: AgentState,
    *,
    grounding_report: list[dict],
    verification_status: str,
    grounding_score: float,
    claim_inventory: dict | None = None,
) -> list[dict]:
    n_verified = sum(1 for r in grounding_report if r.get("status") == "verified")
    n_weak = sum(1 for r in grounding_report if r.get("status") == "weak")
    n_unverified = sum(1 for r in grounding_report if r.get("status") == "unverified")
    n_substantive = sum(1 for r in grounding_report if r.get("specificity") == "substantive")
    n_substantive_verified = sum(
        1 for r in grounding_report
        if r.get("specificity") == "substantive" and r.get("status") == "verified"
    )
    # Phase 4 Slice 2B: materiality / requirement metrics, exposed separately
    # (spec §20). Never combined into one score; the aggregate
    # material_verified_rate is observability only and is not gate authority.
    material_state = evaluate_material_policy(
        state={
            **state,
            "claim_inventory": claim_inventory,
            "grounding_report": grounding_report,
        },
        max_iterations=MAX_ITERATIONS,
    )
    iteration_metrics = list(state.get("iteration_metrics", []) or [])
    iteration_metrics.append({
        "iteration": state.get("iterations", 0),
        "SV": n_substantive_verified,
        "S": n_substantive,
        "V": n_verified,
        "W": n_weak,
        "U": n_unverified,
        "N": len(grounding_report),
        "uvr": round(n_unverified / len(grounding_report), 3) if grounding_report else None,
        "verification_status": verification_status,
        "grounding_score": round(grounding_score, 3),
        "m4_feedback_claims": state.get("m4_feedback_claims", 0),
        "unverified_claims": [
            (r.get("claim") or "")[:200]
            for r in grounding_report if r.get("status") == "unverified"
        ],
        "grounding_report": grounding_report,
        "material_policy": material_state.to_dict(),
        "citation_policy": evaluate_citation_policy(
            state={
                **state,
                "claim_inventory": claim_inventory,
                "grounding_report": grounding_report,
            }
        ).to_dict(),
    })
    return iteration_metrics


def verify_node(state: AgentState, *, anchor_only: bool = False) -> dict:
    """Phase-4 hybrid verifier: claim inventory + quote-based semantic engine.

    CALL A (claim_inventory_system, NO source context): atomic claim inventory
    + materiality ONLY. Python then owns schema validation (model IDs/offsets
    rejected), exact draft anchoring, content-derived claim IDs, duplicate
    merge, and the required⇒material override. Inventory is rebuilt from
    scratch on every verify pass and versioned by draft_sha256 — a stale
    inventory can never certify a revised draft.

    CALL B (full evidence manifest via ``build_evidence_manifest``): semantic
    analysis ONLY over the canonical current-version factual claims
    (``claim_text`` propositions) — Python quote binding +
    ``adjudicate_hybrid_verifier_observations`` is the sole owner of
    ``grounding_report[].status``. Call-A materiality never influences status.

    Claim inventory completeness (recall vs everything the draft truly says)
    remains ``CLAIM_COMPLETENESS`` (``unknown``) until separately calibrated.
    """
    try:
        require_safe_run_input(state)
        require_safe_evidence(state)
        require_safe_output("verification_state", state.get("draft_markdown"), state.get("draft_sections"))
    except GuardrailViolation:
        return {"verification_status": "verification_error",
                **workflow.terminal("policy_blocked", "Content rejected by runtime guardrail.")}
    log = get_logger("verify_node")
    t_start = time.time()
    iteration = state.get("iterations", 0)
    request_id = _verify_request_id(state)
    try:
        if call_b_journal.lookup(state["run_id"], "initial", request_id) is not None:
            return _journal_recovery_update(state, request_id)
        if evidence_v2.contract(state) == evidence_v2.V2:
            anchor_slot = anchor_recovery.lookup(state["run_id"])
            if anchor_slot and anchor_slot["request_id"] == request_id:
                accounted = set(state.get("call_b_accounted_requests") or [])
                tokens, cost = 0, 0.0
                if request_id + ":call_a" not in accounted:
                    tokens = anchor_slot["call_a_tokens"] + (anchor_slot["tokens"] or 0)
                    cost = anchor_slot["call_a_cost"] + (anchor_slot["cost"] or 0)
                    accounted.add(request_id + ":call_a")
                return {"verification_status": "inventory_failed", "grounding_report": [],
                        "grounding_score": 0.0, "total_tokens": state.get("total_tokens", 0) + tokens,
                        "total_cost_usd": state.get("total_cost_usd", 0) + cost,
                        "provider_usage_status": "known" if anchor_slot["tokens"] is not None else "unknown",
                        "call_b_accounted_requests": sorted(accounted),
                        **workflow.terminal("execution_failed", "Reserved anchor recovery cannot safely be replayed.")}
        if evidence_v2.contract(state) == evidence_v2.V2:
            prior = call_a.lookup(state["run_id"], request_id)
            if prior:
                accounted = set(state.get("call_b_accounted_requests") or [])
                marker = request_id + ":call_a"
                tokens = sum(r["total_tokens"] or 0 for r in prior) if marker not in accounted else 0
                cost = sum(r["cost"] or 0 for r in prior) if marker not in accounted else 0.0
                known = all(r["total_tokens"] is not None and r["cost"] is not None for r in prior)
                return {"verification_status": "verification_error", "claim_inventory": None,
                        "grounding_report": [], "grounding_score": 0.0,
                        "total_tokens": state.get("total_tokens", 0) + tokens,
                        "total_cost_usd": state.get("total_cost_usd", 0) + cost,
                        "provider_usage_status": "known" if known and state.get("provider_usage_status") != "unknown" else "unknown",
                        "call_b_accounted_requests": sorted(accounted | {marker}),
                        **workflow.terminal("execution_failed", "Reserved Call A extraction cannot safely be replayed.")}
    except Exception as exc:
        return {
            "verification_status": "verification_error",
            "error_log": [*(state.get("error_log") or []),
                          f"[verify] call_b_journal_unavailable {type(exc).__name__}"],
            **workflow.terminal("execution_failed"),
        }

    if state.get("total_cost_usd", 0) >= COST_GATE_USD:
        log.warning("verify.cost_gate_hit", run_id=state["run_id"],
                    cost=state["total_cost_usd"])
        trace = copy_trace(state)
        record_verify(
            trace,
            iteration=iteration,
            consumed=False,
            skip_reason="skipped_cost_gate",
            draft_markdown=state.get("draft_markdown") or "",
        )
        return {
            "grounding_report": [],
            "grounding_score": 0.0,
            "verification_status": "skipped_cost_gate",
            "latency_ms": {**state.get("latency_ms", {}), "verify": 0},
            "semantic_trace": trace,
        }

    client = _get_client()
    draft_markdown = state.get("draft_markdown") or ""
    draft_sha256 = sha256_utf8(draft_markdown)
    # Call A consumes ONLY the draft + topic/brief context. Sources are NOT
    # shown to the extractor; the traced source_context is empty by design.
    user_message = _claim_inventory_user_message(state, draft_markdown)
    v2 = evidence_v2.contract(state) == evidence_v2.V2
    inventory_system = CLAIM_INVENTORY_SYSTEM + (evidence_v2.PROMPT + anchor_index.PROMPT + CALL_A_COVERAGE_SYSTEM if v2 else "")
    index = coverage = None
    if v2:
        try:
            index = anchor_index.DocumentIndex(draft_markdown)
            coverage = extraction_coverage.CoverageDirectory(index)
            user_message = coverage.user_message(index.user_message(user_message))
            require_safe_output("indexed_claim_request", user_message)
        except GuardrailViolation:
            return {"verification_status": "inventory_failed",
                    **workflow.terminal("policy_blocked", "Indexed source request rejected.")}
        except extraction_coverage.CoverageError as exc:
            return {"verification_status": "inventory_failed",
                    **workflow.terminal("execution_failed", "Source-unit coverage preparation failed (" + str(exc) + ").")}
        except (ValueError, RecursionError):
            return {"verification_status": "inventory_failed",
                    **workflow.terminal("execution_failed", "Draft source indexing failed.")}

    run_cost = 0.0
    total_new_tokens = 0
    raw = ""
    parser_status = "not_started"
    parse_error: str | None = None
    raw_claim_rows: list[dict] = []
    claim_inventory: dict | None = None
    verification_status = "completed"
    claim_response = None

    if v2:
        messages = [{"role": "system", "content": inventory_system}, {"role": "user", "content": user_message}]
        extraction = call_a.extract(state=state, verify_key=request_id, draft=draft_markdown,
            messages=messages, model=DEEPSEEK_MODEL, transport=client.chat.completions.create, account=_journal_usage,
            coverage=coverage)
        trace = copy_trace(state)
        for diagnostic in extraction.diagnostics:
            record_output_diagnostic(trace, iteration=iteration, diagnostic=diagnostic)
        for attempt in extraction.attempts:
            trace.setdefault("call_a_attempts", []).append(attempt)
            log.info("verify.call_a_attempt", run_id=state["run_id"], **attempt)
        run_cost, total_new_tokens = extraction.cost, extraction.tokens
        raw, raw_claim_rows = extraction.raw, extraction.rows
        trace.setdefault("call_a_coverage", []).append({
            "iteration": iteration, "contract": extraction_coverage.VERSION,
            "directory_sha256": coverage.sha256, "unit_count": len(coverage.units),
            "required_count": sum(u.required for u in coverage.units),
            "row_unit_ids": extraction.row_unit_ids, "structural_status": (
                "pending_anchors" if extraction.outcome == "completed" else extraction.outcome),
            "error": extraction.coverage_error})
        coverage_trace = trace["call_a_coverage"][-1]
        if extraction.outcome != "completed":
            outcome = extraction.outcome
            length = outcome == "provider_length" or outcome.startswith("length_")
            status = ("inventory_failed" if length or outcome in ("schema_failed", "coverage_failed") else
                      "parse_failed" if outcome == "malformed_json" else "verification_error")
            message = ("Call A extraction output capacity exhausted; content redraft blocked (" + outcome + ")."
                       if length else "Call A extraction failed (" + outcome + "); content redraft blocked.")
            record_verify(trace, iteration=iteration, consumed=raw is not None, skip_reason=outcome,
                draft_markdown=draft_markdown, source_context="", user_message=user_message,
                verify_system_text=inventory_system, web_sources=state.get("web_sources") or [],
                kb_results=state.get("kb_results") or [], raw_response=raw,
                parser_status=status, parse_error=outcome, pre_dedup_rows=[], dropped_rows=[],
                post_dedup_rows=[], post_attribution_rows=[])
            terminal = ("policy_blocked" if outcome == "privacy_blocked" else
                        "resource_exhausted" if outcome in ("initial_blocked_cost", "actual_cost_exhausted") else "execution_failed")
            return {"verification_status": status, "claim_inventory": None, "grounding_report": [],
                    "grounding_score": 0.0, "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                    "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                    "provider_usage_status": "known" if extraction.usage_known and state.get("provider_usage_status") != "unknown" else "unknown",
                    "call_b_accounted_requests": sorted({*(state.get("call_b_accounted_requests") or []), request_id + ":call_a"}),
                    "latency_ms": {**state.get("latency_ms", {}), "verify": int((time.time() - t_start) * 1000)},
                    "iteration_metrics": _append_verify_iteration_metrics(state, grounding_report=[],
                        verification_status=status, grounding_score=0.0),
                    "semantic_trace": trace, **workflow.terminal(terminal, message)}
        parser_status = "ok"
    else:
        try:
            claim_response = _llm_call(
                client,
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": inventory_system},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.1,
                max_tokens=CLAIM_INVENTORY_MAX_TOKENS,
                extra_body={"thinking": {"type": "disabled"}},
            )
        except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as exc:
            log.error("verify.inventory_transport_failed", run_id=state["run_id"], error=safe_exception(exc))
            latency = int((time.time() - t_start) * 1000)
            trace = copy_trace(state)
            record_verify(
                trace,
                iteration=iteration,
                consumed=True,
                draft_markdown=draft_markdown,
                source_context="",
                user_message=user_message,
                verify_system_text=inventory_system,
                web_sources=state.get("web_sources") or [],
                kb_results=state.get("kb_results") or [],
                raw_response=None,
                parser_status="verification_error",
                parse_error=safe_exception(exc),
                pre_dedup_rows=[],
                dropped_rows=[],
                post_dedup_rows=[],
                post_attribution_rows=[],
            )
            existing_latency = state.get("latency_ms", {})
            existing_latency["verify"] = latency
            return {
                "grounding_report": [],
                "grounding_score": 0.0,
                "verification_status": "verification_error",
                "claim_inventory": None,
                "iteration_metrics": _append_verify_iteration_metrics(
                    state,
                    grounding_report=[],
                    verification_status="verification_error",
                    grounding_score=0.0,
                ),
                "latency_ms": existing_latency,
                "semantic_trace": trace,
            }

        try:
            require_safe_provider_response(claim_response)
        except GuardrailViolation:
            return {
                "verification_status": "verification_error",
                "total_tokens": state.get("total_tokens", 0) + claim_response.usage.total_tokens,
                "total_cost_usd": state.get("total_cost_usd", 0) + _cost(claim_response.usage),
                **workflow.terminal("policy_blocked", "Provider output rejected by privacy guardrail."),
            }
        diagnostic = new_output_diagnostic(
            stage="claim_inventory", iteration=iteration,
            quality_episode=state.get("quality_episode"),
            quality_attempt=state.get("quality_attempts"),
            requested_model=DEEPSEEK_MODEL, temperature=0.1,
            max_tokens=CLAIM_INVENTORY_MAX_TOKENS, response_format=None, response=claim_response,
        )
        trace = copy_trace(state)
        run_cost += _cost(claim_response.usage)
        total_new_tokens += claim_response.usage.total_tokens
        raw = claim_response.choices[0].message.content.strip()

        try:
            raw_claim_rows = parse_claim_inventory_rows(raw)
            parser_status = "ok"
        except (json.JSONDecodeError, ValueError, ValidationError) as exc:
            finish_output_diagnostic(diagnostic, raw, exc)
            record_output_diagnostic(trace, iteration=iteration, diagnostic=diagnostic)
            log.error("verify.inventory_parse_failed", run_id=state["run_id"], error=safe_exception(exc))
            verification_status = "parse_failed"
            parser_status = "parse_failed"
            parse_error = safe_exception(exc)
            latency = int((time.time() - t_start) * 1000)
            record_verify(
                trace,
                iteration=iteration,
                consumed=True,
                draft_markdown=draft_markdown,
                source_context="",
                user_message=user_message,
                verify_system_text=inventory_system,
                web_sources=state.get("web_sources") or [],
                kb_results=state.get("kb_results") or [],
                raw_response=raw,
                parser_status=parser_status,
                parse_error=parse_error,
                pre_dedup_rows=[],
                dropped_rows=[],
                post_dedup_rows=[],
                post_attribution_rows=[],
            )
            existing_latency = state.get("latency_ms", {})
            existing_latency["verify"] = latency
            return {
                "grounding_report": [],
                "grounding_score": 0.0,
                "verification_status": verification_status,
                "claim_inventory": None,
                "iteration_metrics": _append_verify_iteration_metrics(
                    state,
                    grounding_report=[],
                    verification_status=verification_status,
                    grounding_score=0.0,
                ),
                "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                "latency_ms": existing_latency,
                "semantic_trace": trace,
            }

        finish_output_diagnostic(diagnostic, raw)
        record_output_diagnostic(trace, iteration=iteration, diagnostic=diagnostic)
        if diagnostic["response"]["finish_reason"] == "length":
            # A parseable prefix is still incomplete when the provider reports
            # length termination. Keep the true parser result; do not admit it to
            # inventory construction or semantic Call B.
            verification_status = "inventory_failed"
            latency = int((time.time() - t_start) * 1000)
            record_verify(
                trace,
                iteration=iteration,
                consumed=True,
                draft_markdown=draft_markdown,
                source_context="",
                user_message=user_message,
                verify_system_text=inventory_system,
                web_sources=state.get("web_sources") or [],
                kb_results=state.get("kb_results") or [],
                raw_response=raw,
                parser_status=parser_status,
                parse_error=None,
                pre_dedup_rows=copy.deepcopy(raw_claim_rows),
                dropped_rows=[],
                post_dedup_rows=[],
                post_attribution_rows=[],
            )
            existing_latency = state.get("latency_ms", {})
            existing_latency["verify"] = latency
            return {
                "grounding_report": [],
                "grounding_score": 0.0,
                "verification_status": verification_status,
                "claim_inventory": None,
                "iteration_metrics": _append_verify_iteration_metrics(
                    state,
                    grounding_report=[],
                    verification_status=verification_status,
                    grounding_score=0.0,
                ),
                "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                "latency_ms": existing_latency,
                "semantic_trace": trace,
            }
    # Deterministic inventory: exact anchoring, Python claim IDs, duplicate
    # merge, required⇒material override. Versioned by draft_sha256.
    claim_inventory = build_claim_inventory(
        run_id=state["run_id"],
        iteration=iteration,
        draft_markdown=draft_markdown,
        raw_claims=raw_claim_rows,
        brief_requirements=state.get("brief_requirements"),
        schema_version=2 if v2 else 1, anchor_index=index,
    )

    # Fail closed (§19): no usable inventory, or any inventory claim whose
    # draft anchor is unresolved (ANCHOR_FAILED / ANCHOR_AMBIGUOUS).
    # Call B must NOT run and acceptance must NOT proceed as though a complete
    # inventory was established. The inventory remains present for audit.
    critical_failures = inventory_critical_failures(claim_inventory)
    if v2 and critical_failures:
        messages = anchor_recovery.request_messages(draft_markdown, raw_claim_rows, index=index)
        # Byte length is a deliberately conservative input-token bound. Do not
        # dispatch if the worst-case projected cost exceeds the existing cap.
        max_cost = (sum(len(m["content"].encode()) for m in messages) * DEEPSEEK_INPUT_COST_PER_M
                    + anchor_recovery.MAX_OUTPUT * DEEPSEEK_OUTPUT_COST_PER_M) / 1_000_000
        recovery_status = "blocked"
        recovery_start = time.monotonic()
        original_roster_sha = call_b_journal.digest(raw_claim_rows)
        reserved = False
        recovery_tokens, recovery_cost = None, None
        recovery_completion, recovery_finish = None, None
        try:
            if (len(draft_markdown.encode()) <= 100_000 and len(raw_claim_rows) <= 200
                    and state.get("total_cost_usd", 0) + run_cost + max_cost < COST_GATE_USD
                    and anchor_recovery.lookup(state["run_id"]) is None):
                require_safe_output("anchor_recovery_request", messages)
                anchor_recovery.reserve(state["run_id"], request_id, draft_sha256,
                                        call_b_journal.digest(raw_claim_rows), total_new_tokens, run_cost)
                reserved = True
                # No tenacity retry and SDK max_retries=0; one bounded attempt.
                response = client.chat.completions.create(
                    model=DEEPSEEK_MODEL, messages=messages, temperature=0.0,
                    max_tokens=anchor_recovery.MAX_OUTPUT, timeout=min(60, LLM_TIMEOUT_S),
                    extra_body={"thinking": {"type": "disabled"}},
                )
                recovery_tokens, recovery_cost = response.usage.total_tokens, _cost(response.usage)
                recovery_completion = response.usage.completion_tokens
                recovery_finish = response.choices[0].finish_reason
                if recovery_finish not in ("stop", "length", "content_filter", "tool_calls"):
                    recovery_finish = None
                total_new_tokens += recovery_tokens
                run_cost += recovery_cost
                require_safe_provider_response(response)
                if response.choices[0].finish_reason != "stop":
                    raise ValueError("anchor_recovery_incomplete")
                repaired = anchor_recovery.repair(draft_markdown, raw_claim_rows, response.choices[0].message.content, index=index)
                candidate = build_claim_inventory(
                    run_id=state["run_id"], iteration=iteration, draft_markdown=draft_markdown,
                    raw_claims=repaired, brief_requirements=state.get("brief_requirements"), schema_version=2, anchor_index=index)
                if inventory_critical_failures(candidate):
                    raise ValueError("anchor_recovery_unresolved")
                coverage.validate_bindings(repaired, extraction.row_unit_ids)
                claim_inventory, raw_claim_rows = candidate, repaired
                critical_failures = []
                recovery_status = "succeeded"
        except GuardrailViolation:
            recovery_status = "policy_blocked"
        except extraction_coverage.CoverageError as exc:
            recovery_status = "coverage_failed"
            coverage_trace.update(structural_status="coverage_failed", error=str(exc))
        except Exception:
            recovery_status = "failed"
        if reserved:
            try:
                anchor_recovery.record(state["run_id"], request_id, recovery_tokens, recovery_cost, recovery_status)
            except Exception:
                return {"verification_status": "inventory_failed",
                        "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                        "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                        "provider_usage_status": "unknown",
                        **workflow.terminal("execution_failed", "Anchor recovery accounting unavailable.")}
        trace.setdefault("anchor_recovery_attempts", []).append({"request_id": request_id,
            "original_roster_sha256": original_roster_sha, "draft_sha256": draft_sha256,
            "outcome": recovery_status, "total_tokens": recovery_tokens, "estimated_cost_usd": recovery_cost,
            "completion_tokens": recovery_completion, "finish_reason": recovery_finish,
            "latency_ms": round((time.monotonic() - recovery_start) * 1000),
            "requested_output_budget": anchor_recovery.MAX_OUTPUT, "unresolved_count": len(critical_failures)})
        log.info("verify.anchor_recovery", run_id=state["run_id"], outcome=recovery_status,
                 unresolved_count=len(critical_failures), completion_budget=anchor_recovery.MAX_OUTPUT,
                 total_tokens=recovery_tokens, completion_tokens=recovery_completion, finish_reason=recovery_finish)
        if recovery_status == "policy_blocked":
            return {"verification_status": "inventory_failed", "claim_inventory": claim_inventory,
                    "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                    "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                    "provider_usage_status": "unknown" if reserved and recovery_tokens is None else "known",
                    "call_b_accounted_requests": sorted({*(state.get("call_b_accounted_requests") or []), request_id + ":call_a"}),
                    **workflow.terminal("policy_blocked", "Anchor recovery rejected by runtime guardrail.")}
        if reserved and recovery_tokens is None:
            return {"verification_status": "inventory_failed", "claim_inventory": claim_inventory,
                    "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                    "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                    "provider_usage_status": "unknown",
                    "call_b_accounted_requests": sorted({*(state.get("call_b_accounted_requests") or []), request_id + ":call_a"}),
                    **workflow.terminal("execution_failed", "Anchor recovery provider outcome unknown.")}
    # Recheck the raw row-to-unit mapping after any permitted anchor correction,
    # before deduplicated claims can authorize Call B. No extra provider request.
    coverage_failed = False
    if v2 and not critical_failures:
        try:
            coverage.validate_bindings(raw_claim_rows, extraction.row_unit_ids)
            coverage_trace["structural_status"] = "passed"
        except extraction_coverage.CoverageError as exc:
            coverage_failed = True
            coverage_trace.update(structural_status="coverage_failed", error=str(exc))
    if not eligible_claims(claim_inventory) or critical_failures or coverage_failed:
        verification_status = "inventory_failed"
        latency = int((time.time() - t_start) * 1000)
        record_verify(
            trace,
            iteration=iteration,
            consumed=True,
            draft_markdown=draft_markdown,
            source_context="",
            user_message=user_message,
            verify_system_text=inventory_system,
            web_sources=state.get("web_sources") or [],
            kb_results=state.get("kb_results") or [],
            raw_response=raw,
            parser_status=parser_status,
            parse_error=None,
            pre_dedup_rows=copy.deepcopy(raw_claim_rows),
            dropped_rows=[],
            post_dedup_rows=[],
            post_attribution_rows=[],
            claim_inventory=claim_inventory,
        )
        existing_latency = state.get("latency_ms", {})
        existing_latency["verify"] = latency
        log.error(
            "verify.inventory_failed",
            run_id=state["run_id"],
            eligible=len(eligible_claims(claim_inventory)),
            anchor_unresolved=[c["claim_id"] for c in critical_failures],
        )
        return {
            "grounding_report": [],
            "grounding_score": 0.0,
            "verification_status": verification_status,
            "claim_inventory": claim_inventory,
            "iteration_metrics": _append_verify_iteration_metrics(
                state,
                grounding_report=[],
                verification_status=verification_status,
                grounding_score=0.0,
                claim_inventory=claim_inventory,
            ),
            "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
            "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
            "latency_ms": existing_latency,
            "semantic_trace": trace,
            **({"call_b_accounted_requests": sorted({*(state.get("call_b_accounted_requests") or []),
                                                     request_id + ":call_a"}),
                **workflow.terminal("execution_failed", "Claim inventory structural coverage failed; content redraft blocked."
                    if coverage_failed or coverage_trace.get("error") else
                    "Claim inventory contains unresolved source anchors; content redraft blocked.")}
               if v2 else {}),
        }

    if anchor_only:
        if v2:
            record_verify(trace, iteration=iteration, consumed=True, draft_markdown=draft_markdown,
                source_context="", user_message=user_message, verify_system_text=inventory_system,
                web_sources=state.get("web_sources") or [], kb_results=state.get("kb_results") or [],
                raw_response=raw, parser_status="ok", pre_dedup_rows=copy.deepcopy(raw_claim_rows),
                dropped_rows=[], post_dedup_rows=[], post_attribution_rows=[], claim_inventory=claim_inventory)
        # Explicit isolated qualification stop, not a completed verification.
        # Never emits a report or approval and does not dispatch Call B.
        return {"anchor_qualification_status": "resolved", "verification_status": "not_started",
                "claim_inventory": claim_inventory, "grounding_report": [],
                "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                "semantic_trace": trace,
                **workflow.terminal("execution_failed", "Isolated anchor qualification only; semantic verification not run.")}
    claim_roster = call_b_roster(claim_inventory)
    specificity_by_id = _specificity_by_claim_id_from_inventory(claim_inventory)
    manifest = build_evidence_manifest(
        request_id=request_id,
        web_sources=state.get("web_sources") or [],
        kb_results=state.get("kb_results") or [],
    )
    def roster_identity():
        roster = call_b_roster(claim_inventory)
        return call_b_journal.digest({"roster": roster, "inventory": claim_inventory,
                                      "proofs": evidence_v2.derive_proofs(state, claim_inventory),
                                      "contract": evidence_v2.V2} if v2 else roster)

    roster_sha256 = roster_identity()
    manifest_sha256 = call_b_journal.digest(manifest)

    def _identities_current() -> bool:
        return (
            sha256_utf8(state.get("draft_markdown") or "") == draft_sha256
            and claim_inventory.get("draft_sha256") == draft_sha256
            and roster_identity() == roster_sha256
            and call_b_journal.digest(build_evidence_manifest(
                request_id=request_id,
                web_sources=state.get("web_sources") or [],
                kb_results=state.get("kb_results") or [],
            )) == manifest_sha256
        )

    def _response_record(kind: str):
        def save(*, response_id, returned_model, finish_reason, usage):
            tokens, cost = _journal_usage(usage)
            call_b_journal.record_response(
                run_id=state["run_id"], kind=kind, verify_key=request_id,
                response_id=response_id, returned_model=returned_model,
                finish_reason=finish_reason, usage=usage,
                total_tokens=tokens, estimated_cost_usd=cost,
            )
        return save

    initial_budget = call_b_output_budget(len(claim_roster))

    def _analyze(kind: str, budget: int):
        result = analyze_semantic_evidence(
            request_id=request_id,
            draft_text=draft_markdown,
            claims=claim_roster,
            web_sources=state.get("web_sources") or [],
            kb_results=state.get("kb_results") or [],
            llm_call=_make_semantic_llm_transport(client),
            model=DEEPSEEK_MODEL,
            max_tokens=budget,
            on_response=_response_record(kind),
            **({"system_prompt": Path("prompts/semantic_analyzer_system.md").read_text()
                              + evidence_v2.CALL_B_PROMPT} if v2 else {}),
        )
        # Fixed categories and screened numeric metadata only; never log a
        # provider response, quote, parser payload or exception arguments.
        completion = (result.usage or {}).get("completion_tokens")
        log.info(
            "verify.call_b_attempt",
            run_id=state["run_id"], attempt=kind, claim_count=len(claim_roster),
            max_tokens=budget,
            completion_tokens=completion if type(completion) is int else None,
            finish_reason=result.finish_reason if result.finish_reason in ("stop", "length", "content_filter", "tool_calls") else None,
            latency_ms=result.latency_ms,
            failure_kind=result.failure_kind, success=result.success,
        )
        return result

    if not _identities_current():
        return {"verification_status": "verification_error",
                "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                **workflow.terminal("execution_failed", "Call B identity changed.")}
    try:
        call_b_journal.reserve(
            run_id=state["run_id"], kind="initial", verify_key=request_id,
            request_id=request_id, draft_sha256=draft_sha256,
            roster_sha256=roster_sha256, manifest_sha256=manifest_sha256,
            call_a_tokens=total_new_tokens, call_a_cost_usd=run_cost,
        )
    except Exception as exc:
        return {
            "verification_status": "verification_error",
            "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
            "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
            "error_log": [*(state.get("error_log") or []),
                          f"[verify] call_b_reservation_failed {type(exc).__name__}"],
            **workflow.terminal("execution_failed"),
        }
    retried_observation = False
    retry_outcome = "not_needed"
    retry_blocked_cost = False
    retry_reason = None

    def _record_attempt(attempt: str, result, budget: int) -> None:
        # The adapter has already screened this response. Privacy-blocked
        # results contain no response ID, finish reason or raw output.
        trace.setdefault("call_b_observation_attempts", []).append({
            "request_id": request_id, "attempt": attempt,
            "failure_kind": result.failure_kind,
            "failure_reason": result.quote_binding_reason or result.failure_detail,
            "quote_failure": result.quote_failure,
            "provider_response_id": result.provider_response_id,
            "usage": result.usage,
            "claim_count": len(claim_roster),
            "max_tokens": budget,
            "finish_reason": result.finish_reason,
            "latency_ms": result.latency_ms,
            "success": result.success,
        })

    try:
        analyzer_result = _analyze("initial", initial_budget)
        initial_row = call_b_journal.lookup(state["run_id"], "initial", request_id)
        if initial_row is None or initial_row["usage_status"] != "known":
            recovered = _journal_recovery_update(state, request_id)
            if analyzer_result.failure_kind == "privacy_blocked":
                recovered.update(workflow.terminal("policy_blocked", "Provider output rejected by privacy guardrail."))
            return recovered
        total_new_tokens += initial_row["total_tokens"]
        run_cost += initial_row["estimated_cost_usd"]
        observed_ids = [row["claim_id"] for row in analyzer_result.quote_observations]
        expected_ids = [row["claim_id"] for row in claim_roster]
        retry_roster_valid = (
            len(observed_ids) == len(expected_ids)
            and len(set(observed_ids)) == len(observed_ids)
            and set(observed_ids) == set(expected_ids)
        )
        length_exhausted = (
            analyzer_result.failure_kind == "response_contract"
            and analyzer_result.failure_detail == "provider_length"
            and analyzer_result.finish_reason == "length"
        )
        quote_retry_eligible = (
            analyzer_result.failure_kind == "quote_binding"
            and analyzer_result.quote_binding_reason == "quote_not_found"
            and retry_roster_valid
            and analyzer_result.quote_failure.get("claim_id") is not None
            and analyzer_result.quote_failure.get("evidence_id") is not None
        )
        if length_exhausted or quote_retry_eligible:
            retry_reason = "provider_length" if length_exhausted else "quote_not_found"
            retry_budget = (
                call_b_length_retry_budget(initial_budget) if length_exhausted else initial_budget
            )
            _record_attempt("initial", analyzer_result, initial_budget)
            if (not _identities_current()
                    or analyzer_result.request_id != request_id
                    or call_b_journal.digest(analyzer_result.evidence_manifest) != manifest_sha256):
                return _journal_recovery_update(state, request_id)
            # No new retry slot: the durable journal permits at most one
            # observation recovery across the entire run (length OR quote).
            # A length replay has the same prompt; reserve its maximum estimated
            # output cost before dispatch, using the known original prompt usage.
            spent = state.get("total_cost_usd", 0) + run_cost
            projected_retry_cost = 0.0
            if length_exhausted:
                projected_retry_cost = (
                    analyzer_result.usage["prompt_tokens"] * DEEPSEEK_INPUT_COST_PER_M
                    + retry_budget * DEEPSEEK_OUTPUT_COST_PER_M
                ) / 1_000_000
            if spent + projected_retry_cost >= COST_GATE_USD:
                retry_outcome = "blocked_cost"
                retry_blocked_cost = True
            elif call_b_journal.lookup(state["run_id"], "retry") is not None:
                retry_outcome = "blocked_retry_cap"
            else:
                call_b_journal.reserve(
                    run_id=state["run_id"], kind="retry", verify_key=request_id,
                    request_id=request_id, draft_sha256=draft_sha256,
                    roster_sha256=roster_sha256, manifest_sha256=manifest_sha256,
                )
                retried_observation = True
                analyzer_result = _analyze("retry", retry_budget)
                retry_row = call_b_journal.lookup(state["run_id"], "retry")
                if retry_row is None or retry_row["usage_status"] != "known":
                    recovered = _journal_recovery_update(state, request_id)
                    if analyzer_result.failure_kind == "privacy_blocked":
                        recovered.update(workflow.terminal("policy_blocked", "Provider output rejected by privacy guardrail."))
                    return recovered
                total_new_tokens += retry_row["total_tokens"]
                run_cost += retry_row["estimated_cost_usd"]
                _record_attempt("retry", analyzer_result, retry_budget)
                retry_outcome = "succeeded" if analyzer_result.success else "failed"
    except Exception as exc:
        try:
            recovered = _journal_recovery_update(state, request_id)
        except Exception:
            recovered = {
                "grounding_report": [], "grounding_score": 0.0,
                "verification_status": "verification_error",
                "provider_usage_status": "unknown",
                "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                "error_log": [*(state.get("error_log") or [])],
                **workflow.terminal("execution_failed"),
            }
        recovered["error_log"].append(
            f"[verify] call_b_dispatch_failed {type(exc).__name__}"
        )
        return recovered

    engine_status_by_claim = {}
    accounted_requests = sorted({
        *(state.get("call_b_accounted_requests") or []),
        request_id + ":call_a", request_id + ":initial",
        *([request_id + ":retry"] if retried_observation else []),
    })
    if analyzer_result.failure_kind == "privacy_blocked":
        return {"verification_status": "verification_error", "grounding_report": [],
                "grounding_score": 0.0, "claim_inventory": None,
                "call_b_accounted_requests": accounted_requests,
                "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
                "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
                **workflow.terminal("policy_blocked", "Provider output rejected by privacy guardrail.")}
    if analyzer_result.adjudication is not None:
        engine_status_by_claim = dict(analyzer_result.adjudication.semantic_status_by_claim)

    if not analyzer_result.success:
        record_verify(
            trace,
            iteration=iteration,
            consumed=True,
            draft_markdown=draft_markdown,
            source_context="",
            user_message=user_message,
            verify_system_text=inventory_system,
            web_sources=state.get("web_sources") or [],
            kb_results=state.get("kb_results") or [],
            raw_response=raw,
            parser_status=parser_status,
            parse_error=parse_error,
            pre_dedup_rows=copy.deepcopy(raw_claim_rows),
            dropped_rows=[],
            post_dedup_rows=[],
            post_attribution_rows=[],
            claim_inventory=claim_inventory,
        )
        record_semantic_analyzer(
            trace,
            iteration=iteration,
            request_id=request_id,
            success=False,
            failure_kind=analyzer_result.failure_kind,
            failure_detail=analyzer_result.failure_detail,
            returned_model=analyzer_result.returned_model,
            provider_response_id=analyzer_result.provider_response_id,
            usage=analyzer_result.usage,
            finish_reason=analyzer_result.finish_reason,
            response_length=analyzer_result.response_length,
            parser_status=analyzer_result.parser_status,
            parser_error=analyzer_result.parser_error,
            max_tokens=analyzer_result.max_tokens,
            evidence_ids=[entry["evidence_id"] for entry in analyzer_result.evidence_manifest],
            engine_status_by_claim=engine_status_by_claim,
            raw_response=analyzer_result.raw_response,
            quote_failure=analyzer_result.quote_failure,
            claim_count=len(claim_roster),
            latency_ms=analyzer_result.latency_ms,
            retry_reason=retry_reason,
            retry_outcome=retry_outcome,
        )
        if analyzer_result.failure_kind in ("provider", "quote_binding"):
            verification_status = "verification_error"
        else:
            verification_status = "parse_failed"
        if retried_observation or retry_reason == "provider_length":
            verification_status = "verification_error"
        if retry_blocked_cost:
            verification_status = "skipped_cost_gate"
        terminal_update = {}
        if retry_blocked_cost:
            terminal_update = workflow.terminal("resource_exhausted", "Call B recovery blocked by the cost gate.")
        elif (retry_reason == "provider_length"
              or analyzer_result.failure_detail == "provider_length"):
            terminal_update = workflow.terminal(
                "execution_failed",
                "Call B output budget exhausted; semantic verification could not complete."
                if analyzer_result.failure_detail == "provider_length"
                else "Call B recovery after output exhaustion returned an invalid observation.",
            )
        elif retried_observation or analyzer_result.failure_kind == "quote_binding":
            terminal_update = workflow.terminal("execution_failed", "Call B observation was invalid.")
        grounding_report = list(analyzer_result.grounding_report or [])
        _attach_specificity(grounding_report, specificity_by_id)
        _attach_inventory_fields(grounding_report, claim_inventory)
        grounding_score = engine_compat_grounding_score(grounding_report)
        latency = int((time.time() - t_start) * 1000)
        existing_latency = state.get("latency_ms", {})
        existing_latency["verify"] = latency
        log.error(
            "verify.analyzer_failed",
            run_id=state["run_id"],
            failure_kind=analyzer_result.failure_kind,
            failure_detail=analyzer_result.failure_detail,
            verification_status=verification_status,
            claim_count=len(claim_roster),
            max_tokens=analyzer_result.max_tokens,
            completion_tokens=(analyzer_result.usage or {}).get("completion_tokens"),
            finish_reason=analyzer_result.finish_reason,
            retry_outcome=retry_outcome,
        )
        return {
            "grounding_report": grounding_report,
            "grounding_score": grounding_score,
            "verification_status": verification_status,
            "claim_inventory": claim_inventory,
            "iteration_metrics": _append_verify_iteration_metrics(
                state,
                grounding_report=grounding_report,
                verification_status=verification_status,
                grounding_score=grounding_score,
                claim_inventory=claim_inventory,
            ),
            "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
            "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
            "latency_ms": existing_latency,
            "semantic_trace": trace,
            "provider_usage_status": "known",
            "call_b_accounted_requests": accounted_requests,
            **terminal_update,
        }

    grounding_report = copy.deepcopy(analyzer_result.grounding_report)
    if v2:
        try:
            grounding_report = evidence_v2.compose(state, claim_inventory, grounding_report)
        except (ValueError, KeyError, TypeError) as exc:
            reason = str(exc) if type(exc) is ValueError and str(exc) in (
                "v2_external_roster_invalid", "v2_foreign_authority", "v2_unbound_adverse_observation") else "v2_composition_invalid"
            log.error("verify.v2_composition_failed", run_id=state["run_id"], reason=reason)
            recovered = _journal_recovery_update(state, request_id)
            recovered["error_log"].append("[verify] " + reason)
            return {**recovered, "claim_inventory": claim_inventory,
                    **workflow.terminal("execution_failed", "V2 evidence composition rejected an invalid observation: " + reason)}
    _attach_specificity(grounding_report, specificity_by_id)
    _attach_inventory_fields(grounding_report, claim_inventory)
    grounding_report = _order_grounding_report_by_draft(grounding_report, claim_inventory)

    # The semantic engine returns exactly one disposition for each roster ID.
    # Do not apply legacy fuzzy text deduplication here: near textual matches
    # can be distinct propositions (for example a modal qualifier) and must
    # never alter the authoritative semantic population or UVR denominator.
    dropped_rows: list[dict] = []
    post_dedup_rows = copy.deepcopy(grounding_report)
    post_attribution_rows = copy.deepcopy(grounding_report)

    record_verify(
        trace,
        iteration=iteration,
        consumed=True,
        draft_markdown=draft_markdown,
        source_context="",
        user_message=user_message,
        verify_system_text=inventory_system,
        web_sources=state.get("web_sources") or [],
        kb_results=state.get("kb_results") or [],
        raw_response=raw,
        parser_status=parser_status,
        parse_error=parse_error,
        pre_dedup_rows=copy.deepcopy(raw_claim_rows),
        dropped_rows=dropped_rows,
        post_dedup_rows=post_dedup_rows,
        post_attribution_rows=post_attribution_rows,
        claim_inventory=claim_inventory,
    )
    record_semantic_analyzer(
        trace,
        iteration=iteration,
        request_id=request_id,
        success=True,
        failure_kind=None,
        failure_detail=None,
        returned_model=analyzer_result.returned_model,
        provider_response_id=analyzer_result.provider_response_id,
        usage=analyzer_result.usage,
        finish_reason=analyzer_result.finish_reason,
        response_length=analyzer_result.response_length,
        parser_status=analyzer_result.parser_status,
        parser_error=analyzer_result.parser_error,
        max_tokens=analyzer_result.max_tokens,
        evidence_ids=[entry["evidence_id"] for entry in analyzer_result.evidence_manifest],
        engine_status_by_claim=engine_status_by_claim,
        raw_response=analyzer_result.raw_response,
        quote_failure=analyzer_result.quote_failure,
        claim_count=len(claim_roster),
        latency_ms=analyzer_result.latency_ms,
        retry_reason=retry_reason,
        retry_outcome=retry_outcome,
    )

    grounding_score = engine_compat_grounding_score(grounding_report)
    latency = int((time.time() - t_start) * 1000)
    existing_latency = state.get("latency_ms", {})
    existing_latency["verify"] = latency

    n_verified = sum(1 for r in grounding_report if r.get("status") == "verified")
    n_weak = sum(1 for r in grounding_report if r.get("status") == "weak")
    n_unverified = sum(1 for r in grounding_report if r.get("status") == "unverified")
    n_substantive = sum(1 for r in grounding_report if r.get("specificity") == "substantive")
    n_substantive_verified = sum(
        1 for r in grounding_report
        if r.get("specificity") == "substantive" and r.get("status") == "verified"
    )

    log.info(
        "verify.complete",
        run_id=state["run_id"],
        grounding_score=grounding_score,
        claims=len(grounding_report),
        verified=n_verified,
        weak=n_weak,
        unverified=n_unverified,
        substantive=n_substantive,
        substantive_verified=n_substantive_verified,
        verification_status=verification_status,
        claim_completeness=CLAIM_COMPLETENESS,
        inventory_counts=claim_inventory.get("counts"),
        draft_sha256=draft_sha256,
        latency_ms=latency,
        cost=round(run_cost, 5),
        analyzer_request_id=request_id,
    )

    return {
        "grounding_report": grounding_report,
        "grounding_score": grounding_score,
        "verification_status": verification_status,
        "claim_inventory": claim_inventory,
        "iteration_metrics": _append_verify_iteration_metrics(
            state,
            grounding_report=grounding_report,
            verification_status=verification_status,
            grounding_score=grounding_score,
            claim_inventory=claim_inventory,
        ),
        "total_tokens": state.get("total_tokens", 0) + total_new_tokens,
        "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
        "latency_ms": existing_latency,
        "semantic_trace": trace,
        "provider_usage_status": "known",
        "call_b_accounted_requests": accounted_requests,
    }


def _format_grounding_summary(grounding_report: list) -> str:
    if not grounding_report:
        return "No grounding report available."
    verified = [r for r in grounding_report if r.get("status") == "verified"]
    weak = [r for r in grounding_report if r.get("status") == "weak"]
    unverified = [r for r in grounding_report if r.get("status") == "unverified"]
    return (f"{len(verified)} verified, {len(weak)} weak, {len(unverified)} unverified "
            f"out of {len(grounding_report)} total claims.")


def claim_review_summary(rows: list[dict]) -> dict[str, int]:
    """Counts over the exact rows exposed to the human reviewer."""
    counts = {"total": len(rows), "verified": 0, "weak": 0, "unverified": 0}
    for row in rows:
        status = str(row.get("status") or "").lower()
        if status in ("verified", "weak", "unverified"):
            counts[status] += 1
    return counts


def claim_inventory_summary(inventory: dict | None) -> dict | None:
    """Gate-1 review summary of the current-draft claim inventory (audit aid —
    NOT an acceptance input by itself)."""
    if not isinstance(inventory, dict):
        return None
    return {
        "draft_sha256": inventory.get("draft_sha256"),
        "counts": inventory.get("counts"),
        "satisfied_req_ids": inventory.get("satisfied_req_ids", []),
        "critical_failures": len(inventory_critical_failures(inventory)),
    }


def _reflection_provenance(
    *, origin: str, reason: str, provider_called: bool, parse_status: str
) -> dict[str, str | bool]:
    """Small stable contract for distinguishing judge output from fallbacks."""
    return {
        "origin": origin,
        "reason": reason,
        "provider_called": provider_called,
        "parse_status": parse_status,
    }


# NODE: reflect_node

def reflect_node(state: AgentState) -> dict:
    """
    Self-evaluates draft on structure, depth, grounding. Scores 1-10.
    """
    if not workflow.verification_eligible(state):
        return workflow.terminal("execution_failed", "Reflection requires accepted current verification.")
    require_safe_run_input(state)
    require_safe_evidence(state)
    log = get_logger("reflect_node")
    t_start = time.time()

    if state.get("total_cost_usd", 0) >= COST_GATE_USD:
        log.warning("reflect.cost_gate_hit", run_id=state["run_id"])
        return {"reflection_score": 7, "reflection_notes": "Cost gate — skipped reflect",
                "reflection_provenance": _reflection_provenance(
                    origin="fallback",
                    reason="cost_gate_skipped",
                    provider_called=False,
                    parse_status="not_attempted",
                ),
                "latency_ms": {**state.get("latency_ms", {}), "reflect": 0}}

    client = _get_client()
    grounding_summary = _format_grounding_summary(state.get("grounding_report", []))

    response = _llm_call(
        client,
        model=DEEPSEEK_MODEL,
        messages=[
            {
                "role": "system",
                "content": REFLECT_SYSTEM,
            },
            {
                "role": "user",
                "content": f"""
            Topic: {state["topic"]}
            Series context: {state["series_context"]}
            
            Draft:
            {state["draft_markdown"]}
            
            Grounding report summary:
            {grounding_summary}
            Grounding score: {state.get("grounding_score", 0):.2f}
            
            Evaluate this draft on:
            1. Structure: Are all 4 sections present and coherent?
            2. Technical depth: Appropriate for senior engineers learning this topic?
            3. Grounding: Are claims backed by sources?
            4. Clarity: Is this human-written quality or AI-slop?
            
            Return JSON only:
            {{"score": <int 1-10>, "notes": "<2-3 sentences of specific critique>"}}
            """
            }
        ],
        temperature=0.1,
        max_tokens=500,
    )
    try:
        require_safe_provider_response(response)
    except GuardrailViolation:
        return {
            "total_tokens": state.get("total_tokens", 0) + response.usage.total_tokens,
            "total_cost_usd": state.get("total_cost_usd", 0) + _cost(response.usage),
            **workflow.terminal("policy_blocked", "Provider output rejected by privacy guardrail."),
        }
    diagnostic = new_output_diagnostic(
        stage="reflection", iteration=state.get("iterations", 0),
        quality_episode=state.get("quality_episode"),
        quality_attempt=state.get("quality_attempts"),
        requested_model=DEEPSEEK_MODEL, temperature=0.1,
        max_tokens=500, response_format=None, response=response,
    )

    latency = int((time.time() - t_start) * 1000)
    run_cost = _cost(response.usage)

    raw = (response.choices[0].message.content or "").strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"): raw = raw[4:]
        raw = raw.strip()

    parse_error = None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("judge response must be a JSON object")
        score = parsed.get("score")
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 10:
            raise ValueError("judge score must be an integer from 1 to 10")
        notes = parsed.get("notes", "")
        if not isinstance(notes, str):
            raise ValueError("judge notes must be a string")
        reflection_score = score
        reflection_notes = notes
        reflection_provenance = _reflection_provenance(
            origin="judge",
            reason="json_score",
            provider_called=True,
            parse_status="ok",
        )
    except (json.JSONDecodeError, ValueError) as e:
        parse_error = e
        log.error("reflect.parse_failed", run_id=state["run_id"], error=safe_exception(e))
        reflection_score = 7
        reflection_notes = f"Parse error: {safe_exception(e)}"
        reflection_provenance = _reflection_provenance(
            origin="fallback",
            reason="parse_failed",
            provider_called=True,
            parse_status="failed",
        )
    # JSON syntax alone cannot certify a judge response that the provider
    # explicitly reports as incomplete. Keep parser telemetry independent of
    # termination, but never allow partial judge scores or notes into review.
    if diagnostic["response"]["termination"] == "provider_length":
        reflection_score = 0
        reflection_notes = "Reflection output capacity exhausted."
        reflection_provenance = _reflection_provenance(
            origin="unavailable",
            reason="provider_length",
            provider_called=True,
            parse_status="failed",
        )
    finish_output_diagnostic(diagnostic, raw, parse_error)
    trace = copy_trace(state)
    record_output_diagnostic(trace, iteration=state.get("iterations", 0), diagnostic=diagnostic)


    existing_latency = state.get("latency_ms", {})
    existing_latency["reflect"] = latency

    log.info("reflect.complete", run_id=state["run_id"],
             reflection_score=reflection_score,
             grounding_score=state.get("grounding_score", 0),
             latency=latency, cost=round(run_cost, 5))


    return {
        "reflection_score": reflection_score,
        "reflection_notes": reflection_notes,
        "reflection_provenance": reflection_provenance,
        "reflection_identity": workflow.identity(state),
        "total_tokens": state.get("total_tokens", 0) + response.usage.total_tokens,
        "total_cost_usd": state.get("total_cost_usd", 0) + run_cost,
        "latency_ms": existing_latency,
        "semantic_trace": trace,
    }

def _cli_reviewer_identity() -> str | None:
    """Authenticate an interactive reviewer without persisting the secret."""
    from getpass import getpass

    try:
        return authenticate_reviewer(getpass("Reviewer credential: "))
    except (InvalidReviewerCredential, ReviewerConfigurationError, EOFError):
        return None


# NODE: hitl_node

def hitl_node(state: AgentState) -> dict:
    """
    Interactive HITL gate. Displays draft + grounding report + reflection.
    User inputs: a (approve), r (reject), f (feedback -> types it).
    """
    try:
        require_safe_output("hitl_node", state)
    except GuardrailViolation:
        return workflow.terminal("policy_blocked", "Content rejected by privacy guardrail.")

    if not workflow.gate1_eligible(state):
        return {"hitl_status": "rejected", **workflow.terminal("execution_failed", "Gate 1 eligibility failed.")}
    try:
        material_review = material_review_bundle(state)
        review_error = None
    except (EvidenceSignoffError, KeyError, TypeError) as exc:
        material_review = None
        review_error = str(exc) if isinstance(exc, EvidenceSignoffError) else safe_exception(exc)
    if os.environ.get("HITL_AUTO_APPROVE") == "1":
        reviewer_id = test_auto_reviewer_id()
        if reviewer_id is None:
            return {"hitl_status": "rejected", **workflow.terminal(
                "execution_failed", "Auto-approval requires isolated test identity and disabled publishing."
            )}
        if material_review is None:
            return {"hitl_status": "rejected", **workflow.terminal(
                "execution_failed", f"Gate 1 evidence review unavailable: {review_error}"
            )}
        # Test-only synthetic receipt remains visibly synthetic and cannot cross
        # any production render/Git/publish boundary.
        submission = {
            "evidence_binding_sha256": material_review["evidence_binding_sha256"],
            "decisions": [{"claim_id": claim_id, "decision": "SUPPORTED",
                           "rationale": "Synthetic test-only evidence decision"}
                          for claim_id in material_review["material_claim_ids"]],
            "coverage_attestation": {"no_omitted_material_claims": True,
                                     "materiality_classification_correct": True},
        }
        auto_review_id = secrets.token_urlsafe(32)
        with reviewer_context(reviewer_id, state["run_id"], origin="synthetic",
                              review_id=auto_review_id):
            return hitl_approve_update(state, submission, submitted_review_id=auto_review_id)

    # B4: API mode — pause the graph via LangGraph interrupt(). The checkpointer
    # (set by the API server's build_graph) persists full state to SQLite, so the
    # review can outlive a process restart. On resume via Command(resume=...),
    # this node re-executes from the top and interrupt() returns the resume payload
    # instead of pausing again. hitl_node has no LLM calls, so re-execution is free
    # and cannot double-count cost. Fail-safe default is REJECT — never auto-publish.

    if os.environ.get("HITL_MODE") == "api":
        from langgraph.types import interrupt
        try:
            review_html = render_markdown_review_html(state.get("draft_markdown") or "")
        except PolicyError:
            return workflow.terminal("rendering_failed")
        decision = interrupt({
            "type": "hitl_review",
            "run_id": state["run_id"],
            "draft_sha256": workflow.identity(state)["draft_sha256"],
            "material_review": material_review,
            "material_review_error": review_error,
            "topic": state["topic"],
            "slug": state["slug"],
            "draft_review_html": review_html,
            "html_policy_version": HTML_POLICY_VERSION,
            # Favorable automated labels are withheld until evidence review.
            # Explicit unresolved semantic review obligations (Phase 4 Slice 1):
            # blocker-bearing rows are categorical; blocker-free unverified rows
            # are UVR-governed. Not hidden behind aggregate scores.
            "semantic_obligations": unresolved_semantic_obligations(state.get("grounding_report")),
            "claim_inventory_summary": claim_inventory_summary(state.get("claim_inventory")),
            "claim_completeness": CLAIM_COMPLETENESS,
            # Phase 4 Slice 2B: material + required-content obligations exposed
            # to the human reviewer so auto/API approval cannot bypass them
            # (spec §16). material_policy_pass is NOT final publication
            # eligibility — citation safety remains Slice 2c.
            "material_policy": material_policy_result(state).to_dict(),
            "unknown_requirement_obligations": unknown_requirement_obligations(
                material_policy_result(state),
                state.get("grounding_report"),
            ),
            # Phase 4 Slice 2C: citation obligations exposed so auto/API
            # approval cannot bypass missing/unsupported/misplaced citations.
            "citation_policy": citation_policy_result(state).to_dict(),
        }) or {}
        action = decision.get("action")
        if action == "approve":
            signoff = decision.get("signoff")
            if (isinstance(signoff, dict) and isinstance(signoff.get("coverage_attestation"), dict)
                    and signoff["coverage_attestation"].get("no_omitted_material_claims") is False
                    and isinstance(signoff.get("feedback"), str) and signoff["feedback"].strip()):
                return _hitl_traced(state, workflow.content_feedback(state, signoff["feedback"].strip()))
            return hitl_approve_update(state, signoff, submitted_review_id=decision.get("review_id"))
        if action == "feedback":
            fb = (decision.get("feedback") or "").strip()
            if fb:
                return _hitl_traced(state, workflow.content_feedback(state, fb))
        return _hitl_traced(state, {"hitl_status": "rejected", "hitl_feedback": None,
                                      **workflow.terminal("terminal_rejected")})


    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    console = Console()
    console.print(Panel(Text(f"DRAFT REVIEW — {state['topic']}"), style="orange1"))
    console.print(Text(state["draft_markdown"]))
    if review_error:
        console.print(Text(f"Evidence review unavailable: {review_error}. Use feedback or reject."))
    for claim in (material_review or {}).get("claims", []):
        console.print(Text(f"\nMaterial claim {claim['claim_id']}: {claim['claim_text']}"))
        for occurrence in claim["draft_contexts"]:
            console.print(Text(f"Draft context: {occurrence['context']['text']}"))
        if claim.get("local_proof"):
            console.print(Text(f"Local static proof: {claim['local_proof']}"))
        for span in claim["support_spans"]:
            console.print(Text(f"Evidence {span['evidence_id']} ({span['provenance']}): {span['quote']}"))
            console.print(Text(f"Source context: {span['source_context']['text']}"))
        for blocker in claim["blockers"]:
            console.print(Text(f"Limitation: {blocker['kind']}: {blocker['explanation']}"))

    while True:
        choice = input("\n[a]pprove / [r]eject / [f]eedback: ").strip().lower()
        if choice == 'a':
            if material_review is None:
                console.print(Text("Approval blocked: current evidence review is unavailable."))
                continue
            decisions = []
            for claim in material_review["claims"]:
                selected = input(f"{claim['claim_id']} [s]upported/[u]nsupported/[c]annot determine: ").strip().lower()
                decision = {"s": "SUPPORTED", "u": "UNSUPPORTED", "c": "CANNOT_DETERMINE"}.get(selected)
                rationale = input("Evidence rationale: ").strip()
                decisions.append({"claim_id": claim["claim_id"], "decision": decision,
                                  "rationale": rationale})
            no_omissions = input("Full draft checked: no omitted material claims? [y/N]: ").strip().lower() == "y"
            materiality_correct = input("Materiality classifications correct? [y/N]: ").strip().lower() == "y"
            if not no_omissions:
                feedback = input("Describe omitted claim or needed correction: ").strip()
                if feedback:
                    return _hitl_traced(state, workflow.content_feedback(state, feedback))
            reviewer_id = _cli_reviewer_identity()
            if reviewer_id is None:
                return {"hitl_status": "rejected", **workflow.terminal(
                    "execution_failed", "Reviewer authentication failed."
                )}
            submission = {"evidence_binding_sha256": material_review["evidence_binding_sha256"],
                          "decisions": decisions,
                          "coverage_attestation": {
                              "no_omitted_material_claims": no_omissions,
                              "materiality_classification_correct": materiality_correct}}
            cli_review_id = secrets.token_urlsafe(32)
            with reviewer_context(reviewer_id, state["run_id"], review_id=cli_review_id):
                return hitl_approve_update(state, submission, submitted_review_id=cli_review_id)
        elif choice == 'r':
            return _hitl_traced(state, {"hitl_status": "rejected", "hitl_feedback": None,
                                      **workflow.terminal("terminal_rejected")})
        elif choice == 'f':
            feedback = input("Feedback: ").strip()
            if feedback:
                return _hitl_traced(state, workflow.content_feedback(state, feedback))
        else:
            print("Enter a, r, or f.")


def _render_problem_framing(raw: str) -> str:
    return render_publication_markdown(raw).html


def _render_code_snippets(raw: str) -> str:
    if "```" in raw:
        # Markdown owns fenced code and any surrounding prose. Dropping text
        # outside fences would silently change the approved article.
        return render_publication_markdown(raw).html
    return f'<pre><code>{html_module.escape(raw)}</code></pre>'

def _render_takeaways(raw: str) -> str:
    return render_publication_markdown(raw).html


def _render_occurrence_bound_citations(state: AgentState, fragments: dict, cite) -> dict:
    """Render each approved section with one marker per exact Markdown anchor."""
    headings = (
        ("problem_framing", "Problem Framing"),
        ("technical_dive", "Technical Deep-Dive"),
        ("code_snippets", "Code"),
        ("takeaways", "Takeaways"),
    )
    draft_md = state["draft_markdown"]
    sections = state["draft_sections"]
    numbering = evidence_numbering(cite.attached_evidence_ids)
    expected_groups = [g for g in cite.anchor_groups if g.get("attached_evidence_ids")]
    if len(numbering) != len(set(cite.attached_evidence_ids)):
        raise PolicyError("citation numbering is incomplete")
    rendered = {}
    placed = 0
    cursor = 0
    observed_citations = []
    for section, title in headings:
        header = f"## {title}\n"
        header_at = draft_md.find(header, cursor)
        if header_at < 0:
            raise PolicyError("approved section heading is missing")
        start = header_at + len(header)
        raw = sections[section]
        if draft_md[start:start + len(raw)] != raw:
            raise PolicyError("citation section differs from approved draft")
        annotated, markers = occurrence_marked_markdown(
            raw, section_start=start, groups=cite.anchor_groups, numbering=numbering,
        )
        if section == "code_snippets" and "```" not in raw:
            annotated_html = f"<pre><code>{html_module.escape(annotated)}</code></pre>"
        else:
            annotated_html = render_publication_markdown(annotated).html
        marked_html = replace_rendered_occurrence_markers(annotated_html, markers)
        fragment = sanitize_fragment(marked_html)
        if initial_content_key(fragment.html) != initial_visible_key(fragments[section].html):
            raise PolicyError("citation rendering changed approved section structure")
        observed_citations.extend(value for kind, value in initial_visible_key(fragment.html)
                                  if kind == "citation")
        rendered[section] = fragment
        placed += len(markers)
        cursor = start + len(raw)
    if placed != len(expected_groups):
        raise PolicyError("citation anchor is outside approved article sections")
    expected_citations = [",".join(str(numbering[eid]) for eid in g["attached_evidence_ids"])
                          for g in sorted(expected_groups,
                                          key=lambda g: (g["anchor_end"], g["anchor_start"]))]
    if observed_citations != expected_citations:
        raise PolicyError("citation markers do not match approved occurrence order")
    return rendered


def _approve_html_update(state: AgentState) -> dict:
    """Record Gate 2 approval and, only when enabled, its live remote parent."""
    reviewer_id = current_reviewer_id(state.get("run_id"))
    origin = current_reviewer_origin(state.get("run_id"))
    if (reviewer_id is None or not approval_origin_valid(state, 1) or not receipt_valid(state)
            or not initial_equivalence_valid(state) or
            not ((origin == "authenticated" and not reviewer_id.startswith("test:")) or
                 (origin == "synthetic" and reviewer_id.startswith("test:") and
                  test_auto_reviewer_id() == reviewer_id))):
        return {"html_review_status": "rejected", **workflow.terminal(
            "execution_failed", "Gate 2 reviewer authentication or Gate 1 identity is missing."
        )}
    html = state.get("html_output") or ""
    sha = state.get("html_sha256") or (sha256_utf8(html) if html else None)
    if not html or not sha or sha != sha256_utf8(html):
        return {"html_review_status": "rejected", **workflow.terminal("terminal_rejected")}

    expected_remote = None
    errors = list(state.get("error_log") or [])
    if os.environ.get("GIT_PUSH_ENABLED", "false").lower() == "true":
        try:
            expected_remote = _capture_remote_main_sha()
            if not expected_remote:
                raise RuntimeError("remote main SHA was unavailable")
        except Exception as exc:
            # The human approval remains a truthful review decision, but git_node
            # will refuse to mutate the site without this approval-time parent.
            errors.append(f"[hitl_html] remote parent capture failed: {safe_exception(exc)}")

    payload = {
        "html_review_status": "approved",
        "approved_html_sha256": sha,
        "publish_expected_remote_sha": expected_remote,
        "gate2_reviewer_id": reviewer_id,
        "gate2_review_origin": current_reviewer_origin(state.get("run_id")),
    }
    if errors != list(state.get("error_log") or []):
        payload["error_log"] = errors
    return payload



def hitl_html_node(state: AgentState) -> dict:
    """
    P2 second HITL gate (post-render). The human reviews the GENERATED HTML before publish.
      approve         -> git (publish)
      reject          -> END (nothing published)
      request_changes -> html_revise -> this gate, with at most two layout attempts.
    Content stays frozen; layout feedback cannot re-enter the content quality episode.
    No LLM calls, so interrupt() re-execution on resume is free. Fail-safe default is REJECT.
    """
    try:
        require_safe_output("hitl_html_node", state)
    except GuardrailViolation:
        return workflow.terminal("policy_blocked", "Content rejected by privacy guardrail.")

    if state.get("terminal_status"):
        return {}
    if workflow.resource_stopped(state):
        return workflow.terminal("resource_exhausted")
    if not state.get("html_output"):
        return {"html_review_status": "rejected", **workflow.terminal("rendering_failed")}
    if not approval_origin_valid(state, 1):
        return {"html_review_status": "rejected", **workflow.terminal(
            "execution_failed", "Gate 1 approval origin is invalid for this runtime."
        )}
    if not initial_equivalence_valid(state):
        return {"html_review_status": "rejected", **workflow.terminal(
            "rendering_failed", "Initial HTML content differs from the approved draft."
        )}

    if os.environ.get("HITL_AUTO_APPROVE") == "1":
        reviewer_id = test_auto_reviewer_id()
        if reviewer_id is None:
            return {"html_review_status": "rejected", **workflow.terminal(
                "execution_failed", "Auto-approval requires isolated test identity and disabled publishing."
            )}
        with reviewer_context(reviewer_id, state["run_id"], origin="synthetic"):
            return _approve_html_update(state)

    if os.environ.get("HITL_MODE") == "api":
        from langgraph.types import interrupt
        decision = interrupt({
            "type": "hitl_html_review",
            "run_id": state["run_id"],
            "topic": state["topic"],
            "slug": state["slug"],
            "html_filename": state.get("html_filename"),
            "html_output": state.get("html_output"),
            "html_sha256": state.get("html_sha256"),
            "html_policy_version": state.get("html_policy_version") or HTML_POLICY_VERSION,
            "validation_warnings": [e for e in state.get("error_log", []) if "html_gen" in e],
            "grounding_score": state.get("grounding_score", 0.0),
        }) or {}
        action = decision.get("action")
        if action == "approve":
            return _approve_html_update(state)
        # /feedback endpoint sends action="feedback"; accept "request_changes" as an alias.
        if action in ("request_changes", "feedback"):
            note = (decision.get("feedback") or "").strip()
            if note:
                # Layout/design/positioning only — content is frozen after the draft gate.
                return workflow.layout_feedback(state, note)
        return {"html_review_status": "rejected", **workflow.terminal("terminal_rejected")}

    # CLI interactive
    from rich.console import Console
    from rich.panel import Panel
    console = Console()
    preview = Path("outputs/preview") / f"{state['slug']}.html"
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_text(state["html_output"], encoding="utf-8")
    console.print(Panel(f"[bold]HTML REVIEW — {state['topic']}[/bold]", style="cyan"))
    console.print(f"Rendered file  : {state.get('html_filename')}")
    console.print(f"Open in browser: file://{preview.resolve()}")
    warnings = [e for e in state.get("error_log", []) if "html_gen" in e]
    if warnings:
        console.print(f"[yellow]Validation warnings:[/yellow] {'; '.join(warnings)}")
    while True:
        choice = input("\n[a]pprove (publish) / [c]hanges to LAYOUT (revise) / [r]eject (discard): ").strip().lower()
        if choice == "a":
            reviewer_id = _cli_reviewer_identity()
            if reviewer_id is None:
                return {"html_review_status": "rejected", **workflow.terminal(
                    "execution_failed", "Reviewer authentication failed."
                )}
            with reviewer_context(reviewer_id, state["run_id"]):
                return _approve_html_update(state)
        if choice == "r":
            return {"html_review_status": "rejected", **workflow.terminal("terminal_rejected")}
        if choice == "c":
            note = input("Design/layout/positioning change (NOT content): ").strip()
            if note:
                return workflow.layout_feedback(state, note)


def route_after_html_review(state: AgentState) -> str:
    """approved -> git; changes -> html_revise; anything else -> END."""
    from langgraph.graph import END
    log = get_logger("router")
    if state.get("terminal_status") or workflow.resource_stopped(state):
        return END
    status = state.get("html_review_status", "rejected")
    log.info("html_review.decision", run_id=state["run_id"], status=status)
    if status == "approved":
        return "git"
    if status == "changes":
        return "html_revise"
    return END


# NODE: html_gen_node

def _article_shell_fields(state: AgentState) -> dict:
    draft = state.get("draft_sections") or {}
    series_context = state.get("series_context", "Learning Log")
    series_label = series_context.split("·")[0].strip() if "·" in series_context else series_context
    raw_pf = draft.get("problem_framing", "")
    meta_desc = raw_pf[:155]
    if len(raw_pf) > 155 and "." in meta_desc:
        meta_desc = meta_desc[:meta_desc.rfind(".") + 1]
    word_count = len((state.get("draft_markdown") or "").split())
    return {
        "topic": state["topic"],
        "slug": state["slug"],
        "meta_description": meta_desc,
        "series_label": series_label,
        "breadcrumb_section": series_label,
        "read_time": str(max(5, word_count // 200)),
    }


def html_gen_node(state: AgentState) -> dict:
    try:
        require_safe_output("html_gen_node", state)
    except GuardrailViolation:
        return workflow.terminal("policy_blocked", "Content rejected by privacy guardrail.")

    if not approval_origin_valid(state, 1) or not receipt_valid(state):
        return workflow.terminal("execution_failed", "Gate 1 approval origin is invalid for this runtime.")
    log = get_logger("html_gen_node")
    t_start = time.time()
    filename = f"{state['slug']}.html"
    existing_latency = dict(state.get("latency_ms") or {})
    error_log = list(state.get("error_log") or [])
    policy_diagnostics = list(state.get("policy_diagnostics") or [])

    if state.get("total_cost_usd", 0) >= COST_GATE_USD:
        log.warning("html_gen.cost_gate_hit", run_id=state["run_id"])
        existing_latency["html_gen"] = 0
        return {"html_output": None, "html_filename": None, "article_body_html": None,
                "html_sha256": None, "html_policy_version": HTML_POLICY_VERSION,
                "approved_html_sha256": None, "initial_html_equivalence": None,
                "latency_ms": existing_latency}

    draft = state.get("draft_sections", {})
    run_id = state["run_id"]
    td_tokens, td_cost = 0, 0.0

    try:
        initial_source_identity(state)
        if state.get("claim_inventory") is not None:
            cite_gate = evaluate_citation_policy(state=state)
            if not citation_policy_passed(cite_gate):
                existing_latency["html_gen"] = int((time.time() - t_start) * 1000)
                error_log.append("[html_gen] citation policy failure; HTML generation blocked")
                return {
                    "html_output": None,
                    "html_filename": None,
                    "article_body_html": None,
                    "html_sha256": None,
                    "html_policy_version": HTML_POLICY_VERSION,
                    "approved_html_sha256": None, "initial_html_equivalence": None,
                    "latency_ms": existing_latency,
                    "error_log": error_log,
                    "policy_diagnostics": policy_diagnostics + [cite_gate.to_dict()],
                }

        framing = sanitize_fragment(_render_problem_framing(
            draft.get("problem_framing", "No problem framing available.")
        ))
        code = sanitize_fragment(_render_code_snippets(draft.get("code_snippets", "")))
        takeaways = sanitize_fragment(_render_takeaways(draft.get("takeaways", "")))

        dive = render_publication_markdown(draft.get("technical_dive", ""))

        for section, fragment in (
            ("problem_framing", framing), ("technical_dive", dive),
            ("code_snippets", code), ("takeaways", takeaways),
        ):
            assert_section_equivalent(section, draft[section], fragment.html)

        citations_html = _citations_html_for_state(state)
        if state.get("claim_inventory") is not None:
            cite = evaluate_citation_policy(state=state)
            marked = _render_occurrence_bound_citations(state, {
                "problem_framing": framing, "technical_dive": dive,
                "code_snippets": code, "takeaways": takeaways,
            }, cite)
            framing, dive, code, takeaways = (marked[key] for key in (
                "problem_framing", "technical_dive", "code_snippets", "takeaways"
            ))
        article = assemble_trusted_article(
            **_article_shell_fields(state),
            problem_framing=framing,
            technical_dive=dive,
            code_snippets=code,
            takeaways=takeaways,
            citations_html=citations_html,
        )
        require_safe_output("rendered_article", article.html, article.body_html)
        equivalence_receipt = initial_equivalence_receipt(state, article.body_html)
    except GuardrailViolation:
        return workflow.terminal("policy_blocked", "Rendered content rejected by privacy guardrail.")
    except PolicyError as exc:
        existing_latency["html_gen"] = int((time.time() - t_start) * 1000)
        error_log.append(f"[html_gen] policy failure: {exc}")
        log.error("html_gen.policy_failed", run_id=run_id, error=safe_exception(exc))
        if exc.diagnostic is not None:
            policy_diagnostics.append({"stage": "html_gen", **exc.diagnostic})
        return {
            "html_output": None,
            "html_filename": None,
            "article_body_html": None,
            "html_sha256": None,
            "html_policy_version": HTML_POLICY_VERSION,
            "approved_html_sha256": None, "initial_html_equivalence": None,
            "total_tokens": state.get("total_tokens", 0) + td_tokens,
            "total_cost_usd": state.get("total_cost_usd", 0) + td_cost,
            "latency_ms": existing_latency,
            "error_log": error_log,
            "policy_diagnostics": policy_diagnostics,
        }

    latency = int((time.time() - t_start) * 1000)
    existing_latency["html_gen"] = latency
    log.info("html_gen.complete", run_id=run_id, filename=filename,
             html_sha256=article.sha256, latency_ms=latency,
             td_tokens=td_tokens, td_cost=round(td_cost, 5))
    return {
        "html_output": article.html,
        "html_filename": filename,
        "article_body_html": article.body_html,
        "html_sha256": article.sha256,
        "html_policy_version": article.policy_version,
        "approved_html_sha256": None,
        "initial_html_equivalence": equivalence_receipt,
        # A local/tracking ref here can be stale by the time a human approves.
        # Gate 2 captures the remote parent instead.
        "publish_expected_remote_sha": None,
        "total_tokens": state.get("total_tokens", 0) + td_tokens,
        "total_cost_usd": state.get("total_cost_usd", 0) + td_cost,
        "latency_ms": existing_latency,
        "error_log": error_log,
        "policy_diagnostics": policy_diagnostics,
    }


def html_revise_node(state: AgentState) -> dict:
    """Layout revision of the sanitized article-body fragment only. Trusted shell is immutable."""
    if not approval_origin_valid(state, 1) or not receipt_valid(state):
        return workflow.terminal("execution_failed", "Gate 1 approval origin is invalid for this runtime.")
    if not initial_equivalence_valid(state):
        return workflow.terminal("rendering_failed", "Initial HTML structure is stale or invalid.")
    try:
        require_safe_run_input(state)
        require_safe_evidence(state)
    except GuardrailViolation:
        return workflow.terminal("policy_blocked", "Content rejected by runtime guardrail.")
    t0 = time.time()
    log = get_logger("html_revise")
    original_body = state.get("article_body_html") or ""
    original_html = state.get("html_output") or ""
    note = state.get("html_feedback") or ""
    errors = list(state.get("error_log") or [])
    policy_diagnostics = list(state.get("policy_diagnostics") or [])
    citations_html = _citations_html_for_state(state)

    system = Path("prompts/html_revise_system.md").read_text(encoding="utf-8")
    user = (
        "Apply ONLY these design/structure/formatting/positioning changes to the ARTICLE BODY "
        "fragment. Do NOT add, remove, reword, or reorder any sentence, claim, or code line. "
        "Do NOT include <html>, <head>, <body>, navigation, CSS, citations, footer, or JSON-LD. "
        "Return ONLY the revised body HTML fragment.\n\n"
        f"CHANGES REQUESTED:\n{note}\n\n"
        f"CURRENT BODY HTML:\n{original_body}"
    )
    client = _get_client()
    resp = _llm_call(client, model=DEEPSEEK_MODEL,
                     messages=[{"role": "system", "content": system},
                               {"role": "user", "content": user}],
                     temperature=0)
    usage = resp.usage
    cost = round(usage.prompt_tokens / 1_000_000 * DEEPSEEK_INPUT_COST_PER_M
                 + usage.completion_tokens / 1_000_000 * DEEPSEEK_OUTPUT_COST_PER_M, 6)

    lat = dict(state.get("latency_ms", {}))
    lat["html_revise"] = int((time.time() - t0) * 1000)
    base_out = {
        "html_feedback": None,
        "approved_html_sha256": None,
        "total_tokens": state.get("total_tokens", 0) + usage.total_tokens,
        "total_cost_usd": round(state.get("total_cost_usd", 0.0) + cost, 6),
        "latency_ms": lat,
        "policy_diagnostics": policy_diagnostics,
    }
    try:
        require_safe_provider_response(resp)
    except GuardrailViolation:
        return {**{k: v for k, v in base_out.items() if k not in ("approved_html_sha256", "html_feedback")},
                **workflow.terminal("policy_blocked", "Provider output rejected by privacy guardrail.")}
    raw_revised = re.sub(r"^```(?:html)?\s*|\s*```$", "", resp.choices[0].message.content.strip()).strip()
    try:
        original_key = initial_visible_key(original_body)
        if initial_visible_key(raw_revised) != original_key:
            raise PolicyError("revision changes approved content or structure")
        revised_frag = sanitize_fragment(raw_revised)
        if initial_visible_key(revised_frag.html) != original_key:
            raise PolicyError("revision sanitization changes approved content or structure")
    except PolicyError as exc:
        del raw_revised
        errors.append(f"html_revise: revision DISCARDED ({exc}); kept original")
        log.warning("html_revise.discarded", run_id=state["run_id"], reason="structure_or_sanitizer")
        if exc.diagnostic is not None:
            policy_diagnostics.append({"stage": "html_revise", **exc.diagnostic})
        return {**base_out, "html_output": original_html, "article_body_html": original_body,
                "html_sha256": state.get("html_sha256"),
                "html_policy_version": HTML_POLICY_VERSION, "error_log": errors,
                "policy_diagnostics": policy_diagnostics}
    del raw_revised

    if not revised_frag.html.strip():
        errors.append("html_revise: revision DISCARDED (empty body); kept original")
        log.warning("html_revise.discarded", run_id=state["run_id"], reason="empty")
        return {**base_out, "html_output": original_html, "article_body_html": original_body,
                "html_sha256": state.get("html_sha256"),
                "html_policy_version": HTML_POLICY_VERSION, "error_log": errors}
    try:
        article = reassemble_from_body(
            **_article_shell_fields(state),
            body_html=revised_frag.html,
            citations_html=citations_html,
        )
        if initial_visible_key(article.body_html) != original_key:
            raise PolicyError("reassembled revision changed approved structure")
    except PolicyError as exc:
        errors.append(f"html_revise: revision DISCARDED (reassemble: {exc}); kept original")
        log.warning("html_revise.discarded", run_id=state["run_id"], reason="reassemble")
        if exc.diagnostic is not None:
            policy_diagnostics.append({"stage": "html_revise", **exc.diagnostic})
        return {**base_out, "html_output": original_html, "article_body_html": original_body,
                "html_sha256": state.get("html_sha256"),
                "html_policy_version": HTML_POLICY_VERSION, "error_log": errors,
                "policy_diagnostics": policy_diagnostics}

    log.info("html_revise.applied", run_id=state["run_id"], cost=cost,
             html_sha256=article.sha256)
    return {
        **base_out,
        "html_output": article.html,
        "article_body_html": article.body_html,
        "html_sha256": article.sha256,
        "html_policy_version": article.policy_version,
        "publish_expected_remote_sha": None,
        "error_log": errors,
    }




_CATEGORY_LABELS = {
    "concept-exploration": "Concept Exploration",
    "project-deep-dives": "Project Deep Dives",
    "field-notes": "Field Notes",
}


def _derive_excerpt(state: AgentState, max_len: int = 220) -> str:
    """Plain-text excerpt for the Learning Log card, from the (frozen) problem framing.
    No LLM call — strips markdown and truncates at a word boundary."""
    sections = state.get("draft_sections") or {}
    raw = sections.get("problem_framing") or state.get("draft_markdown") or ""
    text = re.sub(r"[#*`_>\[\]]", "", raw)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        text = text[:max_len].rsplit(" ", 1)[0] + "…"
    return text or "A technical deep dive."


def _build_index_card(filename: str, title: str, category: str, excerpt: str) -> str:
    """Build one Learning Log <a class="article-card"> block, matching index.html's exact
    indentation so insertion produces a minimal, clean diff."""
    now = datetime.datetime.now(datetime.timezone.utc)
    datetime_attr = now.strftime("%Y-%m-%d")
    display_date = f"{now.strftime('%B')} {now.day}, {now.year}"
    label = _CATEGORY_LABELS.get(category, "Concept Exploration")
    safe_title = html_module.escape(title)
    safe_excerpt = html_module.escape(excerpt)
    return (
        f'                    <a href="{filename}" class="article-card" data-category="{category}">\n'
        f'                        <time class="article-date" datetime="{datetime_attr}">{display_date}</time>\n'
        f'                        <h3 class="article-title">{safe_title}</h3>\n'
        f'                        <p class="article-excerpt">\n'
        f'                            {safe_excerpt}\n'
        f'                        </p>\n'
        f'                        <div class="article-tags">\n'
        f'                            <span class="article-tag">{label}</span>\n'
        f'                        </div>\n'
        f'                    </a>'
    )


def _update_index_html(repo_path: Path, filename: str, title: str, category: str,
                       excerpt: str, log, run_id: str) -> tuple[bool, str]:
    """Insert (newest-first) or update-in-place the Learning Log card for this article.
    Idempotent: re-publishing the same slug REPLACES its card instead of duplicating.
    Non-fatal: if index.html or the grid anchor is missing, skip and let the publish proceed."""
    index_path = repo_path / "index.html"
    if not index_path.exists():
        log.warning("index.not_found", run_id=run_id, path=str(index_path))
        return False, "index.html not found"

    html = index_path.read_text(encoding="utf-8")
    anchor = '<div class="articles-grid" id="articlesGrid">'
    if anchor not in html:
        log.warning("index.anchor_missing", run_id=run_id)
        return False, "articles-grid anchor missing"

    card = _build_index_card(filename, title, category, excerpt)
    existing = re.compile(r'[ \t]*<a href="' + re.escape(filename) + r'"[^>]*>.*?</a>\n?', re.DOTALL)
    if existing.search(html):
        new_html, action = existing.sub(card + "\n", html, count=1), "updated"
    else:
        new_html, action = html.replace(anchor, anchor + "\n" + card, 1), "inserted"

    index_path.write_text(new_html, encoding="utf-8")
    log.info("index.updated", run_id=run_id, action=action, href=filename)
    return True, action


# NODE: git_node

def git_node(state: AgentState) -> dict:
    """
    Push the generated HTML to themachinist-website repo via feature branch.

    Workflow:
        1. Write HTML to ../themachinist-website/<slug>.html
        2. Create and checkout feature/article-<slug>
        3. Commit with standardized message
        4. Diff vs main — if only new file, merge; if existing files changed, tag first
        5. Keep last 5 tags, delete feature branch after merge
        6. Set git_status to "merged", "tagged_and_merged", or "failed"

    Every git operation is wrapped in try/except. Failure does NOT crash the
    pipeline — the article HTML is already saved in outputs/articles/.
    """
    if state.get("terminal_status") == "policy_blocked":
        return workflow.terminal("policy_blocked")
    try:
        require_safe_output("git_node", state)
    except GuardrailViolation:
        return workflow.terminal("policy_blocked", "Content rejected by privacy guardrail.")

    import git
    from git.exc import GitCommandError
    from config import THEMACHINIST_REPO_PATH


    log = get_logger("git_node")
    t_start = time.time()

    slug = state.get("slug", "draft")
    branch = f"feature/article-{slug}"
    filename = state.get("html_filename")
    html_content = state.get("html_output")
    topic = state.get("topic", slug)

    existing_latency = dict(state.get("latency_ms") or {})
    existing_latency["git"] = 0
    error_log = list(state.get("error_log") or [])

    def _fail(msg: str) -> dict:
        log.error("git.failed", run_id=state["run_id"], error=msg)
        error_log.append(f"[git_node] {msg}")
        return {
            "branch_name": branch,
            "git_status": "failed",
            **workflow.terminal("execution_failed", "Local Git/archive action failed."),
            "git_commit_sha": None,
            "latency_ms": existing_latency,
            "error_log": error_log,
        }

    def _archive_approved_html() -> dict | None:
        archive_path = Path("outputs/articles") / filename
        try:
            if evidence_v2.contract(state) == evidence_v2.V2:
                # A candidate must never overwrite another approved artifact.
                archive_path.parent.mkdir(parents=True, exist_ok=True)
                if not archive_path.exists():
                    import tempfile
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=archive_path.parent,
                                                     delete=False) as staged:
                        staged.write(html_content)
                        staged.flush()
                        os.fsync(staged.fileno())
                    try:
                        try:
                            os.link(staged.name, archive_path)
                        except FileExistsError:
                            pass
                    finally:
                        Path(staged.name).unlink()
            else:
                _atomic_write_utf8(archive_path, html_content)
            archived = archive_path.read_bytes()
            if hashlib.sha256(archived).hexdigest() != current_sha or archived != html_content.encode("utf-8"):
                return _fail("archive bytes do not match approved HTML")
        except Exception as exc:
            return _fail(f"archive write failed: {safe_exception(exc)}")
        return None

    if (not approval_origin_valid(state, 1) or not approval_origin_valid(state, 2)
            or not receipt_valid(state) or not initial_equivalence_valid(state)):
        return _fail("missing authenticated Gate 1 or Gate 2 reviewer identity")

    if not html_content or not filename:
        return _fail("No HTML content or filename — nothing to push")

    current_sha = sha256_utf8(html_content)
    approved = state.get("approved_html_sha256")
    declared = state.get("html_sha256")
    if not approved or approved != current_sha or declared != current_sha:
        return _fail("approved_html_sha256 does not match current trusted HTML")

    git_push_enabled = os.environ.get("GIT_PUSH_ENABLED", "false").lower() == "true"
    if not git_push_enabled:
        archive_failure = _archive_approved_html()
        if archive_failure:
            return archive_failure
        log.info("git.dry_run", run_id=state["run_id"], branch=branch,
                 note="GIT_PUSH_ENABLED is not true — skipping git operations")
        existing_latency["git"] = int((time.time() - t_start) * 1000)
        return {
            "branch_name": branch,
            "git_status": "dry_run",
            "git_commit_sha": None,
            "latency_ms": existing_latency,
            "error_log": error_log,
        }

    repo_path = Path(THEMACHINIST_REPO_PATH).resolve()
    from agent.publish_target import evaluate_publish_target
    decision = evaluate_publish_target(repo_path=str(repo_path))
    if not decision.allowed:
        log.error("git.publish_target_denied", run_id=state["run_id"],
                  target=decision.target, reason=decision.reason)
        return _fail(f"publish target denied: {decision.reason}")

    if not repo_path.exists():
        log.error("git.repo_not_found", run_id=state["run_id"], path=str(repo_path))
        error_log.append(f"[git_node] Repo not found at {repo_path}")
        return {
            "branch_name": branch,
            "git_status": "failed",
            **workflow.terminal("execution_failed", "Local Git/archive action failed."),
            "git_commit_sha": None,
            "latency_ms": existing_latency,
            "error_log": error_log,
        }

    git_status = "failed"
    git_commit_sha = None
    repo = None
    original_branch = "main"

    try:
        repo = git.Repo(str(repo_path))
        original_branch = repo.active_branch.name

        expected_remote = state.get("publish_expected_remote_sha")
        if not isinstance(expected_remote, str) or not re.fullmatch(r"[0-9a-f]{40}", expected_remote):
            return _fail("missing approved remote parent captured at Gate 2 approval")
        if "main" not in repo.heads:
            return _fail("site repository has no main branch")
        if original_branch != "main":
            return _fail("site repository is not checked out on main; refusing local merge")
        if repo.is_dirty(untracked_files=True):
            return _fail("site repository worktree is not clean; refusing local merge")
        if repo.heads.main.commit.hexsha != expected_remote:
            return _fail(
                "approved remote parent does not match local main; refusing local merge"
            )
        observed_remote = _capture_remote_main_sha()
        if observed_remote != expected_remote:
            return _fail(
                "remote main changed after Gate 2 approval; local merge aborted"
            )

        archive_failure = _archive_approved_html()
        if archive_failure:
            return archive_failure

        # 1. Write html to the website repo
        dest_path = repo_path / filename
        _atomic_write_utf8(dest_path, html_content)
        written = dest_path.read_bytes()
        if hashlib.sha256(written).hexdigest() != current_sha or written != html_content.encode("utf-8"):
            raise RuntimeError("git workspace bytes do not match approved HTML")

        # P2.2: insert/update the Learning Log card in index.html (same commit).
        index_ok, _index_action = _update_index_html(
            repo_path, filename, topic,
            state.get("category", "concept-exploration"),
            _derive_excerpt(state), log, state["run_id"])
        if not index_ok:
            error_log.append("[git_node] index.html not updated (anchor/file missing) — article still published")

        # 2. Create and checkout feature branch
        if branch in repo.heads:
            repo.delete_head(branch, force=True)

        new_branch = repo.create_head(branch)
        new_branch.checkout()

        # 3. Stage and commit
        repo.index.add([filename] + (["index.html"] if index_ok else []))
        commit_msg = f"feat: add {topic} article [content-agent]"
        commit = repo.index.commit(commit_msg)

        # 4. Diff vs main to decide merge strategy
        main_commit = repo.commit("main")
        diff_index = main_commit.diff(commit)

        # index.html is updated on EVERY publish; exclude it so a brand-new article still
        # reports "merged" (and a real re-publish still reports "tagged_and_merged").
        changed_files = [d.b_path for d in diff_index
                         if d.change_type in ("M", "D", "R") and d.b_path != "index.html"]
        new_files = [d.b_path for d in diff_index if d.change_type == "A"]

        # 5. Merge or tag-then-merge
        if changed_files:
            date_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d")
            tag_name = f"v-{date_str}-{slug}"
            existing_tag_names = [t.name for t in repo.tags]
            if tag_name in existing_tag_names:
                repo.delete_tag(tag_name)

            repo.create_tag(tag_name, ref=main_commit, message=f"Pre-merge state before {branch}")
            # Keep last 5 tags only
            tags = sorted(repo.tags, key=lambda t: t.commit.committed_datetime if t.commit else 0, reverse=True)
            for old_tag in tags[5:]:
                repo.delete_tag(old_tag)

            repo.heads.main.checkout()
            repo.git.merge(branch, no_ff=True)
            git_status = "tagged_and_merged"

        else:
            repo.heads.main.checkout()
            repo.git.merge(branch, no_ff=True)
            git_status = "merged"

        # 6. Delete the feature branch
        repo.delete_head(branch, force=True)

        git_commit_sha = repo.heads.main.commit.hexsha
        blob = repo.commit(git_commit_sha).tree / filename
        committed = blob.data_stream.read()
        if hashlib.sha256(committed).hexdigest() != current_sha:
            raise RuntimeError("committed article bytes do not match approved HTML")

        log.info("git.success", run_id=state["run_id"], branch=branch,
             status=git_status, git_commit_sha=git_commit_sha,
             changed_files=len(changed_files),
             new_files=len(new_files))

    except GitCommandError as e:
        git_status = "failed"
        log.error("git.command_error", run_id=state["run_id"], error=safe_exception(e))
        error_log.append(f"[git_node] Git command failed: {safe_exception(e)}")

    except Exception as e:
        git_status = "failed"
        log.error("git.unexpected_error", run_id=state["run_id"], error=safe_exception(e))
        error_log.append(f"[git_node] Unexpected error: {safe_exception(e)}")

    finally:
        # Restore original branch if we have a repo reference
        if repo is not None:
            try:
                if repo.active_branch.name != original_branch:
                    repo.heads[original_branch].checkout()
            except Exception:
                pass

    latency = int((time.time() - t_start) * 1000)
    existing_latency["git"] = latency
    return {
        "branch_name": branch,
        "git_status": git_status,
        **(workflow.terminal("execution_failed", "Local Git/archive action failed.")
           if git_status == "failed" else {}),
        "git_commit_sha": git_commit_sha,
        "latency_ms": existing_latency,
        "error_log": error_log,
    }



# EDGE FUNCTIONS (routing logic)

# Claim-completeness vs the draft is unknown for model-extracted verdict
# sets and is not an acceptance condition in this slice.
CLAIM_COMPLETENESS = "unknown"


def material_policy_result(state: AgentState) -> MaterialPolicyResult:
    """Evaluate the Phase-4 Slice-2b material + required-content policy for the
    current state. Pure/deterministic; no provider calls. Recomputed on demand
    from the current claim inventory + grounding report + draft sha, so a stale
    material result can never certify a revised draft (spec §11, §12)."""
    episode_state = {**state, "iterations": state.get("quality_attempts", 0)}
    return evaluate_material_policy(state=episode_state, max_iterations=workflow.QUALITY_ATTEMPTS)


def material_policy_accepted(state: AgentState) -> bool:
    """True only when the material + required-content policy passes for the
    current artifact. Absent inventory (pre-2A/hand-built) passes, preserving
    Slice-1 behavior; a present-but-stale or failing inventory fails closed."""
    return material_policy_passed(material_policy_result(state))


def citation_policy_result(state: AgentState) -> CitationPolicyResult:
    """Evaluate Slice-2c citation policy for the current state. Pure; no
    provider calls. Recomputed on demand from inventory + grounding + draft
    sha so a stale plan cannot certify a revised draft."""
    return evaluate_citation_policy(state=state)


def citation_policy_accepted(state: AgentState) -> bool:
    """True only when citation policy passes. Absent inventory (pre-2A) passes,
    preserving Slice-1 behavior."""
    return citation_policy_passed(citation_policy_result(state))


def publication_safety_accepted(state: AgentState) -> bool:
    """Deterministic publication-safety conjunction (Slice 2c spec §20).

    Not a composite score. Reflection cannot override any conjunct.
    This is NOT a human publication decision and does not publish.
    """
    return (
        semantic_verification_accepted(state)
        and material_policy_accepted(state)
        and citation_policy_accepted(state)
    )


def publication_safety_pass(state: AgentState) -> bool:
    """Spec name for the publication-safety conjunction. Does not publish."""
    return publication_safety_accepted(state)


def unverified_rate(grounding_report: list | None) -> float | None:
    """Exact unverified / N, or None when UVR is not deterministically computable."""
    if not grounding_report:
        return None
    n_unverified = sum(1 for row in grounding_report if row.get("status") == "unverified")
    return n_unverified / len(grounding_report)


def unverified_claims(grounding_report: list | None) -> list[str]:
    """Same claim extraction draft_node injects into revision feedback."""
    return [
        (row.get("claim") or "").strip()
        for row in (grounding_report or [])
        if row.get("status") == "unverified" and (row.get("claim") or "").strip()
    ]


# Phase 4 Slice 1 (D-2026-09-14-05): blocker policy generalized across statuses.
# ANY valid semantic row carrying an applicable structured blocker — contradiction
# or claim-invalidating limitation — blocks semantic acceptance, whether the row
# is WEAK or UNVERIFIED. The blocker never changes the row's semantic status;
# it changes acceptance of the artifact.
BLOCKING_SEMANTIC_BLOCKER_KINDS = frozenset({"contradiction", "limitation"})

# Future Phase-4 target (documented, NOT implemented): a limitation that is
# accurately represented inside the claim itself may eventually be considered
# resolved/non-blocking. That requires a deterministic representation check;
# until then every emitted applicable limitation is blocking.


def _row_is_valid_semantic_row(row: dict) -> bool:
    """A row's blockers are categorical only when the row's analysis is valid.

    Rows without ``analysis_validity`` (hand-built or pre-engine telemetry rows)
    are treated as valid. Engine INVALID rows failed structural validation, so
    their blockers are not categorical authority — those rows already fail
    closed upstream (invalid adjudication => verification error/parse failure)
    and still count as unverified rows for UVR.
    """
    validity = row.get("analysis_validity")
    return validity is None or str(validity).upper() != "INVALID"


def unresolved_semantic_obligations(grounding_report: list | None) -> list[dict]:
    """Deterministic inventory of unresolved semantic review obligations.

    One obligation per emitted row that is NOT cleanly resolved under current
    policy — this makes unresolved verifier findings explicit instead of hiding
    them behind aggregate scores:

    - VALID weak/unverified row with an applicable structured blocker
      (contradiction/limitation) -> ``blocking=True`` obligation; blocks
      semantic acceptance categorically;
    - blocker-free unverified row -> ``blocking=False`` obligation; governed by
      the historical UVR policy, not individually categorical.

    Blocker-free weak rows and verified rows are resolved under current policy
    and produce no obligation. Resolution is always "unresolved" here — no
    remediation is recorded against the current artifact yet.
    """
    obligations: list[dict] = []
    for row in grounding_report or []:
        status = row.get("status")
        if status not in ("weak", "unverified"):
            continue
        blockers: list[dict] = []
        if _row_is_valid_semantic_row(row):
            blockers = [
                copy.deepcopy(b)
                for b in (row.get("blockers") or [])
                if isinstance(b, dict) and b.get("kind") in BLOCKING_SEMANTIC_BLOCKER_KINDS
            ]
        if not blockers and status != "unverified":
            continue
        obligations.append({
            "claim_id": row.get("claim_id"),
            "claim": row.get("claim"),
            "status": status,
            "blocker_kinds": [b.get("kind") for b in blockers],
            "blockers": blockers,
            "support_spans": copy.deepcopy(row.get("support_spans") or []),
            "reason_codes": list(row.get("reason_codes") or []),
            "source_ref": row.get("source_ref"),
            "source_url": row.get("source_url"),
            "blocking": bool(blockers),
            "resolution": "unresolved",
        })
    return obligations


def has_blocking_semantic_blockers(grounding_report: list | None) -> bool:
    """True when any valid semantic row — WEAK or UNVERIFIED — carries an
    applicable structured blocker (contradiction or claim-invalidating
    limitation). Only structured blocker ``kind`` is inspected, never free
    text. ``engine_compat_grounding_score`` cannot override this gate."""
    return any(o["blocking"] for o in unresolved_semantic_obligations(grounding_report))


_BLOCKER_REPAIR_GUIDANCE = {
    "contradiction": (
        "Check the reported contradiction against the exact quote. Correct or narrow "
        "an actual conflict; if the quote only lacks support, ground or narrow the claim."
    ),
    "limitation": (
        "Check whether the exact quote establishes an omitted limitation/qualifier. "
        "Add an actual qualifier; if support is incomplete instead, ground or narrow the claim."
    ),
}


def _format_semantic_blocker_feedback(grounding_report: list | None) -> tuple[str, list[dict]]:
    """Targeted revision feedback for blocker-bearing rows (Phase 4 Slice 1).

    The drafter must know WHAT to repair and WHY: exact claim, semantic status,
    blocker kind, blocker explanation, exact adverse/supporting evidence quote,
    source/evidence provenance, and reason codes where available — never a
    generic 'improve grounding'. Returns ("", []) when no blocking obligations
    exist.
    """
    obligations = [o for o in unresolved_semantic_obligations(grounding_report) if o["blocking"]]
    if not obligations:
        return "", []
    items: list[str] = []
    for obligation in obligations:
        lines = [
            f"- claim_id: {obligation['claim_id'] or 'unknown'}",
            f"  claim: {obligation['claim']}",
            f"  semantic_status: {obligation['status']}",
        ]
        source = obligation.get("source_ref") or obligation.get("source_url")
        if source:
            lines.append(f"  source: {source}")
        if obligation["reason_codes"]:
            lines.append(f"  reason_codes: {', '.join(str(c) for c in obligation['reason_codes'])}")
        for blocker in obligation["blockers"]:
            lines.append(f"  blocker: {blocker.get('kind')}")
            explanation = (blocker.get("explanation") or "").strip()
            if explanation:
                lines.append(f"  explanation: {explanation}")
            for span in blocker.get("evidence_spans") or []:
                quote = (span.get("text") or "").strip()
                if quote:
                    lines.append(
                        f"  reported adverse evidence ({span.get('evidence_id') or 'unknown'}): \"{quote}\""
                    )
            guidance = _BLOCKER_REPAIR_GUIDANCE.get(blocker.get("kind"))
            if guidance:
                lines.append(f"  repair: {guidance}")
        for span in obligation["support_spans"]:
            quote = (span.get("text") or "").strip()
            if quote:
                lines.append(
                    f"  supporting evidence ({span.get('evidence_id') or 'unknown'}): \"{quote}\""
                )
        items.append("\n".join(lines))
    block = (
        "\n\nREVISION — TARGETED SEMANTIC BLOCKER FEEDBACK:\n"
        "Verification found structured semantic blockers on the following claims. "
        "Repair EACH one specifically; this is NOT a generic request to improve "
        "grounding.\n"
        + "\n".join(items)
        + "\n\nDo NOT resolve a blocker by deleting required substantive content: "
        "repair, qualify, or ground the claim instead, and keep the required "
        "deliverable complete (all four sections — problem framing, technical "
        "deep-dive, code, takeaways — on the assigned topic/card). "
        "Required-content completeness cannot be determined automatically, so "
        "treat existing substantive content as required."
    )
    return block, obligations


def semantic_verification_accepted(state: AgentState) -> bool:
    """True only when every applicable semantic acceptance condition holds.

    Minimum acceptance semantics (Phase 4 Slice 1 — NOT the final production
    publication policy):
        1. verification_status == "completed"
        2. verdict set is nonempty (valid report)
        3. no unresolved applicable contradiction on any valid row
        4. no unresolved applicable limitation on any valid row
        5. UVR_v1 deterministically computable and <= UVR_THRESHOLD (0.15)

    Parse failure, skipped verification, empty verdicts, upstream failure,
    unknown/incomplete status, blocker-bearing rows (weak OR unverified), and
    UVR above the gate all fail closed. Scalar grounding/confidence cannot
    convert those states into a pass, and UVR <= 0.15 cannot override an
    applicable blocker or an invalid evaluation state. Claim completeness
    versus everything the draft truly says remains CLAIM_COMPLETENESS
    ("unknown"). Material and citation safety are separate deterministic
    layers and are not this function's authority.
    """
    if state.get("verification_status") != "completed" or not evidence_v2.valid_state(state):
        return False
    inventory = state.get("claim_inventory")
    if inventory is not None:
        # Phase 4 Slice 2A: a present inventory must belong to THIS exact draft
        # version (no stale inventory certifies a revised draft) and every
        # inventory claim must be anchor-resolved. An absent inventory
        # (pre-2A/hand-built state) keeps Slice-1 behavior only.
        if inventory.get("draft_sha256") != sha256_utf8(state.get("draft_markdown") or ""):
            return False
        if inventory_critical_failures(inventory):
            return False
    report = state.get("grounding_report") or []
    if inventory is not None:
        expected_ids = [claim.get("claim_id") for claim in inventory.get("claims", [])]
        observed_ids = [row.get("claim_id") for row in report]
        # Defense in depth for stale/manual grounding splices: the completed
        # report must remain a one-to-one rendering of the CURRENT Call-B
        # roster. The status engine enforces this at adjudication time; this
        # protects the acceptance boundary too.
        if (
            not expected_ids
            or any(not isinstance(claim_id, str) or not claim_id for claim_id in expected_ids)
            or any(not isinstance(claim_id, str) or not claim_id for claim_id in observed_ids)
            or len(expected_ids) != len(set(expected_ids))
            or len(observed_ids) != len(set(observed_ids))
            or set(expected_ids) != set(observed_ids)
        ):
            return False
    if has_blocking_semantic_blockers(report):
        return False
    uvr = unverified_rate(report)
    if uvr is None:
        return False
    return uvr <= UVR_THRESHOLD


def _hitl_traced(state: AgentState, payload: dict) -> dict:
    payload = dict(payload)
    trace = copy_trace(state)
    record_hitl_event(trace, payload.get("hitl_status"), payload.get("hitl_feedback"))
    payload["semantic_trace"] = trace
    return payload


def hitl_approve_update(state: AgentState, signoff_submission: dict | None = None,
                        *, submitted_review_id: str | None = None) -> dict:
    try:
        require_safe_output("gate1_signoff", state, signoff_submission)
    except GuardrailViolation:
        return workflow.terminal("policy_blocked", "Content rejected by privacy guardrail.")
    reviewer_id = current_reviewer_id(state.get("run_id"))
    origin = current_reviewer_origin(state.get("run_id"))
    trusted_review_id = current_review_id(state.get("run_id"))
    if reviewer_id is not None and workflow.gate1_eligible(state) and (
        (origin == "authenticated" and not reviewer_id.startswith("test:"))
        or (origin == "synthetic" and reviewer_id.startswith("test:") and test_auto_reviewer_id() == reviewer_id)
    ) and trusted_review_id and submitted_review_id == trusted_review_id:
        try:
            receipt = validate_submission(
                state, signoff_submission, reviewer_id=reviewer_id,
                origin=origin, review_id=trusted_review_id,
            )
        except (EvidenceSignoffError, KeyError, TypeError):
            receipt = None
        if receipt is not None:
            return _hitl_traced(state, {
                "hitl_status": "approved", "hitl_feedback": None,
                "approved_draft_identity": workflow.identity(state),
                "gate1_reviewer_id": reviewer_id,
                "gate1_review_origin": origin,
                "gate1_evidence_signoff": receipt,
            })
    return _hitl_traced(state, {
        "hitl_status": "rejected", "hitl_feedback": None,
        **workflow.terminal("execution_failed", "Gate 1 approval lacks reviewer identity or current eligibility."),
    })


def route_after_draft(state: AgentState) -> str:
    from langgraph.graph import END
    if state.get("terminal_status") or workflow.resource_stopped(state):
        return END
    if workflow.draft_valid(state):
        return "verify"
    return "draft" if state.get("quality_attempts", 0) < workflow.QUALITY_ATTEMPTS else END


def route_after_verify(state: AgentState) -> str:
    from langgraph.graph import END
    if state.get("terminal_status") or workflow.resource_stopped(state):
        return END
    if workflow.verification_eligible(state):
        return "reflect"
    return END if workflow.verification_failure(state) else "draft"


def route_after_reflect(state: AgentState) -> str:
    from langgraph.graph import END
    if state.get("terminal_status") or workflow.resource_stopped(state):
        return END
    if workflow.gate1_eligible(state):
        return "hitl"
    if not workflow.verification_eligible(state):
        return route_after_verify(state)
    return "draft" if state.get("quality_attempts", 0) < workflow.QUALITY_ATTEMPTS else END


def route_after_hitl(state: AgentState) -> str:
    from langgraph.graph import END
    if state.get("terminal_status") or workflow.resource_stopped(state):
        return END
    if state.get("hitl_status") == "feedback":
        return "draft"
    if state.get("hitl_status") == "approved" and workflow.gate1_eligible(state):
        return "html_gen"
    return END
