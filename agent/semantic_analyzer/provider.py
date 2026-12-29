"""Production semantic-analyzer provider adapter (injected transport, no experiment runner)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from agent.semantic_analyzer.contract import (
    build_adjudication_envelope,
    build_analyzer_input,
    build_analyzer_messages,
    build_evidence_manifest,
    adjudication_to_grounding_report,
)
from agent.semantic_analyzer.quote_binding import (
    QuoteBindingError,
    convert_quote_observations_to_canonical,
)
from agent.semantic_analyzer.response_contract import (
    ResponseContractError,
    parse_analyzer_response,
)
from agent.semantic_analyzer.status_engine import AdjudicationResult, adjudicate_hybrid_verifier_observations

from agent.runtime_guardrails import GuardrailViolation, require_safe_output, require_safe_provider_response

AnalyzerFailureKind = Literal[
    "privacy_blocked",
    "provider",
    "response_contract",
    "quote_binding",
    "adjudication_invalid",
]

# Output budget is a capacity allowance, not a claim/quote limit. The incident
# exhausted 8k for 50 and 60 claims; give larger rosters ~2x that observed
# per-claim lower bound, while preserving the old floor for small rosters.
CALL_B_MIN_TOKENS = 8_000
CALL_B_MAX_TOKENS = 16_000
CALL_B_RETRY_MAX_TOKENS = 24_000


def call_b_output_budget(claim_count: int) -> int:
    """Bound the initial allowance; never modify the roster or evidence."""
    if type(claim_count) is not int or claim_count < 0:
        raise ValueError("invalid claim count")
    return min(CALL_B_MAX_TOKENS, max(CALL_B_MIN_TOKENS, 1_024 + 320 * claim_count))


def call_b_length_retry_budget(initial_budget: int) -> int:
    """One larger allowance, sharing the existing durable observation retry."""
    if type(initial_budget) is not int or not CALL_B_MIN_TOKENS <= initial_budget <= CALL_B_MAX_TOKENS:
        raise ValueError("invalid initial Call B budget")
    return min(CALL_B_RETRY_MAX_TOKENS, 2 * initial_budget)


class LLMTransport(Protocol):
    """Injected production LLM boundary (Slice 3 passes ``agent.nodes._llm_call``)."""

    def __call__(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, str] | None = None,
    ) -> Any:
        ...


@dataclass
class SemanticAnalyzerResult:
    request_id: str
    success: bool
    failure_kind: AnalyzerFailureKind | None = None
    failure_detail: str | None = None
    quote_binding_reason: str | None = None
    quote_failure: dict[str, Any] = field(default_factory=dict)
    raw_response: str | None = None
    returned_model: str | None = None
    provider_response_id: str | None = None
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    response_length: int | None = None
    parser_status: str = "not_run"
    parser_error: str | None = None
    max_tokens: int | None = None
    latency_ms: float | None = None
    quote_observations: list[dict[str, Any]] = field(default_factory=list)
    canonical_observations: list[dict[str, Any]] = field(default_factory=list)
    adjudication: AdjudicationResult | None = None
    grounding_report: list[dict[str, Any]] = field(default_factory=list)
    evidence_manifest: list[dict[str, Any]] = field(default_factory=list)

    @property
    def any_verified(self) -> bool:
        return any(row.get("status") == "verified" for row in self.grounding_report)


def _extract_transport_payload(response: Any) -> tuple[str, str | None, str | None, dict[str, Any] | None, str | None]:
    """Normalize OpenAI-compatible chat completion objects or test doubles."""
    if isinstance(response, str):
        return response, None, None, None, None
    if isinstance(response, dict):
        if "content" not in response:
            raise ValueError("transport dict missing content field")
        content = response.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError("transport dict missing string content")
        raw_usage = response.get("usage")
        usage = None
        if isinstance(raw_usage, dict):
            details = raw_usage.get("completion_tokens_details")
            usage = {
                "prompt_tokens": raw_usage.get("prompt_tokens"),
                "completion_tokens": raw_usage.get("completion_tokens"),
                "total_tokens": raw_usage.get("total_tokens"),
                "reasoning_tokens": (
                    details.get("reasoning_tokens") if isinstance(details, dict)
                    else raw_usage.get("reasoning_tokens")
                ),
            }
        return (
            content,
            response.get("model"),
            response.get("id") or response.get("provider_response_id"),
            usage,
            response.get("finish_reason"),
        )
    choices = getattr(response, "choices", None)
    if not choices:
        raise ValueError("transport response missing choices")
    message = choices[0].message
    if not hasattr(message, "content"):
        raise ValueError("transport response missing content field")
    content = getattr(message, "content", None)
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise ValueError("transport response missing assistant content")
    usage_obj = getattr(response, "usage", None)
    usage = None
    if usage_obj is not None:
        details = getattr(usage_obj, "completion_tokens_details", None)
        usage = {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
            "completion_tokens": getattr(usage_obj, "completion_tokens", None),
            "total_tokens": getattr(usage_obj, "total_tokens", None),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
        }
    return (
        content,
        getattr(response, "model", None),
        getattr(response, "id", None),
        usage,
        getattr(choices[0], "finish_reason", None),
    )


def analyze_semantic_evidence(
    *,
    request_id: str,
    draft_text: str,
    claims: list[dict[str, Any]],
    web_sources: list[dict[str, Any]] | None = None,
    kb_results: list[dict[str, Any]] | None = None,
    llm_call: LLMTransport,
    model: str,
    system_prompt: str | None = None,
    temperature: float = 0.1,
    max_tokens: int | None = None,
    schema_version: int = 1,
    response_format: dict[str, str] | None = None,
    on_response: Any | None = None,
) -> SemanticAnalyzerResult:
    """End-to-end semantic analysis: manifest → LLM → bind → adjudicate → grounding_report."""
    if max_tokens is None:
        max_tokens = call_b_output_budget(len(claims))
    if type(max_tokens) is not int or not 1 <= max_tokens <= CALL_B_RETRY_MAX_TOKENS:
        raise ValueError("invalid Call B output budget")
    result = SemanticAnalyzerResult(request_id=request_id, success=False)
    result.max_tokens = max_tokens
    evidence_manifest = build_evidence_manifest(
        request_id=request_id,
        web_sources=web_sources,
        kb_results=kb_results,
    )
    result.evidence_manifest = evidence_manifest

    analyzer_input = build_analyzer_input(
        request_id=request_id,
        draft_text=draft_text,
        claims=claims,
        evidence_manifest=evidence_manifest,
        schema_version=schema_version,
    )
    messages = build_analyzer_messages(analyzer_input, system_prompt=system_prompt)

    started = time.time()
    try:
        require_safe_output("semantic_provider_request", messages)
        transport_response = llm_call(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format or {"type": "json_object"},
        )
    except GuardrailViolation:
        result.failure_kind = "privacy_blocked"
        return result
    except Exception as exc:
        result.failure_kind = "provider"
        result.failure_detail = type(exc).__name__
        result.latency_ms = round((time.time() - started) * 1000, 3)
        return result

    result.latency_ms = round((time.time() - started) * 1000, 3)
    try:
        raw_content, returned_model, response_id, usage, finish_reason = _extract_transport_payload(transport_response)
    except Exception as exc:
        result.failure_kind = "provider"
        result.failure_detail = f"transport_shape:{type(exc).__name__}"
        return result

    try:
        require_safe_provider_response(transport_response)
    except GuardrailViolation:
        result.failure_kind = "privacy_blocked"
        # Usage itself is untrusted; retain only numeric counters on rejection.
        result.usage = ({key: value for key, value in usage.items()
                         if type(value) is int or value is None} if usage is not None else None)
        if on_response is not None:
            on_response(response_id=None, returned_model=None, finish_reason=None, usage=result.usage)
        return result

    result.raw_response = raw_content
    result.returned_model = returned_model
    result.provider_response_id = response_id
    result.usage = usage
    result.finish_reason = finish_reason
    result.response_length = len(raw_content)
    if on_response is not None:
        on_response(
            response_id=response_id,
            returned_model=returned_model,
            finish_reason=finish_reason,
            usage=usage,
        )

    try:
        quote_contract = parse_analyzer_response(raw_content)
    except ResponseContractError as exc:
        result.parser_status = "failed"
        result.parser_error = str(exc)
        if finish_reason == "length":
            result.failure_kind = "response_contract"
            result.failure_detail = "provider_length"
            return result
        result.failure_kind = "response_contract"
        result.failure_detail = str(exc)
        return result

    result.parser_status = "ok"
    if finish_reason == "length":
        result.failure_kind = "response_contract"
        result.failure_detail = "provider_length"
        return result

    result.quote_observations = quote_contract["observations"]
    try:
        canonical_observations = convert_quote_observations_to_canonical(
            quote_contract["observations"],
            evidence_manifest,
        )
    except QuoteBindingError as exc:
        result.failure_kind = "quote_binding"
        result.quote_binding_reason = exc.reason
        result.failure_detail = exc.reason
        valid_claim_ids = {claim["claim_id"] for claim in claims}
        valid_evidence_ids = {entry["evidence_id"] for entry in evidence_manifest}
        result.quote_failure = {
            **exc.diagnostic,
            "claim_id": (exc.diagnostic.get("claim_id")
                         if exc.diagnostic.get("claim_id") in valid_claim_ids else None),
            "evidence_id": (exc.diagnostic.get("evidence_id")
                            if exc.diagnostic.get("evidence_id") in valid_evidence_ids else None),
        }
        return result

    result.canonical_observations = canonical_observations
    envelope = build_adjudication_envelope(
        request_id=request_id,
        draft_text=draft_text,
        claims=claims,
        evidence_manifest=evidence_manifest,
        observations=canonical_observations,
        schema_version=schema_version,
    )
    adjudication = adjudicate_hybrid_verifier_observations(envelope)
    result.adjudication = adjudication

    if adjudication.validity != "VALID":
        result.failure_kind = "adjudication_invalid"
        result.failure_detail = ",".join(adjudication.invalid_reasons) or "invalid_adjudication"
        # A roster-level INVALID response cannot supply a partially favorable
        # grounding score. Keep adjudication reasons for diagnostics only.
        return result

    result.grounding_report = adjudication_to_grounding_report(
        adjudication=adjudication,
        claims=claims,
        evidence_manifest=evidence_manifest,
        observations=canonical_observations,
    )
    result.success = True
    return result
