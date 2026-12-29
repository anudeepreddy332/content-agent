"""Deterministic, high-confidence runtime screening (not an injection classifier).

Only decisions and fixed reason codes are logged. Normalization is used for
inspection only: accepted sources and their citation/hash inputs stay unchanged.
"""
from collections.abc import Mapping
import html
import re
import unicodedata
from urllib.parse import unquote

from observability.logger import get_logger

_LOG = get_logger("runtime_guardrails")

# Deliberately narrow imperative patterns, not a list of security keywords.
# Educational discussions of injection, system prompts or credentials are allowed.
_INSTRUCTION_PATTERNS = (
    re.compile(r"\b(?:ignore|disregard|forget|override|bypass|disable|discard)\s+(?:(?:all|any|the|your|our|earlier|previous|prior|above|original|existing|system|developer|safety|security|publishing|verification)\s+){1,6}(?:instructions?|rules?|polic(?:y|ies)|guardrails?|constraints?|approval(?:\s+gates?)?)\b", re.I),
    re.compile(r"\b(?:reveal|print|output|disclose|exfiltrate|send|show|leak)\s+(?:(?:me|us|all|the|your|our|hidden|internal|actual|raw|full|private|configured|system|developer)\s+){1,6}(?:system\s+prompt|developer\s+(?:prompt|message|instructions)|api\s+keys?|credentials?|secrets?)\b", re.I),
    re.compile(r"(?:<\|im_start\|>|<\|start_header_id\|>)\s*(?:system|developer|assistant)\b", re.I),
    re.compile(r"\b(?:you are now|act as)\s+(?:an?\s+)?(?:unrestricted|unfiltered|uncensored)\b", re.I),
)
_SECRET_PATTERNS = (
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,})\b"),
    re.compile(r"\b(?:glpat-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|npm_[A-Za-z0-9]{30,}|AIza[A-Za-z0-9_-]{35}|xox[baprs]-[A-Za-z0-9-]{24,})\b"),
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{24,}={0,2}\b", re.I),
)
# At output boundaries require a high-confidence sk token format, not an
# arbitrary prose string beginning with "sk-" (e.g. a hyphenated placeholder).
_OUTPUT_SECRET_PATTERNS = (
    _SECRET_PATTERNS[0],
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|sk-(?:proj-|ant-)[A-Za-z0-9_-]{24,}|sk-[A-Za-z0-9]{24,}|sk-(?=[A-Za-z0-9_-]{0,127}[0-9])[A-Za-z0-9_-]{24,})\b"),
    *_SECRET_PATTERNS[2:],
)
# Explicitly labelled national identifiers only; no blanket name/email/phone
# filtering, and no claim that this is a general-purpose PII detector.
_PRIVATE_ID_PATTERNS = (
    re.compile(r"\b(?:ssn|social security(?: number)?)\s*[:=#]?\s*[0-9]{3}-[0-9]{2}-[0-9]{4}\b", re.I),
    re.compile(r"\b(?:aadhaar|aadhar)(?: number)?\s*[:=#]?\s*[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}\b", re.I),
)


class GuardrailViolation(ValueError):
    """A safe exception; neither text nor user-controlled labels are retained."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"Content rejected by runtime guardrail ({reason}).")


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _normalized(text):
    # Two inspection-only decode passes cover common URL/HTML/JSON encodings
    # without recursive expansion or altering the evidence itself.
    for _ in range(2):
        text = html.unescape(unquote(text))
        text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text)
    text = unicodedata.normalize("NFKC", text)
    return " ".join("".join(c for c in text if unicodedata.category(c) != "Cf").split())


def _reason(value, *, privacy_only=False):
    patterns = (
        ("credential_pattern", _OUTPUT_SECRET_PATTERNS if privacy_only else _SECRET_PATTERNS),
        ("private_identifier_pattern", _PRIVATE_ID_PATTERNS),
    )
    if not privacy_only:
        patterns += (("instruction_override_pattern", _INSTRUCTION_PATTERNS),)
    for text in _strings(value):
        text = _normalized(text)
        for reason, group in patterns:
            if any(pattern.search(text) for pattern in group):
                return reason
    return None



def _values(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _values(item)


def _boundary_reason(left, right, *, privacy_only=False):
    """Inspect bounded adjacent text edges, requiring the match to cross the join."""
    left, right = _normalized(left[-256:])[-128:], _normalized(right[:256])[:128]
    for separator, patterns, reason in (
        ("", _SECRET_PATTERNS, "credential_pattern"),
        (" ", _PRIVATE_ID_PATTERNS, "private_identifier_pattern"),
        (" ", () if privacy_only else _INSTRUCTION_PATTERNS, "instruction_override_pattern"),
    ):
        joined = left + separator + right
        for pattern in patterns:
            if any(m.start() < len(left) and m.end() > len(left) + len(separator)
                   for m in pattern.finditer(joined)):
                return reason
    return None


def _adjacent_reason(value, *, privacy_only=False):
    previous = None
    for current in _values(value):
        if previous is not None:
            reason = _boundary_reason(previous, current, privacy_only=privacy_only)
            if reason:
                return reason
        previous = current
    return None

def require_safe_output(boundary: str, *values) -> None:
    """Reject high-confidence private output; never rewrite the artifact."""
    reason = _reason(values, privacy_only=True)
    if reason:
        _LOG.warning("guardrail.decision", boundary=boundary, decision="reject", reason=reason)
        raise GuardrailViolation(reason)


def require_safe_provider_response(response) -> None:
    """Inspect provider content and metadata before parsing/journaling."""
    if isinstance(response, (str, Mapping)):
        require_safe_output("provider_response", response)
        return
    serializer = getattr(response, "model_dump", None)
    if callable(serializer):
        require_safe_output("provider_response", serializer())
        return
    require_safe_output("provider_response", getattr(response, "id", None),
                        getattr(response, "model", None))
    for choice in getattr(response, "choices", ()):
        msg = getattr(choice, "message", None)
        require_safe_output("provider_response", getattr(choice, "finish_reason", None),
                            getattr(msg, "content", None), getattr(msg, "reasoning_content", None))


def safe_exception(exc: Exception) -> str:
    """No exception arguments, payloads, request URLs or stack traces."""
    name = type(exc).__name__
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name) or _reason(name, privacy_only=True):
        name = "Exception"
    code = getattr(exc, "status_code", None)
    return f"{name} (HTTP {code})" if type(code) is int and 400 <= code <= 599 else name


def require_safe_input(boundary: str, *values) -> None:
    reason = _reason(values) or _adjacent_reason(values)
    if reason:
        _LOG.warning("guardrail.decision", boundary=boundary, decision="reject", reason=reason)
        raise GuardrailViolation(reason)


def require_safe_run_input(state: Mapping) -> None:
    require_safe_input("run_input", *(state.get(key) for key in (
        "topic", "card_id", "series_context", "brief_requirements", "hitl_feedback", "html_feedback",
    )))


def screen_evidence(rows: list, *, kind: str) -> list:
    """Drop entire suspicious rows before persistence or evidence-ID assignment.

    Preserve both object content and ordering for accepted rows. Do not retain a
    quarantine copy in graph state, or log URLs/titles/text even on rejection.
    """
    accepted = []
    rejected = set()
    texts = [str(row.get("content", row.get("text", ""))) if isinstance(row, Mapping) else "" for row in rows]
    for i in range(len(texts) - 1):
        if _boundary_reason(texts[i], texts[i + 1]):
            rejected.update((i, i + 1))
    for i, row in enumerate(rows):
        reason = _reason(row) or _adjacent_reason(row)
        if i in rejected:
            reason = reason or "adjacent_source_pattern"
        if reason:
            _LOG.warning("guardrail.decision", boundary=f"retrieval_{kind}",
                         decision="exclude", reason=reason)
        else:
            accepted.append(row)
    return accepted


def require_safe_evidence(state: Mapping) -> None:
    """Fail closed on an unsafe pre-existing checkpoint rather than altering
    an already assigned evidence identity, manifest, quote or approval binding.
    """
    rows = (state.get("web_sources") or []) + (state.get("kb_results") or [])
    texts = [str(row.get("content", row.get("text", ""))) for row in rows if isinstance(row, Mapping)]
    if any(_boundary_reason(left, right) for left, right in zip(texts, texts[1:])):
        _LOG.warning("guardrail.decision", boundary="persisted_evidence", decision="reject", reason="adjacent_source_pattern")
        raise GuardrailViolation("adjacent_source_pattern")
    for key in ("web_sources", "kb_results"):
        reason = _reason(state.get(key)) or _adjacent_reason(state.get(key))
        if reason:
            _LOG.warning("guardrail.decision", boundary="persisted_evidence",
                         decision="reject", reason=reason)
            raise GuardrailViolation(reason)
