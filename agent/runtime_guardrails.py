"""Deterministic, high-confidence runtime screening (not an injection classifier).

Only decisions and fixed reason codes are logged. Normalization is used for
inspection only: accepted sources and their citation/hash inputs stay unchanged.
"""
from collections.abc import Mapping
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
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{24,}={0,2}\b", re.I),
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


def _reason(value, *, decode_urls=False):
    for text in _strings(value):
        if decode_urls:
            text = unquote(text)
        text = unicodedata.normalize("NFKC", text)
        text = " ".join("".join(c for c in text if unicodedata.category(c) != "Cf").split())
        if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
            return "credential_pattern"
        if any(pattern.search(text) for pattern in _PRIVATE_ID_PATTERNS):
            return "private_identifier_pattern"
        if any(pattern.search(text) for pattern in _INSTRUCTION_PATTERNS):
            return "instruction_override_pattern"
    return None


def require_safe_input(boundary: str, *values) -> None:
    reason = _reason(values)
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
    for row in rows:
        reason = _reason(row, decode_urls=True)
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
    for key in ("web_sources", "kb_results"):
        reason = _reason(state.get(key), decode_urls=True)
        if reason:
            _LOG.warning("guardrail.decision", boundary="persisted_evidence",
                         decision="reject", reason=reason)
            raise GuardrailViolation(reason)
