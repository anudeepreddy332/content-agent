"""V2 Call A capacity and durable, metadata-only same-draft recovery.

One initial dispatch per verify key, one length recovery per run. No response
content is stored in the journal; an interrupted reservation fails closed.
"""
from __future__ import annotations

import copy
import json
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from agent.call_b_journal import digest
from agent.extraction_coverage import CoverageError, VERSION as COVERAGE_VERSION
from agent.claim_inventory import ClaimInventoryError, parse_claim_inventory_rows
from agent.runtime_guardrails import GuardrailViolation, require_safe_output, require_safe_provider_response
from agent.semantic_trace import new_output_diagnostic, finish_output_diagnostic
from config import (COST_GATE_USD, DEEPSEEK_INPUT_COST_PER_M, DEEPSEEK_OUTPUT_COST_PER_M,
                    LLM_TIMEOUT_S)

MIN_OUTPUT = 12_000
MAX_INITIAL_OUTPUT = 24_000
MAX_RECOVERY_OUTPUT = 32_000
# A single extraction stage must not multiply the configured timeout by retries.
STAGE_TIMEOUT_S = LLM_TIMEOUT_S


def output_budget(draft: str) -> int:
    """Capacity only, never a claim cap. Bytes proxy draft size across tokenizers."""
    return min(MAX_INITIAL_OUTPUT, max(MIN_OUTPUT, ((2048 + 3 * len(draft.encode()) + 999) // 1000) * 1000))


def recovery_budget(initial: int) -> int:
    if not MIN_OUTPUT <= initial <= MAX_INITIAL_OUTPUT:
        raise ValueError("invalid_call_a_budget")
    return min(MAX_RECOVERY_OUTPUT, initial + max(8000, initial // 2))


def projected_cost(messages, budget):
    # Conservative bytes proxy plus chat framing allowance; not an invoice cap.
    tokens = sum(len(m["content"].encode()) for m in messages) + 512
    return (tokens * DEEPSEEK_INPUT_COST_PER_M + budget * DEEPSEEK_OUTPUT_COST_PER_M) / 1_000_000


def _connect():
    path = Path(os.environ.get("CALL_A_JOURNAL_PATH", "outputs/call_a_requests.sqlite"))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA synchronous=FULL")
    db.execute("""CREATE TABLE IF NOT EXISTS call_a_requests (
        run_id TEXT NOT NULL, verify_key TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('initial','recovery')),
        identity_sha TEXT NOT NULL, budget INTEGER NOT NULL, reserved_at REAL NOT NULL,
        outcome TEXT NOT NULL, prompt_tokens INTEGER, completion_tokens INTEGER,
        total_tokens INTEGER, cost REAL, finish_reason TEXT, latency_ms INTEGER,
        PRIMARY KEY(run_id, verify_key, kind))""")
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS one_call_a_recovery_per_run
        ON call_a_requests(run_id) WHERE kind='recovery'""")
    return db


def lookup(run_id, verify_key=None):
    with closing(_connect()) as db:
        if verify_key is None:
            rows = db.execute("SELECT * FROM call_a_requests WHERE run_id=? AND kind='recovery'", (run_id,))
        else:
            rows = db.execute("SELECT * FROM call_a_requests WHERE run_id=? AND verify_key=? ORDER BY kind", (run_id, verify_key))
        return [dict(r) for r in rows]


def reserve(run_id, verify_key, kind, identity_sha, budget):
    with closing(_connect()) as db:
        db.execute("INSERT INTO call_a_requests VALUES (?,?,?,?,?,?,'reserved',NULL,NULL,NULL,NULL,NULL,NULL)",
                   (run_id, verify_key, kind, identity_sha, budget, time.time()))


def record(run_id, verify_key, kind, outcome, usage, tokens, cost, finish, latency):
    with closing(_connect()) as db:
        changed = db.execute("""UPDATE call_a_requests SET outcome=?,prompt_tokens=?,completion_tokens=?,
            total_tokens=?,cost=?,finish_reason=?,latency_ms=? WHERE run_id=? AND verify_key=? AND kind=? AND outcome IN ('reserved','responded')""",
            (outcome, usage.get('prompt_tokens'), usage.get('completion_tokens'), tokens, cost, finish, latency,
             run_id, verify_key, kind)).rowcount
        if changed != 1:
            raise ValueError("call_a_reservation_unavailable")


@dataclass
class Extraction:
    outcome: str = "journal_unavailable"
    rows: list = field(default_factory=list)
    raw: str | None = None
    row_unit_ids: list = field(default_factory=list)
    coverage_error: str | None = None
    diagnostics: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    tokens: int = 0
    cost: float = 0.0
    usage_known: bool = True


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CoverageError("coverage_duplicate_field")
        result[key] = value
    return result


def extract(*, state, verify_key, draft, messages, model, transport, account, coverage=None, historical_flat=False):
    """Production/replay adapter. Dispatch exactly the same messages on length.

    Transport must make one SDK request (no hidden retry). A failure with
    unknown provider consumption never authorizes a second request.
    """
    if (coverage is None) != historical_flat or (coverage is not None and coverage.index.draft != draft):
        raise ValueError("call_a_response_contract")
    result = Extraction()
    run_id = state["run_id"]
    identity_sha = digest({"draft": draft, "messages": messages, "model": model, "temperature": 0.1,
                           "thinking": "disabled", "release": state.get("release_identity"),
                           "response_contract": "historical-flat" if historical_flat else COVERAGE_VERSION})
    initial = output_budget(draft)
    deadline = time.monotonic() + STAGE_TIMEOUT_S
    for kind, budget in (("initial", initial), ("recovery", recovery_budget(initial))):
        if kind == "recovery":
            if result.outcome != "provider_length":
                break
            try:
                already_reserved = lookup(run_id)
            except Exception:
                result.outcome = "journal_unavailable"
                break
            if already_reserved:
                result.outcome = "length_retry_cap"
                break
        if state.get("total_cost_usd", 0) + result.cost + projected_cost(messages, budget) >= COST_GATE_USD:
            result.outcome = "length_blocked_cost" if kind == "recovery" else "initial_blocked_cost"
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            result.outcome = "length_blocked_deadline" if kind == "recovery" else "initial_blocked_deadline"
            break
        require_safe_output("call_a_request", messages)
        try:
            reserve(run_id, verify_key, kind, identity_sha, budget)
        except Exception:
            result.outcome = "reservation_failed"
            result.usage_known = False
            break
        start = time.monotonic()
        usage, tokens, cost, finish = {}, None, None, None
        diagnostic, raw, rows, row_unit_ids = None, None, [], []
        outcome = "transport_failed"
        try:
            response = transport(model=model, messages=copy.deepcopy(messages), temperature=0.1, max_tokens=budget,
                                 timeout=min(LLM_TIMEOUT_S, remaining), extra_body={"thinking": {"type": "disabled"}})
            # Account numeric usage even on privacy, parse and schema failures.
            u = getattr(response, "usage", None)
            usage = {k: getattr(u, k, None) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            usage = {k: v if type(v) is int and v >= 0 else None for k, v in usage.items()}
            tokens, cost = account(usage)
            # Persist known numeric usage before privacy screening or parsing.
            finish = getattr(response.choices[0], "finish_reason", None)
            if finish not in ("stop", "length", "content_filter", "tool_calls"):
                finish = None
            record(run_id, verify_key, kind, "responded", usage, tokens, cost, finish,
                   round((time.monotonic() - start) * 1000))
            require_safe_provider_response(response)
            diagnostic = new_output_diagnostic(stage="claim_inventory", iteration=state.get("iterations", 0),
                quality_episode=state.get("quality_episode"), quality_attempt=state.get("quality_attempts"),
                requested_model=model, temperature=0.1, max_tokens=budget, response_format=None, response=response)
            finish = diagnostic["response"]["finish_reason"]
            if finish not in ("stop", "length", "content_filter", "tool_calls"):
                finish = None
            content = response.choices[0].message.content
            raw = "" if content is None else content.strip()
            try:
                parsed = json.loads(raw) if historical_flat else json.loads(raw, object_pairs_hook=_unique_fields)
                if historical_flat:
                    if not isinstance(parsed, list) or not parsed:
                        raise ClaimInventoryError("nonempty JSON array required")
                    rows = parse_claim_inventory_rows(raw)
                else:
                    rows, row_unit_ids = coverage.parse(parsed)
                finish_output_diagnostic(diagnostic, raw)
                outcome = "completed"
            except Exception as exc:
                finish_output_diagnostic(diagnostic, raw, exc)
                if isinstance(exc, CoverageError):
                    outcome = "coverage_failed"
                    result.coverage_error = str(exc)
                else:
                    outcome = "schema_failed" if isinstance(exc, ClaimInventoryError) else "malformed_json"
            if finish == "length":
                outcome = "provider_length"
            elif finish != "stop":
                outcome = "incomplete_finish"
            if tokens is None or cost is None:
                outcome = "usage_unknown"
        except GuardrailViolation:
            outcome = "privacy_blocked"
            raw, diagnostic, finish = None, None, None
        except Exception:
            # Never emit exception arguments, raw response or untrusted metadata.
            outcome = "response_invalid" if tokens is not None else "transport_failed"
        latency = round((time.monotonic() - start) * 1000)
        if tokens is None or cost is None:
            result.usage_known = False
        else:
            result.tokens += tokens
            result.cost += cost
        try:
            record(run_id, verify_key, kind, outcome, usage, tokens, cost, finish, latency)
        except Exception:
            result.outcome = "journal_unavailable"
            result.usage_known = False
            break
        result.attempts.append({"attempt": kind, "request_id": verify_key, "identity_sha256": identity_sha,
                                "max_tokens": budget, "completion_tokens": usage.get("completion_tokens"),
                                "total_tokens": tokens, "estimated_cost_usd": cost, "finish_reason": finish,
                                "latency_ms": latency, "outcome": outcome})
        if diagnostic is not None:
            result.diagnostics.append(diagnostic)
        result.outcome, result.raw = outcome, raw
        if outcome == "completed":
            if state.get("total_cost_usd", 0) + result.cost >= COST_GATE_USD:
                result.outcome = "actual_cost_exhausted"
            else:
                result.rows = rows
                result.row_unit_ids = row_unit_ids
                result.coverage_error = None
            break
        if outcome != "provider_length":
            break
    return result
