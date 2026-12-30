"""
api/server.py — FastAPI front end for the content-agent pipeline with durable,
asynchronous human-in-the-loop review.

Design (freeze-scoped, deliberately simple):
  * Graph compiled ONCE with a SqliteSaver checkpointer -> interrupt/resume is
    durable across process restarts (checkpoints in outputs/checkpoints.sqlite).
  * Compute runs on a single-worker executor. interrupt() makes invoke() RETURN
    at the HITL gate, so the worker is free during human-wait; runs only queue
    during actual computation. max_workers=1 also means no concurrent SQLite
    access, so check_same_thread=False is safe here.
  * HITL is MANDATORY on every API run (HITL_AUTO_APPROVE forced "0"). There is
    no auto-approve path through the API — that is B9 territory, deferred.
  * GIT_PUSH_ENABLED is NOT set here; git_node stays in dry-run as configured.

Run state lives in two places:
  * Durable graph state -> SqliteSaver (survives restart).
  * In-memory REGISTRY (status, interrupt payload, result summary) -> volatile.
    On restart, pending reviews recover from the checkpointer on lookup with
    fresh review IDs; completed run summaries remain a volatile limitation.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import hmac
import hashlib
import json
import queue
import secrets
import asyncio
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse, FileResponse, Response, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# HITL mode + mandatory review must be set BEFORE the graph/nodes decide behavior.
os.environ["HITL_MODE"] = "api"
os.environ["HITL_AUTO_APPROVE"] = "0"

import sqlite3
from langgraph.types import Command
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.graph import build_graph
from agent.runtime_guardrails import GuardrailViolation, require_safe_input, require_safe_output, safe_exception
from agent.reviewer_identity import (
    approval_origin_valid,
    InvalidReviewerCredential,
    ReviewerConfigurationError,
    authenticate_reviewer,
    reviewer_context,
)
from agent.evidence_signoff import EvidenceSignoffError, material_review_bundle, receipt_valid
from agent.initial_html_equivalence import receipt_valid as initial_equivalence_valid
from agent.workflow import terminal_api_status, terminal, project_terminal
from agent.html_policy import REVIEWER_APP_CSP
from main import _build_initial_state, _make_slug, _write_telemetry
from observability.logger import get_logger
from observability.tracing import setup_langsmith_tracing, privacy_tracing_context

log = get_logger("api")

# Auto-on, OFF by default — see observability/tracing.py. Enables when
# LANGCHAIN_API_KEY + LANGCHAIN_PROJECT are set; LANGSMITH_TRACING=0 forces off.
# Must run before build_graph() so LangGraph's native tracing integration
# (which activates process-wide via these env vars) covers every node run.
setup_langsmith_tracing()

_CKPT_PATH = "outputs/checkpoints.sqlite"
os.makedirs("outputs", exist_ok=True)
_conn = sqlite3.connect(_CKPT_PATH, check_same_thread=False)
CHECKPOINTER = SqliteSaver(_conn)
GRAPH = build_graph(checkpointer=CHECKPOINTER)

EXECUTOR = ThreadPoolExecutor(max_workers=1)
REGISTRY: dict[str, dict] = {}
LOCK = threading.Lock()

# Demo SPA + Server-Sent-Events live progress (additive; the poll API above is untouched).
_STATIC_DIR = Path(__file__).parent.parent / "static"
_SENTINEL = object()  # marks the end of one streamed compute segment in a run's event queue


def _review_binding(run_id: str, payload: dict) -> tuple[str, str]:
    gate = payload.get("type")
    if gate not in ("hitl_review", "hitl_html_review") or payload.get("run_id", run_id) != run_id:
        raise ValueError("unexpected review gate or run")
    artifact = payload.get("draft_sha256" if gate == "hitl_review" else "html_sha256")
    if gate == "hitl_review" and isinstance(payload.get("material_review"), dict):
        if not isinstance(artifact, str) or len(artifact) != 64:
            raise ValueError("missing Gate 1 draft identity")
        evidence_digest = payload["material_review"].get("evidence_binding_sha256")
        if not isinstance(evidence_digest, str) or len(evidence_digest) != 64:
            raise ValueError("missing Gate 1 evidence identity")
        artifact = hashlib.sha256(f"{artifact}:{evidence_digest}".encode()).hexdigest()
    if not isinstance(artifact, str) or len(artifact) != 64:
        # Historical mocked graph fixtures omit the artifact. Their entire
        # interrupt payload remains bound; production interrupts carry the SHA.
        stable_payload = {key: value for key, value in payload.items() if key != "review_id"}
        artifact = hashlib.sha256(json.dumps(stable_payload, sort_keys=True, default=str).encode()).hexdigest()
    return gate, artifact


def _issue_review(run_id: str, payload: dict) -> dict:
    """Issue a new opaque identity for this exact pending gate and artifact."""
    require_safe_output("api_review", payload)
    gate, artifact = _review_binding(run_id, payload)
    review_id = secrets.token_urlsafe(32)
    review = {**payload, "review_id": review_id}
    REGISTRY[run_id].update(
        status="awaiting_review", interrupt_payload=review,
        review_binding={"review_id": review_id, "gate": gate, "artifact": artifact, "run_id": run_id},
        reserved_review=None,
    )
    return review


def _recover_pending(run_id: str) -> dict | None:
    """After restart, issue a fresh ID for a still-paused checkpoint."""
    reg = REGISTRY.get(run_id)
    if reg is not None:
        return reg
    config = {"configurable": {"thread_id": run_id}}
    try:
        snapshot = GRAPH.get_state(config)
        payload = _extract_interrupt({}, config)
    except Exception:
        return None
    from agent.release_identity import compatible
    if not compatible(getattr(snapshot, "values", {}) or {}):
        return None
    if not isinstance(payload, dict) or payload.get("run_id") != run_id:
        return None
    reg = {"status": "queued", "initial_state": dict(getattr(snapshot, "values", {}) or {}),
           "result": None, "interrupt_payload": None, "error": None, "events": queue.Queue()}
    REGISTRY[run_id] = reg
    try:
        _issue_review(run_id, payload)
    except GuardrailViolation:
        reg.update(status="policy_blocked", error="Stored review rejected by privacy guardrail.")
    return reg


def _reserve_review(run_id: str, review_id: str) -> dict:
    """Called under LOCK: one request consumes the pending identity before queueing."""
    reg = _recover_pending(run_id)
    if reg is None:
        raise HTTPException(404, "unknown run_id")
    if reg["status"] != "awaiting_review":
        raise HTTPException(409, f"run is '{reg['status']}', not awaiting_review")
    binding = reg.get("review_binding")
    if not isinstance(binding, dict) or not review_id or not hmac.compare_digest(review_id, binding["review_id"]):
        raise HTTPException(409, "missing or stale review_id")
    reg.update(status="resuming", reserved_review=dict(binding),
               reserved_payload=dict(reg["interrupt_payload"]), interrupt_payload=None)
    return binding


def _resume_binding_valid(run_id: str, invoke_input, config: dict) -> bool:
    """Recheck the reserved gate/artifact against the persisted interrupt."""
    if not isinstance(invoke_input, Command):
        return True
    with LOCK:
        reg = REGISTRY.get(run_id) or {}
        binding = reg.get("reserved_review")
    if not isinstance(binding, dict) or invoke_input.resume.get("review_id") != binding["review_id"]:
        return False
    try:
        snapshot = GRAPH.get_state(config)
        from agent.release_identity import compatible
        if not compatible(getattr(snapshot, "values", {}) or {}):
            return False
        pending = _extract_interrupt({}, config)
    except Exception:
        return False
    if pending is None and not getattr(snapshot, "config", None):
        # Legacy test graph doubles have no persisted checkpoint. Production
        # SqliteSaver snapshots always carry a config and a pending interrupt.
        pending = reg.get("reserved_payload")
    if not isinstance(pending, dict):
        return False
    try:
        require_safe_output("resume_pending", pending)
        gate, artifact = _review_binding(run_id, pending)
    except ValueError:
        return False
    if gate == "hitl_review" and isinstance(pending.get("material_review"), dict):
        try:
            current = material_review_bundle(getattr(snapshot, "values", {}) or {})
        except (EvidenceSignoffError, KeyError, TypeError):
            return False
        if current["evidence_binding_sha256"] != pending["material_review"].get("evidence_binding_sha256"):
            return False
    return gate == binding["gate"] and artifact == binding["artifact"]

def _extract_interrupt(result, config):
    """Return the interrupt payload if the graph is paused, else None.
    Defensive across langgraph versions: checks the returned __interrupt__ first,
    then the persisted snapshot's pending tasks."""
    if isinstance(result, dict):
        ints = result.get("__interrupt__")
        if ints:
            return ints[0].value
    snap = GRAPH.get_state(config)
    for task in getattr(snap, "tasks", ()):
        for it in getattr(task, "interrupts", ()):
            return it.value
    return None

def _privacy_blocked_result(run_id):
    return {"run_id": run_id, "grounding_report": [],
            **terminal("policy_blocked", "Content rejected by privacy guardrail.")}


def _screen_graph_result(run_id, result, config):
    payload = _extract_interrupt(result, config)
    try:
        require_safe_output("api_graph_result", result, payload)
    except GuardrailViolation:
        return _privacy_blocked_result(run_id), None
    return result, payload


def _advance(run_id: str, invoke_input, finalizing: bool, reviewer_id: str | None = None):
    """Run one compute segment to the next interrupt or to termination.
    Used for both the initial run (invoke_input=initial_state) and resumes
    (invoke_input=Command(resume=...))."""
    config = {"configurable": {"thread_id": run_id}}
    if not _resume_binding_valid(run_id, invoke_input, config):
        with LOCK:
            REGISTRY[run_id].update(status="execution_failed", error="stale review binding")
        return
    with LOCK:
        REGISTRY[run_id]["status"] = "finalizing" if finalizing else "running"
        trusted_review_id = (REGISTRY[run_id].get("reserved_review") or {}).get("review_id")
    try:
        with reviewer_context(reviewer_id, run_id, review_id=trusted_review_id), privacy_tracing_context(run_id):
            result = GRAPH.invoke(invoke_input, config)
        result = project_terminal(result)
        result, payload = _screen_graph_result(run_id, result, config)
    except Exception as e:  # mirror main.py crash handler
        log.error("api.run_crash", run_id=run_id, error=safe_exception(e))
        crash = dict(REGISTRY[run_id]["initial_state"])
        crash["error_log"] = [f"pipeline crash: {safe_exception(e)}"]
        crash["verification_status"] = "upstream_failed"
        crash.update(terminal("execution_failed"))
        _write_telemetry(crash)
        with LOCK:
            REGISTRY[run_id].update(status="execution_failed", result=crash, error=safe_exception(e))
        return

    with LOCK:
        if payload is not None:
            _issue_review(run_id, payload)
            return
        # Terminal. Reject path never runs git; approve path does.
        REGISTRY[run_id]["result"] = result
        REGISTRY[run_id]["status"] = terminal_api_status(result)
    if result.get("git_status") == "failed":
        # ERROR level (not just git_node's own log line) so this is grep-able for an
        # external log-based alert — docs/PRODUCTION_READINESS.md item 2. No dashboard here,
        # just a distinct, greppable signal: "api.publish_failed".
        log.error("api.publish_failed", run_id=run_id,
                  error_log=result.get("error_log", []))
    _write_telemetry(result)


def _submit(run_id, invoke_input, finalizing, reviewer_id=None):
    """Submit to the worker, or run inline when API_SYNC=1 (tests only)."""
    if os.environ.get("API_SYNC") == "1":
        _advance(run_id, invoke_input, finalizing, reviewer_id)
    else:
        EXECUTOR.submit(_advance, run_id, invoke_input, finalizing, reviewer_id)


# ---- streaming variant (drives the demo SPA) -------------------------------
# Same single-worker EXECUTOR + checkpointer as _advance, so the SQLite
# single-thread invariant holds. The only difference: GRAPH.stream(...) instead
# of GRAPH.invoke(...), pushing one event per completed node into the run's
# event queue. An SSE endpoint drains that queue. REGISTRY status transitions
# are identical to _advance, so GET /runs/{id} stays accurate for streamed runs.

def _node_headline(node: str, delta: dict) -> dict:
    """Project a node's state delta to a small, display-safe headline."""
    d = {}
    if isinstance(delta.get("web_sources"), list):
        d["web_sources"] = len(delta["web_sources"])
    if isinstance(delta.get("kb_results"), list):
        d["kb_results"] = len(delta["kb_results"])
    if isinstance(delta.get("grounding_report"), list):
        d["claims"] = len(delta["grounding_report"])
    # Do not prime Gate-1 evidence review with favorable automated labels.
    if delta.get("iterations") is not None:
        d["iterations"] = delta["iterations"]
    if delta.get("html_filename"):
        d["html_filename"] = delta["html_filename"]
    if delta.get("git_status"):
        d["git_status"] = delta["git_status"]
    lat = delta.get("latency_ms")
    if isinstance(lat, dict) and isinstance(lat.get(node), (int, float)):
        d["latency_ms"] = lat[node]
    return d


def _advance_streaming(run_id, invoke_input, finalizing, reviewer_id=None):
    """Run one compute segment with GRAPH.stream, emitting per-node events."""
    config = {"configurable": {"thread_id": run_id}}
    if not _resume_binding_valid(run_id, invoke_input, config):
        with LOCK:
            REGISTRY[run_id].update(status="execution_failed", error="stale review binding")
        q = REGISTRY[run_id]["events"]
        q.put({"event": "error", "error": "stale review binding"})
        q.put(_SENTINEL)
        return
    q = REGISTRY[run_id]["events"]
    with LOCK:
        REGISTRY[run_id]["status"] = "finalizing" if finalizing else "running"
        trusted_review_id = (REGISTRY[run_id].get("reserved_review") or {}).get("review_id")
    result: dict = {}
    try:
        with reviewer_context(reviewer_id, run_id, review_id=trusted_review_id), privacy_tracing_context(run_id):
            for mode, chunk in GRAPH.stream(invoke_input, config,
                                            stream_mode=["updates", "values"]):
                if mode == "values":
                    require_safe_output("api_stream_state", chunk)
                    result = chunk
                    continue
                if not isinstance(chunk, dict) or "__interrupt__" in chunk:
                    continue
                for node_name, delta in chunk.items():
                    event = {"event": "node", "node": node_name,
                             "headline": _node_headline(node_name, delta or {})}
                    require_safe_output("api_stream_event", event)
                    q.put(event)
        if not result:  # defensive: recover final state from the checkpoint
            result = getattr(GRAPH.get_state(config), "values", {}) or {}
        result = project_terminal(result)
        result, payload = _screen_graph_result(run_id, result, config)
    except GuardrailViolation:
        blocked = _privacy_blocked_result(run_id)
        with LOCK:
            REGISTRY[run_id].update(status="policy_blocked", result=blocked, error=None)
        _write_telemetry(blocked)
        q.put({"event": "done", "status": "policy_blocked", "summary": blocked})
        q.put(_SENTINEL)
        return
    except Exception as e:  # mirror _advance / main.py crash handler
        log.error("api.stream_crash", run_id=run_id, error=safe_exception(e))
        crash = dict(REGISTRY[run_id]["initial_state"])
        crash["error_log"] = [f"pipeline crash: {safe_exception(e)}"]
        crash["verification_status"] = "upstream_failed"
        crash.update(terminal("execution_failed"))
        _write_telemetry(crash)
        with LOCK:
            REGISTRY[run_id].update(status="execution_failed", result=crash, error=safe_exception(e))
        q.put({"event": "error", "error": safe_exception(e)})
        q.put(_SENTINEL)
        return

    with LOCK:
        if payload is not None:
            payload = _issue_review(run_id, payload)
        else:
            REGISTRY[run_id]["result"] = result
            REGISTRY[run_id]["status"] = terminal_api_status(result)
    if payload is not None:
        q.put({"event": "gate", "review": payload})
    else:
        if result.get("git_status") == "failed":
            # Same grep-able ERROR signal as the poll path (_advance) — docs/PRODUCTION_READINESS.md
            # item 2. The streaming path has its own terminal branch, so this must be
            # duplicated here rather than shared.
            log.error("api.publish_failed", run_id=run_id,
                      error_log=result.get("error_log", []))
        _write_telemetry(result)
        q.put({"event": "done", "status": REGISTRY[run_id]["status"], "summary": {
            "terminal_status": result.get("terminal_status"),
            "terminal_message": result.get("terminal_message"),
            "grounding_score": result.get("grounding_score"),
            "total_cost_usd": result.get("total_cost_usd"),
            "provider_usage_status": result.get("provider_usage_status", "known"),
            "git_status": result.get("git_status"),
            "html_filename": result.get("html_filename"),
            "slug": result.get("slug"),
        }})
    q.put(_SENTINEL)


def _submit_stream(run_id, invoke_input, finalizing, reviewer_id=None):
    if os.environ.get("API_SYNC") == "1":
        _advance_streaming(run_id, invoke_input, finalizing, reviewer_id)
    else:
        EXECUTOR.submit(_advance_streaming, run_id, invoke_input, finalizing, reviewer_id)


# ---- auth (fail closed) ----
def require_auth(authorization: str = Header(default="")):
    expected = os.environ.get("API_BEARER_TOKEN")
    if not expected:
        raise HTTPException(503, "API_BEARER_TOKEN not configured on the server")
    presented = authorization[7:] if authorization.startswith("Bearer ") else ""
    if not hmac.compare_digest(presented, expected):
        raise HTTPException(401, "invalid or missing bearer token")


def require_reviewer(x_reviewer_token: str = Header(default="")) -> str:
    try:
        return authenticate_reviewer(x_reviewer_token)
    except ReviewerConfigurationError as exc:
        raise HTTPException(503, str(exc)) from exc
    except InvalidReviewerCredential as exc:
        raise HTTPException(401, str(exc)) from exc

# ---- request models ----
class BriefRequirementInput(BaseModel):
    req_id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    mandatory: bool = True
    description: str = ""


class CreateRun(BaseModel):
    topic: str = Field(min_length=1)
    card_id: str = "standalone"
    series: str = "Learning Log"
    brief_requirements: list[BriefRequirementInput] = Field(default_factory=list)

class Feedback(BaseModel):
    feedback: str = Field(min_length=1)


def _guard_request(boundary: str, value) -> None:
    try:
        require_safe_input(boundary, value)
    except GuardrailViolation as exc:
        raise HTTPException(422, {"code": exc.reason, "message": str(exc)}) from None


def _seed_initial_state(body: CreateRun, *, slug: str, run_id: str) -> dict:
    return _build_initial_state(
        body.topic,
        slug,
        body.card_id,
        body.series,
        run_id,
        brief_requirements=[req.model_dump() for req in body.brief_requirements],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the selected CSWP backend at startup so first-run retrieve_kb telemetry
    # measures steady-state query cost, same as the CLI.
    from agent.kb_backend.selector import abort_on_invalid_kb_backend
    from agent.kb_backend import warmup as kb_warmup

    abort_on_invalid_kb_backend()
    log.info("api.warmup", **kb_warmup())
    yield
    EXECUTOR.shutdown(wait=False)
    _conn.close()



app = FastAPI(title="content-agent HITL API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def safe_request_validation_error(request, exc):
    # Pydantic's default error payload echoes rejected input values. Never send
    # such values back in errors for these public-facing authenticated routes.
    return JSONResponse(status_code=422, content={"detail": "Request validation failed."})

REVIEWER_SECURITY_HEADERS = {
    "Content-Security-Policy": REVIEWER_APP_CSP,
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "geolocation=(), camera=(), microphone=(), payment=(), usb=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}


@app.middleware("http")
async def reviewer_security_headers(request, call_next):
    response = await call_next(request)
    for key, value in REVIEWER_SECURITY_HEADERS.items():
        response.headers[key] = value
    if request.url.path.endswith("/events"):
        response.headers["X-Accel-Buffering"] = "no"
    return response

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/runs", status_code=202, dependencies=[Depends(require_auth)])
def create_run(body: CreateRun):
    import uuid
    _guard_request("api_submission", body.model_dump())
    slug = _make_slug(body.topic)
    if not slug:
        raise HTTPException(422, "Topic produces an empty slug")
    run_id = str(uuid.uuid4())
    initial_state = _seed_initial_state(body, slug=slug, run_id=run_id)
    with LOCK:
        REGISTRY[run_id] = {"status": "queued", "initial_state": initial_state,
                            "interrupt_payload": None, "result": None, "error": None}
    _submit(run_id, initial_state, finalizing=False)
    return {"run_id": run_id, "status": "queued"}


@app.get("/runs/{run_id}", dependencies=[Depends(require_auth)])
def get_run(run_id: str):
    with LOCK:
        reg = _recover_pending(run_id)
        if not reg:
            raise HTTPException(404, "unknown run_id")
        out = {"run_id": run_id, "status": reg["status"], "error": reg["error"]}
        if reg["status"] == "awaiting_review":
            out["review"] = reg["interrupt_payload"]
        if reg["result"] is not None:
            r = reg["result"]
            out["summary"] = {
                "terminal_status": r.get("terminal_status"),
                "terminal_message": r.get("terminal_message"),
                "quality_attempts": r.get("quality_attempts"),
                "content_feedback_count": r.get("content_feedback_count"),
                "html_revision_attempts": r.get("html_revision_attempts"),
                "grounding_score": r.get("grounding_score"),
                "total_cost_usd": r.get("total_cost_usd"),
                "provider_usage_status": r.get("provider_usage_status", "known"),
                "hitl_status": r.get("hitl_status"),
                "html_review_status": r.get("html_review_status"),
                "git_status": r.get("git_status"),
                "html_filename": r.get("html_filename"),
            }
        try:
            require_safe_output("api_status", out)
        except GuardrailViolation:
            return {"run_id": run_id, "status": "policy_blocked", "error": "Stored response rejected by privacy guardrail."}
        return out


def _resume(run_id: str, resume_value: dict, reviewer_id: str, review_id: str):
    _guard_request("api_review", resume_value)
    with LOCK:
        binding = _reserve_review(run_id, review_id)
    _submit(run_id, Command(resume={**resume_value, "review_id": binding["review_id"]}),
            finalizing=True, reviewer_id=reviewer_id)
    return {"run_id": run_id, "status": "resuming"}


@app.post("/runs/{run_id}/approve", dependencies=[Depends(require_auth)])
def approve(run_id: str, body: dict | None = None, reviewer_id: str = Depends(require_reviewer),
            x_review_id: str = Header(default="")):
    return _resume(run_id, {"action": "approve", "signoff": body}, reviewer_id, x_review_id)


@app.post("/runs/{run_id}/reject", dependencies=[Depends(require_auth)])
def reject(run_id: str, reviewer_id: str = Depends(require_reviewer), x_review_id: str = Header(default="")):
    return _resume(run_id, {"action": "reject"}, reviewer_id, x_review_id)

@app.post("/runs/{run_id}/feedback", dependencies=[Depends(require_auth)])
def feedback(run_id: str, body: Feedback, reviewer_id: str = Depends(require_reviewer), x_review_id: str = Header(default="")):
    return _resume(run_id, {"action": "feedback", "feedback": body.feedback}, reviewer_id, x_review_id)


# ---- demo SPA: streaming UI surface (additive) -----------------------------
# Mirrors the poll API but drives GRAPH.stream so the SPA can show each node as
# it completes and both HITL gates inline. Compute still runs on the one EXECUTOR.

@app.post("/ui/runs", status_code=202, dependencies=[Depends(require_auth)])
def ui_create_run(body: CreateRun):
    import uuid
    _guard_request("api_submission", body.model_dump())
    slug = _make_slug(body.topic)
    if not slug:
        raise HTTPException(422, "Topic produces an empty slug")
    run_id = str(uuid.uuid4())
    initial_state = _seed_initial_state(body, slug=slug, run_id=run_id)
    with LOCK:
        REGISTRY[run_id] = {"status": "queued", "initial_state": initial_state,
                            "interrupt_payload": None, "result": None, "error": None,
                            "events": queue.Queue()}
    _submit_stream(run_id, initial_state, finalizing=False)
    return {"run_id": run_id, "status": "queued", "slug": slug}


def _resume_stream(run_id: str, resume_value: dict, reviewer_id: str, review_id: str):
    _guard_request("api_review", resume_value)
    with LOCK:
        binding = _reserve_review(run_id, review_id)
    _submit_stream(run_id, Command(resume={**resume_value, "review_id": binding["review_id"]}),
                   finalizing=True, reviewer_id=reviewer_id)
    return {"run_id": run_id, "status": "resuming"}


@app.post("/ui/runs/{run_id}/approve", dependencies=[Depends(require_auth)])
def ui_approve(run_id: str, body: dict | None = None, reviewer_id: str = Depends(require_reviewer),
               x_review_id: str = Header(default="")):
    return _resume_stream(run_id, {"action": "approve", "signoff": body}, reviewer_id, x_review_id)


@app.post("/ui/runs/{run_id}/reject", dependencies=[Depends(require_auth)])
def ui_reject(run_id: str, reviewer_id: str = Depends(require_reviewer), x_review_id: str = Header(default="")):
    return _resume_stream(run_id, {"action": "reject"}, reviewer_id, x_review_id)


@app.post("/ui/runs/{run_id}/feedback", dependencies=[Depends(require_auth)])
def ui_feedback(run_id: str, body: Feedback, reviewer_id: str = Depends(require_reviewer), x_review_id: str = Header(default="")):
    return _resume_stream(run_id, {"action": "feedback", "feedback": body.feedback}, reviewer_id, x_review_id)


@app.get("/ui/runs/{run_id}/events", dependencies=[Depends(require_auth)])
async def ui_events(run_id: str):
    with LOCK:
        reg = REGISTRY.get(run_id)
    if not reg:
        raise HTTPException(404, "unknown run_id")
    q = reg["events"]

    async def gen():
        idle = 0
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                idle += 1
                if idle % 200 == 0:        # ~ every 20s, keep proxies from timing out
                    yield ": keepalive\n\n"
                await asyncio.sleep(0.1)
                continue
            idle = 0
            if item is _SENTINEL:
                yield 'data: {"event": "segment_end"}\n\n'
                break
            try:
                require_safe_output("sse_delivery", item)
            except GuardrailViolation:
                yield 'data: {"event": "error", "error": "Content rejected by privacy guardrail."}\n\n'
                continue
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


def _ls_remote_main_sha(repo_path: str, remote: str) -> str:
    proc = subprocess.run(
        ["git", "ls-remote", remote, "refs/heads/main"],
        cwd=repo_path, capture_output=True, text=True, timeout=30,
    )
    if proc.returncode != 0:
        raise HTTPException(500, "git ls-remote failed")
    line = (proc.stdout or "").splitlines()[0] if proc.stdout else ""
    sha = line.split()[0] if line else ""
    if len(sha) != 40:
        raise HTTPException(500, "could not read remote main SHA")
    return sha


def _record_publish_outcome(run_id: str, **fields) -> None:
    """Persist an explicit publish-attempt audit without changing its result."""
    with LOCK:
        reg = REGISTRY.get(run_id)
        result = reg.get("result") if reg else None
        if not isinstance(result, dict):
            return
        updated = dict(result)
        updated.update(fields)
        reg["result"] = updated

    # A completed graph result carries the semantic trace needed by the normal
    # telemetry writer. Test fixtures and legacy partial records do not, and
    # should still receive the in-memory outcome without fabricating telemetry.
    if "semantic_trace" not in updated:
        return
    try:
        _write_telemetry(updated)
    except Exception as exc:  # publish status must not be masked by audit I/O
        log.error("ui.publish_audit_failed", run_id=run_id, error=safe_exception(exc))


@app.post("/ui/runs/{run_id}/publish", dependencies=[Depends(require_auth)])
def ui_publish(run_id: str):
    """Push the approved commit SHA to remote main. Never force-push; never push ambient main."""
    from config import THEMACHINIST_REPO_PATH

    with LOCK:
        reg = REGISTRY.get(run_id)
        if not reg:
            raise HTTPException(404, "unknown run_id")
        result = reg.get("result") or {}
        if result.get("terminal_status") == "policy_blocked":
            raise HTTPException(409, "Run blocked by privacy guardrail.")
        try:
            require_safe_output("publish", result)
        except GuardrailViolation:
            raise HTTPException(409, "Content rejected by privacy guardrail.") from None
        if (not approval_origin_valid(result, 1, publishing=True)
                or not approval_origin_valid(result, 2, publishing=True)
                or not receipt_valid(result, publishing=True)
                or not initial_equivalence_valid(result)):
            raise HTTPException(409, "current Gate 1, initial HTML, and Gate 2 approvals are required")
        git_status = result.get("git_status")
        if git_status not in ("merged", "tagged_and_merged"):
            raise HTTPException(409, f"run git_status is {git_status!r}, "
                                      "not 'merged' or 'tagged_and_merged'")
        slug = result.get("slug")
        git_commit_sha = result.get("git_commit_sha")
        expected_remote = result.get("publish_expected_remote_sha")

    if not git_commit_sha or not expected_remote:
        _record_publish_outcome(
            run_id,
            publish_status="blocked_missing_approval_parent",
            publish_error="missing git_commit_sha or publish_expected_remote_sha",
        )
        raise HTTPException(409, "missing git_commit_sha or publish_expected_remote_sha")

    from agent.publish_target import evaluate_publish_target
    decision = evaluate_publish_target(require_push_enabled=True)
    if not decision.allowed:
        log.error("ui.publish_target_denied", run_id=run_id,
                  target=decision.target, reason=decision.reason)
        _record_publish_outcome(
            run_id,
            publish_status="target_denied",
            publish_error=decision.reason,
        )
        raise HTTPException(409, f"publish target denied: {decision.reason}")

    remote = os.environ.get("PUBLISH_REMOTE", "origin")
    netlify_base = os.environ.get("NETLIFY_BASE_URL", "https://tmw-demo-site.netlify.app").rstrip("/")

    try:
        remote_sha = _ls_remote_main_sha(THEMACHINIST_REPO_PATH, remote)
    except HTTPException as exc:
        _record_publish_outcome(
            run_id,
            publish_status="remote_read_failed",
            publish_error=str(exc.detail),
        )
        raise
    except (subprocess.TimeoutExpired, OSError) as e:
        log.error("ui.publish_error", run_id=run_id, remote=remote, error=safe_exception(e))
        _record_publish_outcome(
            run_id,
            publish_status="remote_read_failed",
            publish_error=safe_exception(e),
        )
        raise HTTPException(500, f"git ls-remote could not run: {safe_exception(e)}")

    if remote_sha != expected_remote:
        _record_publish_outcome(
            run_id,
            publish_observed_remote_sha=remote_sha,
            publish_status="remote_parent_mismatch",
            publish_error="remote main changed since approval; push aborted",
        )
        raise HTTPException(409, "remote main changed since approval; push aborted")

    try:
        proc = subprocess.run(
            ["git", "push", remote, f"{git_commit_sha}:refs/heads/main"],
            cwd=THEMACHINIST_REPO_PATH, capture_output=True, text=True, timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError) as e:
        log.error("ui.publish_error", run_id=run_id, remote=remote, error=safe_exception(e))
        _record_publish_outcome(
            run_id,
            publish_observed_remote_sha=remote_sha,
            publish_status="push_error",
            publish_error=safe_exception(e),
        )
        raise HTTPException(500, f"git push could not run: {safe_exception(e)}")

    if proc.returncode != 0:
        # Fixed diagnostic categories, never subprocess-controlled text.
        failure = ("git push failed: authentication failed"
                   if "authentication failed" in proc.stderr.lower() else "git push failed")
        log.error("ui.publish_failed", run_id=run_id, remote=remote,
                   returncode=proc.returncode)
        _record_publish_outcome(
            run_id,
            publish_observed_remote_sha=remote_sha,
            publish_status="push_failed",
            publish_error=failure,
        )
        raise HTTPException(500, failure)

    try:
        after = _ls_remote_main_sha(THEMACHINIST_REPO_PATH, remote)
    except HTTPException as exc:
        _record_publish_outcome(
            run_id,
            publish_observed_remote_sha=remote_sha,
            publish_status="post_push_remote_read_failed",
            publish_error=str(exc.detail),
        )
        raise
    except (subprocess.TimeoutExpired, OSError) as e:
        _record_publish_outcome(
            run_id,
            publish_observed_remote_sha=remote_sha,
            publish_status="post_push_remote_read_failed",
            publish_error=safe_exception(e),
        )
        raise HTTPException(500, f"git ls-remote could not run after push: {safe_exception(e)}")
    if after != git_commit_sha:
        _record_publish_outcome(
            run_id,
            publish_observed_remote_sha=remote_sha,
            publish_status="post_push_sha_mismatch",
            publish_error="remote main does not match approved git_commit_sha",
            published_remote_sha=after,
        )
        raise HTTPException(500, "remote main does not match approved git_commit_sha")

    live_url = f"{netlify_base}/{slug}"
    _record_publish_outcome(
        run_id,
        publish_observed_remote_sha=remote_sha,
        publish_status="published",
        publish_error=None,
        published_remote_sha=after,
        published_live_url=live_url,
    )
    log.info("ui.publish", run_id=run_id, slug=slug, remote=remote,
             git_commit_sha=git_commit_sha, live_url=live_url)
    return {"live_url": live_url, "git_commit_sha": git_commit_sha}


@app.get("/", include_in_schema=False)
def demo_index():
    index = _STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(404, "demo UI not installed (static/index.html missing)")
    return FileResponse(index)


app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
