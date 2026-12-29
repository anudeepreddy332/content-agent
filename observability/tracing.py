"""
Opt-in LangSmith tracing — OFF by default, additive to structlog (never replaces it).

Tracing auto-enables when BOTH of these env vars are set:
    LANGCHAIN_API_KEY=<key>
    LANGCHAIN_PROJECT=<project name>

No extra flag is required. LANGSMITH_TRACING="0" is a force-off override: if set,
tracing stays off even when both vars above are present. Any other value of
LANGSMITH_TRACING (including unset) is ignored — it is not required to opt in.

If the key or project is missing (and the force-off override isn't set),
`setup_langsmith_tracing()` is a true no-op: it reads env vars and returns False,
with zero imports beyond the stdlib and zero side effects. There is no latency or
error-surface cost to leaving tracing off.

When enabled, this normalizes LANGSMITH_TRACING to the literal string "true" that
langchain_core/langsmith actually check for internally (langsmith.utils.get_env_var
requires the string "true", not "1"). Once set, LangGraph's native LangChain-callback-
based tracing picks up every node run automatically: no graph.invoke()/build_graph()
prompt or prompt_version changes. Runtime invocations use a metadata-only client;
raw provider SDK wrapping is intentionally disabled.
structlog keeps logging every node exactly as before — this is purely additive.
"""
import os

from observability.logger import get_logger

log = get_logger("tracing")


def setup_langsmith_tracing() -> bool:
    """Enable LangSmith tracing iff LANGCHAIN_API_KEY and LANGCHAIN_PROJECT are both
    set, unless LANGSMITH_TRACING="0" forces it off. Returns True if enabled, False
    if left off (the default). Never raises — a missing/invalid var just means no
    tracing, not a startup failure."""
    if os.environ.get("LANGSMITH_TRACING") == "0":
        return False
    if not os.environ.get("LANGCHAIN_API_KEY"):
        return False
    project = os.environ.get("LANGCHAIN_PROJECT")
    if not project:
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
    os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"
    log.info("tracing.langsmith_enabled", project=project)
    return True


def is_tracing_enabled() -> bool:
    """Cheap, import-free check of the current tracing state, intended to be called
    after setup_langsmith_tracing() has run at process startup. Used to decide
    whether to capture numeric provider usage/cost — never imports langsmith itself."""
    return os.environ.get("LANGSMITH_TRACING") == "true"


def privacy_tracing_context(run_id=None):
    """Native graph tracing using a metadata-only client on runtime entrypoints.

    Do not wrap the provider SDK: its callbacks could record responses or
    transport exceptions before the application's privacy check.
    """
    from contextlib import nullcontext

    if not is_tracing_enabled():
        return nullcontext()

    from uuid import UUID
    try:
        correlation_id = str(UUID(run_id))
    except (ValueError, TypeError, AttributeError):
        correlation_id = None

    from langsmith import Client
    from langsmith.run_helpers import tracing_context

    class MetadataClient(Client):
        @staticmethod
        def safe_fields(fields):
            fields = dict(fields)
            for name in ("inputs", "outputs", "events", "attachments", "serialized", "tags"):
                fields.pop(name, None)
            if fields.get("error"):
                fields["error"] = "execution_failed"
            extra = fields.pop("extra", {}) or {}
            metadata = extra.get("metadata", {}) or {}
            usage = metadata.get("usage_metadata", {}) or {}
            fields["extra"] = {"metadata": {"run_id": correlation_id, "usage_metadata": {
                key: value for key, value in usage.items()
                if key in {"input_tokens", "output_tokens", "total_tokens", "total_cost"}
                and type(value) in (int, float)
            }}}
            return fields

        def create_run(self, name, inputs, run_type, **kwargs):
            return super().create_run(name, {}, run_type, **self.safe_fields(kwargs))

        def update_run(self, run_id, **kwargs):
            return super().update_run(run_id, **self.safe_fields(kwargs))

    return tracing_context(client=MetadataClient(hide_inputs=True, hide_outputs=True))
