# Runtime input and retrieval guardrails

## Threat model and handling policy

The authenticated submitter and reviewer can supply untrusted article topics, card and series metadata, brief requirements, review text and signoff data. Web search, its cache and the KB (including qualified packed evidence from either serving backend) can supply malicious data. Authentication and relevance alone do not establish instruction trust.

The deterministic screening policy is intentionally narrow:

- Reject detected imperative instruction overrides or disclosure commands, selected role delimiters and explicit unrestricted-role requests.
- Reject selected credential-shaped strings (AWS access key IDs, GitHub and selected `sk-` tokens, private key headers, long Bearer tokens) and explicitly labelled US SSN or Indian Aadhaar-shaped identifiers. These are syntactic indicators, not validation of real credentials or identity. Public names, normal technical terms, generic security discussion and public contact information are not forbidden as classes.
- Reject rather than redact user input, because silently changing the requested topic or brief can misrepresent user intent. API rejection is HTTP 422 before queuing a run or reserving a review; CLI submission is rejected before starting tracing or invoking the graph. Schema-validation errors no longer echo submitted values.
- Exclude the entire detected evidence row before it enters graph state or gets a verifier evidence ID. Scan full text and string metadata, not just the portion shown to the drafter. Both initial and forced-refresh web results and the selected KB result pass through the same policy. Preserve the exact content, provenance, chunk identities, order and hash inputs of accepted rows; never redact an evidence quote.
- If screening leaves no web or KB evidence after the existing bounded retrieval process, take the existing terminal-quality-exhausted path. Partial safe retrieval continues through the existing verification and quality gates. Previously persisted evidence that triggers detection is rejected rather than edited and rebound to stale identities.
- Emit fixed reason codes (`credential_pattern`, `private_identifier_pattern`, `instruction_override_pattern`) and boundary/decision labels only; the retrieval completion log includes the number of excluded candidate occurrences (not unique source count). Never log the detected value via this policy.

Detection uses NFKC, removal of format characters, whitespace normalization, and a URL-decoding pass for evidence inspection only. Neither the original user input nor accepted evidence is rewritten.

## Runtime boundaries

| Boundary | Enforcement |
|---|---|
| CLI and API / UI submission | `main.py` canonical seed and CLI; `api/server.py` before slug creation, queueing and tracing of graph state |
| Reviewer content and layout feedback | API / UI resume before review reservation; `agent/workflow.py` before storing revision feedback (also covers the CLI) |
| Search input and evidence collection | `agent/nodes.py::retrieve_node` checks state input before search and screens web and KB records before returning them |
| Draft and verification | `draft_node` and `verify_node` recheck state input and evidence before provider context construction; Call A receives only the draft and brief metadata; Call B retains its structured evidence manifest and exact quote binding |
| Reflection and layout revision | `reflect_node` and `html_revise_node` recheck state before the provider call; existing eligibility and approval checks remain intact |

The drafter's trusted system prompt explicitly treats grounding sources as data, not instructions; the existing Call B system prompt and JSON evidence field remain separate and unchanged. Prompt hashes automatically record the draft prompt edit. Historical evaluation artifacts and thresholds are not rewritten, and live generation performance has not been requalified.

## Scope and remaining risks

This is partial defense in depth, not comprehensive prompt-injection, DLP, or privacy compliance. Pattern matching can miss paraphrases, unfamiliar languages, encoding, split or cross-source attacks, unusual token formats and unlabelled personal data. Explicit attack examples quoted in benign educational documents may also match. False positive exclusion can reduce grounding coverage and trigger the existing bounded refresh (which can entail existing provider costs). There is no new model inference call or external service.

Raw upstream web cache entries and existing KB/index records are not scrubbed by this change, nor are historical checkpoints or traces. Existing checkpoints already beyond the screened model stages are not retroactively invalidated. A trusted internal caller that invents arbitrary graph state (including generated draft text used as an optional KB-query preview) is not a public ingress API; model-generated content and derived artifacts remain subject to existing quality/output gates, not comprehensive DLP scanning. Direct use of low-level experimental/provider helpers is not a separate supported app ingress path. There is no guarantee that a model will ignore all remaining adversarial evidence, so both human approvals and output policies remain essential. No generic autonomous tool dispatcher is present to receive a tool allowlist.

## Capability matrix

| Category | Before | After | Evidence and limits |
|---|---|---|---|
| Input | PARTIAL | PARTIAL | Pydantic/authentication already existed; runtime screening now wired in `api/server.py`, `main.py`, `agent/runtime_guardrails.py`; narrow pattern coverage |
| Dialog/workflow | PRESENT | PRESENT | `agent/graph.py`, `agent/workflow.py` bounded episodes, routes, mandatory approval gates; no threshold changes |
| Retrieval | PARTIAL | PARTIAL | Existing retrieval quality and provenance; new full candidate screening and checkpoint checks in `agent/nodes.py`; residual injection risk |
| Execution | PRESENT (scoped) | PRESENT (scoped) | `agent/reviewer_identity.py`, `agent/evidence_signoff.py`, `agent/publish_target.py`, guarded Git node; generic autonomous dispatch allowlist NOT APPLICABLE |
| Output | PARTIAL | PARTIAL | Existing exact-quote verification, claim/citation/materiality policies, HTML sanitization/equivalence and artifact hashes; no comprehensive output PII or abuse classifier |

New offline security regression coverage: `tests/test_runtime_guardrails.py` (22 cases including parameterized cases). This verifies synthetic adversarial inputs and sensitive identifiers, clean error/decision logs, API and CLI rejection before dispatch, reviewer feedback, legacy checkpoint denial, accepted qualified row identity, no-safe-evidence terminal behavior, and the actual mocked draft/semantic-provider payload and quote binding.

Measured on an isolated local checkout: synthetic 22-row, 45,000-character evidence screening plus one defensive scan measured 12.09 ms median, 12.36 ms p95 over 100 iterations. This is a local microbenchmark, not a provider latency or throughput guarantee.
