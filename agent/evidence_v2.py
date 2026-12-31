"""Bounded static code evidence. No generated code is executed.

The model cannot create a proof or choose a route. The complete Call B roster
is retained during this migration; a bound adverse external observation is
never overwritten by a local proof.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import io
import tokenize
import json
import re

from markdown_it import MarkdownIt

V2 = "evidence-v2"
V1 = "evidence-v1"
PROOF_VERSION = "LOCAL_CODE_V1"


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def contract(state):
    return state.get("evidence_contract", V1)


def _literal(node):
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10**12:
        return str(node.value)
    if isinstance(node, ast.Constant) and type(node.value) is float and abs(node.value) <= 10**12:
        return repr(node.value)
    return None


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _name(node.value)
        if base:
            return base + "." + node.attr
    return None


def _breaks(loop):
    pending = list(loop.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Break):
            return True
        if not isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef,
                                 ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(node))
    return False


def _blocks(draft):
    # Strict LF, unindented top-level Python fences, ASCII code (AST column
    # offsets are UTF-8 bytes; unsupported Unicode is not certified).
    if not isinstance(draft, str) or len(draft.encode()) > 100_000 or "\r" in draft:
        return
    lines = draft.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for token in MarkdownIt("commonmark").parse(draft):
        if token.type != "fence" or token.level != 0 or token.info.strip() not in ("python", "py"):
            continue
        first, last = token.map
        if (last - first < 3 or not lines[first].startswith("```")
                or not re.fullmatch(r"`{3,}[ \t]*\n?", lines[last - 1])):
            continue
        start, end = offsets[first + 1], offsets[last - 1]
        code = draft[start:end]
        if code != token.content or not code.isascii() or len(code) > 12_000:
            continue
        try:
            depth = 0
            for index, lexeme in enumerate(tokenize.generate_tokens(io.StringIO(code).readline)):
                if lexeme.type == tokenize.OP:
                    depth += (lexeme.string in ("(", "[", "{")) - (lexeme.string in (")", "]", "}"))
                if index > 2500 or not 0 <= depth <= 30:
                    raise ValueError("code_token_limit")
            tree = ast.parse(code)
            nodes = list(ast.walk(tree))
        except (SyntaxError, ValueError, RecursionError, MemoryError, tokenize.TokenError):
            continue
        if len(nodes) > 2000:
            continue
        code_offsets = [start]
        for line in code.splitlines(keepends=True):
            code_offsets.append(code_offsets[-1] + len(line))
        yield start, end, nodes, code_offsets


def _facts(nodes):
    """Closed grammar: only syntactic properties, not API/runtime semantics."""
    for node in nodes:
        if isinstance(node, ast.Call):
            name = _name(node.func)
            args = [_literal(arg) for arg in node.args]
            if name and args and all(arg is not None for arg in args):
                yield (node, "literal_call", f"The code calls {name} with literal positional arguments ({', '.join(args)}).", "supported")
            for keyword in node.keywords:
                value = _literal(keyword.value)
                if name and keyword.arg and value is not None:
                    yield (node, "literal_keyword", f"The code passes {keyword.arg}={value} to {name}.", "supported")
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = _literal(node.value)
            if value is not None:
                yield (node, "literal_assignment", f"The code assigns the literal {value} to {node.targets[0].id}.", "supported")
            # Narrow selection-expression grammar, no semantic interpretation.
            sub = node.value
            if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                index = sub.slice
                if (isinstance(index, ast.Call) and _name(index.func) == "int"
                        and len(index.args) == 1 and not index.keywords):
                    inner = index.args[0]
                    if (isinstance(inner, ast.Call) and (_name(inner.func) or "").endswith(".argmin")
                            and len(inner.args) == 1 and isinstance(inner.args[0], ast.Name)
                            and not inner.keywords):
                        yield (node, "selection_expression", f"The selection expression is {ast.unparse(sub)}.", "supported")
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            if (_name(node.iter.func) == "range" and len(node.iter.args) == 1
                    and not node.iter.keywords and (n := _literal(node.iter.args[0])) is not None
                    and isinstance(node.iter.args[0].value, int)):
                yield (node.iter, "range_header", f"The loop header uses range({n}).", "supported")
                if _breaks(node):
                    yield (node.iter, "range_break", f"The loop header uses range({n}) and the loop contains a break targeting it.", "supported")
                    yield (node.iter, "exact_count_veto", f"The loop runs exactly {n} iterations.", "limited")



def occurrence_valid(draft, occurrence):
    start, end = occurrence.get("start"), occurrence.get("end")
    return (type(start) is int and type(end) is int and 0 <= start < end <= len(draft)
            and occurrence.get("quote") == draft[start:end]
            and occurrence.get("sha256") == sha(draft[start:end]))


def derive_proofs(state, inventory):
    draft = state.get("draft_markdown") or ""
    proofs = {}
    claims = inventory.get("claims", [])
    if len(claims) > 200:
        return proofs
    blocks = [(start, end, nodes, offsets, list(_facts(nodes)))
              for start, end, nodes, offsets in _blocks(draft)]
    for claim in claims:
        occurrences = claim.get("occurrences") or []
        candidates = []
        if len(occurrences) > 32:
            continue
        for occ in occurrences:
            if not occurrence_valid(draft, occ):
                break
            matches = []
            for start, end, nodes, offsets, facts in blocks:
                if not start <= occ["start"] < occ["end"] <= end:
                    continue
                # An explicit description of sustained loss reduction is not
                # established by a unique argmin selection expression over a
                # recorded list. Scope this veto to the exact anchored comment
                # naming the criterion; do not infer runtime semantics.
                selections = [f for f in facts if f[1] == "selection_expression"]
                anchor = draft[occ["start"]:occ["end"]]
                if (len(selections) == 1 and re.search(r"\bsteepest sustained (?:drop|loss reduction)\b", claim["claim_text"], re.I)
                        and re.search(r"\bsteepest\s+(?:#\s*)?sustained (?:drop|loss reduction)\b", anchor, re.I)
                        and all(line.lstrip().startswith("#") for line in anchor.splitlines())):
                    selected = selections[0][0]
                    index = selected.value.slice.args[0].args[0].id
                    # List initialization plus one append of a scalar sum;
                    # no claimed slope/trajectory criterion in this evidence.
                    init = [n for n in nodes if isinstance(n, ast.Assign) and
                            any(isinstance(t, ast.Name) and t.id == index for t in n.targets)]
                    append = [n for n in nodes if isinstance(n, ast.Call) and
                              _name(n.func) == index + ".append"]
                    if (len(init) == 1 and isinstance(init[0].value, ast.List) and not init[0].value.elts
                            and len(append) == 1 and len(append[0].args) == 1
                            and isinstance(append[0].args[0], ast.Call)
                            and _name(append[0].args[0].func) == "float"):
                        a = offsets[selected.lineno - 1] + selected.col_offset
                        b = offsets[selected.end_lineno - 1] + selected.end_col_offset
                        matches.append({"rule": "selection_criterion_veto", "outcome": "limited",
                                        "fact": selections[0][2], "block_span": [start, end],
                                        "block_sha256": sha(draft[start:end]), "ast_span": [a,b],
                                        "ast_sha256": sha(draft[a:b]), "occurrence": occ})
                for node, rule, proposition, outcome in facts:
                    if claim["claim_text"] != proposition:
                        if not (rule == "exact_count_veto" and re.fullmatch(
                                r"The [A-Za-z][A-Za-z0-9 _-]{0,100} runs " + re.escape(proposition.split()[4])
                                + r" iterations per candidate [A-Za-z][A-Za-z0-9 _-]{0,100}\.", claim["claim_text"])):
                            continue
                        proposition = claim["claim_text"]
                    a = offsets[node.lineno - 1] + node.col_offset
                    b = offsets[node.end_lineno - 1] + node.end_col_offset
                    if occ["start"] <= a < b <= occ["end"]:
                        matches.append({"rule": rule, "outcome": outcome, "fact": proposition,
                                        "block_span": [start, end], "block_sha256": sha(draft[start:end]),
                                        "ast_span": [a, b], "ast_sha256": sha(draft[a:b]),
                                        "occurrence": occ})
            if len(matches) != 1:
                break
            candidates.append(matches[0])
        if occurrences and len(candidates) == len(occurrences) and len({c["outcome"] for c in candidates}) == 1:
            core = {"version": PROOF_VERSION, "run_id": state.get("run_id"),
                    "episode": state.get("quality_episode"), "attempt": state.get("quality_attempts"),
                    "iteration": state.get("iterations"),
                    "request_id": f"{state.get('run_id')}:{state.get('iterations')}:verify",
                    "claim_id": claim["claim_id"],
                    "claim_sha256": sha(claim["claim_text"]), "draft_sha256": sha(draft),
                    "parser": "commonmark-python-ast-v1", "facts": candidates,
                    "assumptions": ["Syntax only; no runtime execution, alias or API semantics inferred."]}
            proofs[claim["claim_id"]] = {**core, "proof_sha256": digest(core)}
    return proofs


def compose(state, inventory, external_rows):
    """Keep every claim and all adverse external observations; mint local rows only here."""
    proofs = derive_proofs(state, inventory)
    expected = {c["claim_id"]: c["claim_text"] for c in inventory["claims"]}
    if (len(external_rows) != len(expected)
            or {r["claim_id"]: r["claim"] for r in external_rows} != expected
            or any(r.get("analysis_validity") != "VALID" for r in external_rows)):
        raise ValueError("v2_external_roster_invalid")
    rows = []
    for external in external_rows:
        row = copy.deepcopy(external)
        if any(k in row for k in ("local_proof", "evidence_authority")):
            raise ValueError("v2_foreign_authority")
        proof = proofs.get(row["claim_id"])
        row["evidence_authority"] = "external"
        # An unbound adverse assertion is an invalid observation, not proof
        # of contradiction. Do not downgrade it into an accepted disposition.
        if any(not b.get("evidence_spans") for b in row.get("blockers", [])):
            raise ValueError("v2_unbound_adverse_observation")
        if proof and proof["facts"][0]["outcome"] == "limited":
            row["local_proof"] = proof
            row["evidence_authority"] = "local_limitation"
            row["status"] = "unverified"
            explanation = ("The selection expression does not establish a steepest sustained-drop criterion."
                           if proof["facts"][0]["rule"] == "selection_criterion_veto" else
                           "The anchored loop contains a break; an exact iteration count is not established.")
            row["blockers"].append({"kind": "limitation", "explanation": explanation,
                "evidence_spans": [], "local_proof_sha256": proof["proof_sha256"]})
        elif (proof and not row.get("blockers") and not row.get("support_spans")
              and not row.get("full_entailment") and "DETERMINISTIC_FACT_VETO" not in row.get("reason_codes", [])):
            row.update(evidence_authority="local", local_proof=proof, status="verified",
                       reason_codes=["DETERMINISTIC_LOCAL_SYNTAX"], source_kind="local_code")
        rows.append(row)
    return rows


def valid_state(state):
    """Fail closed on mixed/stale authority and every occurrence/proof mismatch."""
    version = contract(state)
    inventory = state.get("claim_inventory") or {}
    rows = state.get("grounding_report") or []
    if version == V1:
        return inventory.get("schema_version", 1) == 1 and not any(
            isinstance(r, dict) and ("evidence_authority" in r or "local_proof" in r) for r in rows)
    if version != V2 or inventory.get("schema_version") != 2:
        return False
    try:
        draft = state["draft_markdown"]
        claims = inventory["claims"]
        if (inventory["draft_sha256"] != sha(draft)
                or inventory["run_id"] != state["run_id"] or inventory["iteration"] != state["iterations"]
                or not claims or len(rows) != len(claims)
                or {r["claim_id"]: r["claim"] for r in rows} != {c["claim_id"]: c["claim_text"] for c in claims}
                or any(not c["occurrences"] or not all(occurrence_valid(draft, o) for o in c["occurrences"]) for c in claims)):
            return False
        if (len({c["claim_id"] for c in claims}) != len(claims)
                or len({r["claim_id"] for r in rows}) != len(rows)):
            return False
        from agent.claim_inventory import compute_claim_id, inventory_critical_failures, _draft_section_spans, _section_at
        from agent.semantic_analyzer.contract import build_evidence_manifest
        if inventory_critical_failures(inventory) or any(compute_claim_id(c["claim_text"]) != c["claim_id"] for c in claims):
            return False
        release_index = (state.get("release_identity") or {}).get("anchor_index_version")
        if release_index is not None and inventory.get("anchor_index_version") != release_index:
            return False
        if inventory.get("anchor_index_version") is not None:
            from agent.anchor_index import DocumentIndex, VERSION
            from agent.claim_inventory import ANCHOR_UNRESOLVED, ANCHOR_BOUND, ANCHOR_BOUND_MULTIPLE
            if inventory["anchor_index_version"] != VERSION:
                return False
            index = DocumentIndex(draft)
            for claim in claims:
                bindings = claim.get("anchor_bindings")
                if (not isinstance(bindings, list) or not bindings
                        or bindings[0]["anchor_quote"] != claim["anchor_quote"]
                        or bindings[0]["section"] != claim["section"]
                        or bindings[0]["claim_type"] != claim["claim_type"]):
                    return False
                expected = {}
                for binding in bindings:
                    if compute_claim_id(binding["claim_text"]) != claim["claim_id"]:
                        return False
                    status, spans = index.resolve(binding)
                    if status in ANCHOR_UNRESOLVED:
                        return False
                    for a, b in spans:
                        expected[a, b] = index.occurrence(a, b)
                if (claim["occurrences"] != [expected[k] for k in sorted(expected)]
                        or claim["anchor_validity"] != (ANCHOR_BOUND if len(expected) == 1 else ANCHOR_BOUND_MULTIPLE)):
                    return False
        elif any("anchor_bindings" in c or any("block_id" in o for o in c["occurrences"]) for c in claims):
            return False
        sections = _draft_section_spans(draft)
        if any(o.get("section") != _section_at(sections, o["start"], o["end"])
               for c in claims for o in c["occurrences"]):
            return False
        manifest = {x["evidence_id"]: x["source_text"] for x in build_evidence_manifest(
            request_id=f"{state['run_id']}:{state['iterations']}:verify",
            web_sources=state.get("web_sources"), kb_results=state.get("kb_results"))}
        proofs = derive_proofs(state, inventory)
        for row in rows:
            support = row.get("support_spans") or []
            blockers = row.get("blockers") or []
            for span in support + [s for b in blockers for s in b.get("evidence_spans", [])]:
                source = manifest.get(span["evidence_id"])
                a, b = span["start"], span["end"]
                if (source is None or type(a) is not int or type(b) is not int or not 0 <= a < b <= len(source)
                        or not span["text"].strip() or source[a:b] != span["text"]):
                    return False
            if any(not b.get("evidence_spans") and not b.get("local_proof_sha256") for b in blockers):
                return False
            authority = row.get("evidence_authority")
            proof = proofs.get(row["claim_id"])
            if row.get("analysis_validity") != "VALID":
                return False
            if authority == "local":
                if (not proof or row.get("local_proof") != proof or proof["facts"][0]["outcome"] != "supported"
                        or row["status"] != "verified" or row.get("support_spans") or row.get("blockers")
                        or row.get("full_entailment") is not False):
                    return False
            elif authority == "local_limitation":
                if (not proof or row.get("local_proof") != proof or proof["facts"][0]["outcome"] != "limited"
                        or row["status"] != "unverified" or not any(
                            b.get("local_proof_sha256") == proof["proof_sha256"] and b["kind"] == "limitation"
                            for b in row["blockers"])):
                    return False
            elif (authority != "external" or "local_proof" in row
                    or any(b.get("local_proof_sha256") for b in blockers)
                    or (row.get("status") == "verified" and (not support or blockers or row.get("full_entailment") is not True))
                    or (proof and proof["facts"][0]["outcome"] == "limited")):
                return False
        return True
    except (KeyError, TypeError, ValueError, RecursionError):
        return False


PROMPT = """
For local code properties, use precise atomic propositions, not inferred runtime
behavior. Where the source literally supports it, use these forms:
The code calls NAME with literal positional arguments (A, B).
The code passes KEY=VALUE to NAME.
The code assigns the literal VALUE to NAME.
The loop header uses range(N).
The loop header uses range(N) and the loop contains a break targeting it.
The selection expression is EXPRESSION.
Do not suppress other substantive claims. Anchor each proposition to its
actual exact code, including unique context when lines repeat. Do not claim
exact execution counts, API behavior, axes or mathematical convergence from syntax.
"""

CALL_B_PROMPT = """
External evidence only: when a narrow local syntax proposition is not independently
supported by retrieved passages, return no support, full_entailment=false and
no blockers. Absence of evidence is not affirmative contradiction or limitation.
Every adverse observation must have exact retrieved evidence establishing it.
Do not suppress actual adverse evidence or claim full entailment without support.
"""
