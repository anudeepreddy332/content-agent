"""Draft-bound review units, not semantic propositions or evidence proofs.

Coverage is structural only. No claim, materiality or local proof is minted here.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass

from agent.claim_inventory import (ANCHOR_BOUND, ANCHOR_BOUND_MULTIPLE, ClaimExtractorRow,
                                   bind_anchor_occurrences)

VERSION = "source-unit-call-a-v1"
MAX_UNITS = 4000
MAX_DIRECTORY_BYTES = 300_000
# Cues are review boundaries, never semantic parsing. Do not split decimals.
_CUE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9])|(?=\b(?:which (?:makes?|means?|causes?|allows?|is why)|(?:but|therefore|thus|hence|because)\s)\b)", re.I)
_COMPOUND = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.With,
             ast.AsyncWith, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Match)


class CoverageError(ValueError):
    """A safe bounded error code, not provider content."""


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Unit:
    id: str
    block_id: str
    start: int
    end: int
    kind: str
    required: bool = False
    target: str | None = None
    literals: tuple = ()


def _numeric(node, depth=0):
    """Separate bounded *syntax* grammar; never use semantic-proof helpers/eval."""
    if depth > 8:
        raise ValueError("literal_depth")
    if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) <= 10**12:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _numeric(node.operand, depth + 1)
        if type(val) in (int, float):
            return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, (ast.List, ast.Tuple)) and 0 < len(node.elts) <= 64:
        return tuple(_numeric(x, depth + 1) for x in node.elts)
    raise ValueError("not_numeric_literal")


def _simple_callee(node):
    return isinstance(node, ast.Name) or (isinstance(node, ast.Attribute) and _simple_callee(node.value))


def _assignment(node):
    if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
        return None
    rhs = node.value
    try:
        if isinstance(rhs, ast.Call):
            if not _simple_callee(rhs.func) or rhs.keywords or len(rhs.args) != 1:
                return None
            values = tuple(_numeric(a) for a in rhs.args)
        else:
            values = (_numeric(rhs),)
        # Scope the hard guard to demonstrated repeated list/tuple literals.
        # Other statements remain ordinary stochastic review opportunities.
        if any(isinstance(v, tuple) for v in values):
            return node.targets[0].id, values
    except (ValueError, RecursionError):
        pass
    return None


def _trim(draft, start, end):
    while start < end and draft[start].isspace():
        start += 1
    while start < end and draft[end - 1].isspace():
        end -= 1
    return start, end


def _prose_spans(draft, block):
    text = draft[block.start:block.end]
    # Avoid pretending to parse equations or inline code. Mask protected runs
    # only for cue detection; never mutate the original source.
    masked = re.sub(r"`+[^`\n]*`+|\$[^$\n]*\$", lambda m: "_" * len(m[0]), text)
    cuts = [0, *(m.start() for m in _CUE.finditer(masked) if m.start()), len(text)]
    return [(block.start + a, block.start + b, "prose", None) for a, b in zip(cuts, cuts[1:])]


def _code_spans(index, block):
    nodes, offsets = index.python[block.label]
    statements = []
    for n in nodes:
        if not isinstance(n, ast.stmt) or isinstance(n, _COMPOUND):
            continue
        a = offsets[n.lineno - 1] + n.col_offset
        b = offsets[n.end_lineno - 1] + n.end_col_offset
        statements.append((a, b, "statement", _assignment(n)))
    out, cursor = [], block.start
    def gaps(a, b):
        # Headers, comments, output, and fence markers remain reviewable;
        # separate physical lines without guessing runtime semantics.
        for line in index.draft[a:b].splitlines(keepends=True):
            out.append((a, a + len(line), "code_context", None))
            a += len(line)
    for a, b, kind, fact in sorted(statements):
        if a < cursor or b > block.end:
            raise CoverageError("coverage_statement_overlap")
        gaps(cursor, a)
        out.append((a, b, kind, fact))
        cursor = b
    gaps(cursor, block.end)
    return out


class CoverageDirectory:
    def __init__(self, index):
        self.index = index
        draft = index.draft
        parts = []
        for block in index.blocks:
            if block.label in index.python:
                spans = _code_spans(index, block)
            elif block.kind == "paragraph_open":
                spans = _prose_spans(draft, block)
            else:
                spans = [(block.start, block.end, "block", None)]
            for a, b, kind, fact in spans:
                a, b = _trim(draft, a, b)
                if a < b:
                    parts.append((block.label, a, b, kind, fact))
        if not parts or len(parts) > MAX_UNITS:
            raise CoverageError("coverage_unit_limit")
        repetitions = {}
        for block_id, a, b, _, fact in parts:
            if fact:
                repetitions.setdefault(draft[a:b], set()).add(block_id)
        units = []
        for i, (block_id, a, b, kind, fact) in enumerate(parts, 1):
            required = bool(fact and len(repetitions[draft[a:b]]) > 1)
            key = _sha(compact([VERSION, index.sha256, block_id, a, b, kind, required, draft[a:b]]))[:12]
            units.append(Unit(f"u{i}-{key}", block_id, a, b, kind, required,
                              fact[0] if required else None, fact[1] if required else ()))
        self.units = tuple(units)
        self.by_id = {u.id: u for u in units}
        by_block = {}
        for u in units:
            by_block.setdefault(u.block_id, []).append([u.id, "required_assignment" if u.required else u.kind,
                                                        draft[u.start:u.end]])
        self.serialized = compact({"contract": VERSION, "blocks": list(by_block.items())})
        if len(self.serialized.encode()) > MAX_DIRECTORY_BYTES:
            raise CoverageError("coverage_directory_limit")
        self.sha256 = _sha(self.serialized)

    def user_message(self, original):
        return original + "\n\nSource-unit directory: blocks contain [unit_id, kind, exact source text]:\n" + self.serialized

    def parse(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"contract", "groups"} or payload["contract"] != VERSION:
            raise CoverageError("coverage_contract")
        groups = payload["groups"]
        if not isinstance(groups, list) or len(groups) != len(self.units):
            raise CoverageError("coverage_group_count")
        rows, assignments, seen = [], [], set()
        for group in groups:
            if not isinstance(group, dict) or set(group) != {"unit_id", "rows"}:
                raise CoverageError("coverage_group_schema")
            key = group["unit_id"]
            if not isinstance(key, str) or key not in self.by_id or key in seen:
                raise CoverageError("coverage_unit_identity")
            seen.add(key)
            if not isinstance(group["rows"], list):
                raise CoverageError("coverage_rows_schema")
            if self.by_id[key].required and not group["rows"]:
                raise CoverageError("coverage_required_empty")
            for raw in group["rows"]:
                try:
                    row = ClaimExtractorRow.model_validate(raw).model_dump()
                except ValueError as exc:
                    raise CoverageError("coverage_row_schema") from exc
                if row["anchor_block_id"] is None:
                    raise CoverageError("coverage_missing_block")
                rows.append(row)
                assignments.append(key)
        if not rows or seen != set(self.by_id):
            raise CoverageError("coverage_incomplete")
        self.validate_bindings(rows, assignments, allow_unresolved=True)
        return rows, assignments

    def _intersects(self, u, span):
        a, b = span
        return a < u.end and u.start < b and bool(self.index.draft[max(a, u.start):min(b, u.end)].strip())

    def _required_span(self, u, span):
        a, b = span
        # Full statement; context within the same block and at most two other
        # statements. Wide whole-fence quotations cannot discharge this slot.
        block = self.index.labels[u.block_id]
        return (block.start <= a <= u.start < u.end <= b <= block.end
                and "```" not in self.index.draft[a:b] and b - a <= max(300, u.end-u.start)
                and sum(v.kind == "statement" and self._intersects(v, span) for v in self.units
                        if v.block_id == u.block_id) <= 3
                and sum(v.required and self._intersects(v, span)
                        and self.index.draft[v.start:v.end] == self.index.draft[u.start:u.end]
                        for v in self.units if v.block_id == u.block_id) == 1)

    def validate_bindings(self, rows, assignments, *, allow_unresolved=False):
        if len(rows) != len(assignments) or any(k not in self.by_id for k in assignments):
            raise CoverageError("coverage_row_mapping")
        satisfied = set()
        for row, key in zip(rows, assignments):
            u = self.by_id[key]
            matches = bind_anchor_occurrences(self.index.draft, row["anchor_quote"])
            valid, spans = self.index.resolve(row)
            bound = valid in (ANCHOR_BOUND, ANCHOR_BOUND_MULTIPLE)
            if bound:
                if row.get("anchor_block_id") not in self.index.labels:
                    raise CoverageError("coverage_missing_bound_block")
                if not spans or not all(self._intersects(u, s) for s in spans):
                    raise CoverageError("coverage_wrong_unit_binding")
            elif not allow_unresolved:
                raise CoverageError("coverage_unresolved_binding")
            elif matches and not any(self._intersects(u, s) for s in matches):
                raise CoverageError("coverage_wrong_unit_candidate")
            elif not bound:
                # An independently resolved referent in another unit is a
                # structural mismatch, not an invitation to correct its label.
                independent, independent_spans = self.index.resolve({**row, "anchor_block_id": None})
                if independent in (ANCHOR_BOUND, ANCHOR_BOUND_MULTIPLE) and not all(
                        self._intersects(u, s) for s in independent_spans):
                    raise CoverageError("coverage_wrong_independent_context")
            # A known, wrong block is not an anchor-recovery opportunity.
            declared = self.index.labels.get(row.get("anchor_block_id"))
            if declared and declared.label != u.block_id:
                if not any(self.index.origin(*s) == declared and self._intersects(u, s) for s in matches):
                    raise CoverageError("coverage_wrong_block")
            if u.required and row["claim_type"] == "code" and _assignment_witness(row["claim_text"], u):
                choices = spans if bound else matches
                if choices and any(self._required_span(u, s) for s in choices):
                    satisfied.add(key)
        if any(u.required and u.id not in satisfied for u in self.units):
            raise CoverageError("coverage_required_assignment")
        return {"contract": VERSION, "directory_sha256": self.sha256, "unit_count": len(self.units),
                "required_count": sum(u.required for u in self.units), "row_unit_ids": list(assignments),
                "structural_status": "pending_anchors" if allow_unresolved else "passed"}


def _assignment_witness(text, unit):
    """Conservative explicit syntax witness, NOT natural-language entailment.

    Reject neighboring-statement substitutions even with a contextual quote.
    A bounded list literal, target identifier and assignment wording are needed.
    """
    if len(text) > 2000 or not re.search(rf"(?<!\w){re.escape(unit.target)}(?!\w)", text):
        return False
    # Find balanced bracket literals, including nested arrays. Parsing only.
    values = []
    for m in re.finditer(r"[\[(]", text):
        start = m.start()
        stack = []
        for i in range(start, min(len(text), start + 1000)):
            c = text[i]
            if c in "[(":
                stack.append(c)
            elif c in "])":
                if not stack or (stack.pop(), c) not in {("[", "]"), ("(", ")")}:
                    break
                if not stack:
                    try:
                        v = _numeric(ast.parse(text[start:i+1], mode="eval").body)
                        if isinstance(v, tuple):
                            values.append((v, start, i+1))
                    except (ValueError, SyntaxError, RecursionError):
                        pass
                    break
    target = rf"(?<!\w){re.escape(unit.target)}(?!\w)"
    verb = r"(?:assign\w*|initializ\w*|initialis\w*|set\w*|defin\w*|stor\w*|bind\w*)"
    def relates(start, end):
        # Match explicit target/literal relations, not a variable mentioned in
        # a separate fitting/printing operation. Remove code formatting only.
        before = text[:start].replace("`", "")[-240:]
        after = text[end:].replace("`", "")[:120]
        if re.search(r"\b(?:not|never|without|instead)\b", before, re.I):
            return False
        prefix = r"(?:(?:the|a|an)\s+)?(?:literal\s+)?(?:NumPy\s+)?(?:(?:array|list|vector|values?|tuple)\s*(?:of|containing|with values|with)?\s*)?(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*\(\s*)?"
        target_before = re.search(rf"{target}\s*(?:=|(?:is|was|gets)\s+{verb}\b(?:\s+(?:to|with|as))?|contains\b|holds\b)\s*{prefix}$", before, re.I)
        verb_before = re.search(rf"\b{verb}\s+(?:the variable\s+)?{target}\s*(?:to|with|as|=)\s*{prefix}$", before, re.I)
        literal_before = (re.search(rf"\b{verb}\b\s+{prefix}$", before, re.I)
                          and re.match(rf"\s*\)?\s*(?:to|as|in|into)\s+(?:the variable\s+)?{target}", after, re.I))
        return bool(target_before or verb_before or literal_before)
    return all(any(w == v and relates(a, b) for w, a, b in values)
               for v in unit.literals if isinstance(v, tuple))
