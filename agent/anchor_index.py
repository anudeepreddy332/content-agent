"""Draft-bound Markdown source locations, not semantic evidence.

Only Python issues labels, determines offsets, verifies lexical scopes, and
resolves occurrences. A model label is a selector, never proof of identity.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass

from markdown_it import MarkdownIt

from agent.cswp.source import Source

VERSION = "document-anchor-v1"
PROMPT = """
ANCHOR INDEX OVERRIDE (V2): Each row also contains anchor_block_id, copied
exactly from the supplied server-issued block directory. Do not invent IDs or
offsets. Use an exact quote beginning inside that block (contiguous adjacent blocks are allowed
only for genuinely verbatim multi-block quotations), with independently identifying
context where needed. For repeated propositions in different blocks emit
separate rows (same proposition and respective block/section). A repeated
substring is not sufficient to identify an example: describe the actual named
function or explicit example context. The section field is optional (null for
other headings or no heading); never invent a section. Do not paraphrase the
quotation or omit claims. Block labels locate source text, not evidence.
"""
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_ORDINAL = re.compile(r"^The (" + "|".join(_ORDINALS) + r") code example\b", re.I)
_FUNCTION = re.compile(r"^The ([A-Za-z_]\w*) function\b")
_LEAVES = {"heading_open", "paragraph_open", "fence", "code_block", "html_block",
           "hr", "tr_open"}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Block:
    label: str
    start: int
    end: int
    kind: str
    level: int
    sha256: str
    first_line: int
    last_line: int


class DocumentIndex:
    def __init__(self, draft):
        if not isinstance(draft, str) or len(draft.encode("utf-8")) > 100_000:
            raise ValueError("anchor_document_limit")
        self.draft = draft
        self.sha256 = _sha(draft)
        self.source = Source(draft.encode("utf-8"))
        tokens = MarkdownIt("commonmark").enable("table").parse(draft)
        # Leaf tokens retain nested list/blockquote locations. A source gap
        # (e.g. reference definitions) is indexed, never normalized away.
        maps = sorted(set((t.map[0], t.map[1], t.type, t.level) for t in tokens
                          if t.map and t.type in _LEAVES and t.map[0] < t.map[1]))
        blocks = []
        cursor = 0

        def add(start, end, kind, level):
            if start >= end or not draft[start:end].strip():
                return
            span = self.source.span(start, end)
            content_sha = _sha(draft[start:end])
            identity = _sha(json.dumps([VERSION, self.sha256, start, end, kind, content_sha]))
            label = f"b{len(blocks)+1}-{identity[:12]}"
            blocks.append(Block(label, start, end, kind, level, content_sha,
                                span["start_line"], span["end_line"]))

        for first, last, kind, level in maps:
            if not 0 <= first < last < len(self.source.starts):
                raise ValueError("anchor_parser_source_map")
            start, end = self.source.starts[first], self.source.starts[last]
            if start < cursor:
                # Never pick one of overlapping parser maps arbitrarily.
                raise ValueError("anchor_parser_overlap")
            add(cursor, start, "source_gap", 0)
            add(start, end, kind, level)
            cursor = end
        add(cursor, len(draft), "source_gap", 0)
        self.blocks = tuple(blocks)
        self.labels = {b.label: b for b in blocks}
        # Existing bounded proof parser supplies only exact top-level Python
        # fences. Nested and unsupported-language fences are still indexed,
        # but cannot authorize an ordinal or lexical Python scope.
        from agent.evidence_v2 import _blocks
        self.python = {}
        for start, end, nodes, offsets in _blocks(draft):
            block = self.containing(start, end)
            if block and block.kind == "fence":
                self.python[block.label] = (nodes, offsets)
        from agent.claim_inventory import _draft_section_spans
        self.sections = _draft_section_spans(draft)

    def containing(self, start, end):
        return next((b for b in self.blocks if b.start <= start < end <= b.end), None)

    def covering(self, start, end):
        blocks = [b for b in self.blocks if b.start < end and start < b.end]
        if not blocks or not (blocks[0].start <= start < blocks[0].end
                              and blocks[-1].start < end <= blocks[-1].end):
            return []
        if any(self.draft[a.end:b.start].strip() for a, b in zip(blocks, blocks[1:])):
            return []
        return blocks

    def origin(self, start, end):
        blocks = self.covering(start, end)
        return blocks[0] if blocks else None

    def section(self, start, end):
        from agent.claim_inventory import _section_at
        return _section_at(self.sections, start, end)

    def directory(self):
        return [{"id": b.label, "lines": [b.first_line, b.last_line], "kind": b.kind}
                for b in self.blocks]

    def user_message(self, original):
        return original + "\n\nServer-issued draft block directory (1-based inclusive lines):\n" + json.dumps(
            self.directory(), separators=(",", ":"))

    def occurrence(self, start, end):
        blocks = self.covering(start, end)
        if not blocks:
            raise ValueError("anchor_unmapped_span")
        block = blocks[0]
        span = self.source.span(start, end)
        quote = self.draft[start:end]
        return {"start": start, "end": end, "quote": quote, "sha256": _sha(quote),
                "section": self.section(start, end),
                "block_id": block.label, "block_sha256": block.sha256,
                "covered_blocks": [{"id": b.label, "sha256": b.sha256} for b in blocks],
                "byte_start": span["source_byte_start"], "byte_end": span["source_byte_end"]}

    def _functions(self, block, start, end):
        nodes, offsets = self.python.get(block.label, ([], []))
        scopes = []
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                left = offsets[node.lineno - 1] + node.col_offset
                right = offsets[node.end_lineno - 1] + node.end_col_offset
                if left <= start and end <= right:
                    scopes.append((left, right, node.name))
        # Innermost function only; same-name nested functions don't identify
        # an occurrence across multiple scopes.
        return min(scopes, key=lambda x: x[1]-x[0])[2] if scopes else None

    def _whole_statement(self, block, start, end):
        nodes, offsets = self.python.get(block.label, ([], []))
        for node in nodes:
            if not isinstance(node, ast.stmt) or node.lineno != node.end_lineno:
                continue
            a = offsets[node.lineno - 1] + node.col_offset
            b = offsets[node.end_lineno - 1] + node.end_col_offset
            line_start = self.draft.rfind("\n", 0, a) + 1
            if line_start <= start <= a and b == end and not self.draft[start:a].strip():
                return True
        return False

    def _ordinal_target(self, number):
        # A real explicit numbered heading outranks physical order. Do not
        # infer which of several nested fences is "the" labelled example.
        labelled = {}
        heading_counts = {}
        current = None
        found_label = False
        for b in self.blocks:
            if b.kind == "heading_open":
                heading = self.draft[b.start:b.end].strip().lstrip("#").strip()
                match = re.match(r"(?:code\s+)?example\s+#?(\d+)\b", heading, re.I)
                spelled = re.match(r"(" + "|".join(_ORDINALS) + r")\s+(?:code\s+)?example\b", heading, re.I)
                current = (int(match.group(1)) if match else
                           _ORDINALS[spelled.group(1).lower()] if spelled else None)
                found_label |= current is not None
                if current is not None:
                    heading_counts[current] = heading_counts.get(current, 0) + 1
            elif b.kind in {"fence", "code_block"} and current is not None:
                labelled.setdefault(current, []).append(b)
        if found_label:
            matches = labelled.get(number, [])
            return matches[0] if heading_counts.get(number) == 1 and len(matches) == 1 and matches[0].label in self.python else None
        group = self._ordinal_group()
        return group[number-1] if group and number <= len(group) else None

    def _ordinal_group(self):
        # Only a single homogeneous, contiguous run of top-level, parsed
        # Python fences is ordinal-addressable. Exclude interleaved prose,
        # nested fences, other languages, labelled groups, and mixed sections.
        # Thus the order of arbitrary Markdown fences is NEVER enough.
        fences = [b for b in self.blocks if b.kind in {"fence", "code_block"}]
        if len(fences) < 2 or any(b.level or b.label not in self.python for b in fences):
            return []
        positions = [self.blocks.index(b) for b in fences]
        if positions != list(range(positions[0], positions[-1]+1)):
            return []
        if len({self.section(b.start, b.end) for b in fences}) != 1:
            return []
        surrounding = fences + ([self.blocks[positions[0]-1]] if positions[0] else [])
        if any(re.search(r"(?i)\b(?:(?:example|listing|snippet)\s*(?:#?\d+|first|second|third)|"
                         r"(?:first|second|third)\s+(?:code\s+)?example)\b",
                         self.draft[b.start:b.end]) for b in surrounding):
            return []
        return fences

    def resolve(self, row):
        """Return (status, candidate/selected spans). No semantic adjudication."""
        from agent.claim_inventory import (
            ANCHOR_FAILED, ANCHOR_AMBIGUOUS, ANCHOR_CONFLICT, ANCHOR_BOUND,
            ANCHOR_BOUND_MULTIPLE, bind_anchor_occurrences, canonical_claim_text,
            bind_inventory_row,
        )
        quote, claim = row["anchor_quote"], row["claim_text"]
        spans = bind_anchor_occurrences(self.draft, quote)
        if not spans:
            return ANCHOR_FAILED, []
        label = row.get("anchor_block_id")
        declared = row.get("section")
        block = self.labels.get(label) if label is not None else None
        if label is not None and block is None:
            return ANCHOR_CONFLICT, spans
        locations = [(self.origin(a, b), a, b) for a, b in spans]
        if any(b is None for b, _, _ in locations):
            return ANCHOR_CONFLICT, spans
        # Explicit scope in a normalized claim must agree with the source
        # even if the quote is globally unique or the model supplies a label.
        ordinal = _ORDINAL.match(claim)
        function = _FUNCTION.match(claim)
        selected = spans
        authoritative = False
        if ordinal:
            number = _ORDINALS[ordinal.group(1).lower()]
            target = self._ordinal_target(number)
            if target is None:
                return ANCHOR_CONFLICT, spans
            selected = [(a, b) for loc, a, b in locations if loc == target]
            authoritative = True
        elif function:
            selected = [(a, b) for loc, a, b in locations
                        if self._functions(loc, a, b) == function.group(1)]
            authoritative = True
        elif len(spans) > 1 and row.get("claim_type") == "code":
            refined = bind_inventory_row(self.draft, row)
            if len(refined) == 1:
                selected = refined
                authoritative = True
        elif declared and self.sections:
            # A declared section is a separate, source-checked selector.
            # For prose, one match in that section can locate a cross-section
            # repetition; do not claim that other contexts entail it.
            selected = [(a, b) for a, b in spans if self.section(a, b) == declared]
            authoritative = len(selected) == 1 and all(
                loc.kind not in {"fence", "code_block"} for loc, a, b in locations if (a, b) in selected)
        if (ordinal or function) and len(spans) > 1:
            selected = [(a, b) for a, b in selected
                        if self._whole_statement(self.origin(a, b), a, b)]
        if declared and self.sections:
            selected = [(a, b) for a, b in selected if self.section(a, b) == declared]
        if not selected:
            return ANCHOR_CONFLICT, spans
        if block is not None:
            in_block = [(a, b) for a, b in selected if self.origin(a, b) == block]
            if not in_block:
                return ANCHOR_CONFLICT, spans
        else:
            in_block = selected
        literal = canonical_claim_text(claim) == canonical_claim_text(quote)
        if literal:
            selected = in_block if label is not None else selected
            return (ANCHOR_BOUND if len(selected) == 1 else ANCHOR_BOUND_MULTIPLE), selected
        # A label alone cannot select from ambiguous copies. A unique quote
        # or an independently established scope/section must identify it.
        if len(selected) == 1 and (len(spans) == 1 or authoritative):
            if in_block == selected:
                return ANCHOR_BOUND, selected
            return ANCHOR_CONFLICT, spans
        return ANCHOR_AMBIGUOUS, spans
