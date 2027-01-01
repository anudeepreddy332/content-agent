"""Explicit production V2 wire fixtures. No implicit legacy acceptance."""
from agent.anchor_index import DocumentIndex
from agent.extraction_coverage import CoverageDirectory, VERSION, compact
from agent.claim_inventory import bind_anchor_occurrences


def grouped(draft, rows):
    directory = CoverageDirectory(DocumentIndex(draft))
    groups = {}
    for raw in rows:
        row = dict(raw)
        spans = bind_anchor_occurrences(draft, row["anchor_quote"])
        if not spans:
            raise ValueError("fixture quote not found")
        declared = row.get("anchor_block_id")
        selected = [s for s in spans if directory.index.origin(*s).label == declared] or spans
        a, b = selected[0]
        block = directory.index.origin(a, b)
        if not declared:
            row["anchor_block_id"] = block.label
        unit = max((u for u in directory.units if directory._intersects(u, (a, b))),
                   key=lambda u: min(u.end, b)-max(u.start, a))
        groups.setdefault(unit.id, []).append(row)
    for u in directory.units:
        groups.setdefault(u.id, [])
    return compact({"contract": VERSION, "groups": [{"unit_id": k, "rows": v} for k, v in groups.items()]})
