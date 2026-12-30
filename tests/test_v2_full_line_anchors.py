"""Incident-derived shape, synthetic source; no credentials or paid requests."""
import copy

import pytest

from agent import anchor_recovery, claim_inventory as ci
from scripts.rebind_saved_call_a import rebind_saved


def row(quote="    x = f(32, 64)", text="The first loop assigns x using f(32, 64)."):
    return {"claim_text": text, "anchor_quote": quote, "claim_type": "code",
            "section": "code_snippets", "material": False, "specificity": "substantive"}


def fenced(code, language="python"):
    return f"```{language}\n{code}\n```\n"


SHALLOW = "for i in range(5):\n    x = f(32, 64)\n    y = f(32, 1)\n    loss = loss_fn(x, y)"
DEEP = "for i in range(5):\n    for j in range(10):\n        x = f(32, 64)\n        y = f(32, 1)\n        loss = loss_fn(x, y)"


def inventory(draft, rows, schema_version=2):
    return ci.build_claim_inventory(run_id="fixture", iteration=2,
                                    draft_markdown=draft, raw_claims=rows,
                                    schema_version=schema_version)


@pytest.mark.parametrize("deep_first", [True, False])
def test_full_line_indent_disambiguation_is_not_first_match(deep_first):
    draft = "## Code\n" + (fenced(DEEP) + fenced(SHALLOW) if deep_first else fenced(SHALLOW) + fenced(DEEP))
    rows = [row("    x = f(32, 64)"), row("    y = f(32, 1)", "The first loop assigns y."),
            row("    loss = loss_fn(x, y)", "The first loop assigns loss.")]
    inv = inventory(draft, rows)
    assert not ci.inventory_critical_failures(inv)
    for claim in inv["claims"]:
        quote = claim["anchor_quote"]
        assert len(ci.bind_anchor_occurrences(draft, quote)) == 2
        expected = draft.index("\n" + quote) + 1
        assert claim["occurrences"] == [{"start": expected, "end": expected + len(quote),
                                          "quote": quote, "sha256": ci.sha256_utf8(quote),
                                          "section": "code_snippets"}]
        assert claim["claim_id"] == ci.compute_claim_id(claim["claim_text"])
    assert anchor_recovery.unresolved_rows(draft, rows) == []
    assert len(ci.inventory_critical_failures(inventory(draft, rows, schema_version=1))) == 3


@pytest.mark.parametrize("extra", [
    fenced(SHALLOW),  # genuinely identical full lines
    fenced(DEEP, "text"),  # non-Python suffix
    fenced('data = """\n        x = f(32, 64)\n"""'),  # literal contents
    fenced("for i in range(5):\n        x = f(32, 64) + 1"),  # partial expression
    "        x = f(32, 64)\n",  # indented Markdown outside a fenced AST
    fenced("for i in range(5):\n        #     x = f(32, 64)"),  # comment
    fenced("for i in range(5):\n\t    x = f(32, 64)"),  # tab indentation
    fenced("for i in range(5):\n        x = f(32, 64)\n broken"),  # invalid Python
])
def test_non_authoritative_candidates_preserve_ambiguity(extra):
    draft = "## Code\n" + fenced(SHALLOW) + extra
    inv = inventory(draft, [row()])
    assert inv["claims"][0]["anchor_validity"] == ci.ANCHOR_AMBIGUOUS
    assert len(inv["claims"][0]["occurrences"]) == 2
    assert anchor_recovery.unresolved_rows(draft, [row()])


def test_unindented_or_prose_quote_not_narrowed():
    draft = "## Code\n" + fenced("x = f(32, 64)") + fenced(DEEP)
    for r in [row("x = f(32, 64)"), {**row(), "claim_type": "factual"}]:
        doc = draft if not r["anchor_quote"].startswith(" ") else "## Code\n" + fenced(SHALLOW) + fenced(DEEP)
        assert inventory(doc, [r])["claims"][0]["anchor_validity"] == ci.ANCHOR_AMBIGUOUS


def test_rebind_saved_roster_70_and_negative_identity_controls(monkeypatch):
    draft = "## Code\n" + fenced(SHALLOW) + fenced(DEEP)
    rows = [row("    x = f(32, 64)"), row("    y = f(32, 1)", "The first loop assigns y."),
            row("    loss = loss_fn(x, y)", "The first loop assigns loss.")]
    # 67 unique, exactly bound extra code lines. No test-only scope relaxation.
    for i in range(67):
        quote = f"v_{i} = {i}"
        draft += fenced(quote)
        rows.append(row(quote, f"The code assigns the literal {i} to v_{i}."))
    with monkeypatch.context() as patch:
        patch.setattr(ci, "bind_inventory_row", lambda draft, row, **kw: ci.bind_anchor_occurrences(draft, row["anchor_quote"]))
        old = inventory(draft, rows)
    assert old["counts"]["anchor_ambiguous"] == 3
    saved = {"inventory": old, "finish_reason": "stop", "raw_row_count": 70}
    after, changes = rebind_saved(saved, old, draft)
    assert len(changes) == 3
    assert after["counts"]["total"] == 70 and not ci.inventory_critical_failures(after)
    assert [c["claim_id"] for c in after["claims"]] == [c["claim_id"] for c in old["claims"]]
    assert after["claims"][3:] == old["claims"][3:]
    for key in ("claim_id", "material", "anchor_quote", "claim_text", "requires_citation"):
        assert [c[key] for c in old["claims"]] == [c[key] for c in after["claims"]]
    corrupted = copy.deepcopy(saved)
    corrupted["inventory"]["claims"][0]["occurrences"][0]["sha256"] = "forged"
    with pytest.raises(ValueError):
        rebind_saved(corrupted, old, draft)
    with pytest.raises(ValueError):
        rebind_saved(saved, old, draft + "\n")
    with pytest.raises(ValueError):
        rebind_saved({**saved, "finish_reason": "length"}, old, draft)
    with pytest.raises(ValueError):
        rebind_saved({**saved, "raw_row_count": 71}, old, draft)
