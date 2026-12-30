"""One metadata-only anchor correction reservation per run; no provider replay."""
from __future__ import annotations

import copy
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from agent.claim_inventory import bind_anchor_occurrences, bind_inventory_row, compute_claim_id, _row_anchor_validity, ANCHOR_UNRESOLVED

MAX_OUTPUT = 4096


def _connect():
    path = Path(os.environ.get("ANCHOR_JOURNAL_PATH", "outputs/anchor_requests.sqlite"))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA synchronous=FULL")
    db.execute("""CREATE TABLE IF NOT EXISTS anchor_requests (
        run_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, draft_sha TEXT NOT NULL,
        roster_sha TEXT NOT NULL, call_a_tokens INTEGER NOT NULL, call_a_cost REAL NOT NULL,
        tokens INTEGER, cost REAL, outcome TEXT NOT NULL
    )""")
    return db


def lookup(run_id):
    with closing(_connect()) as db:
        row = db.execute("SELECT * FROM anchor_requests WHERE run_id=?", (run_id,)).fetchone()
        return dict(row) if row else None


def reserve(run_id, request_id, draft_sha, roster_sha, tokens, cost):
    with closing(_connect()) as db:
        db.execute("INSERT INTO anchor_requests VALUES (?,?,?,?,?,?,NULL,NULL,'reserved')",
                   (run_id, request_id, draft_sha, roster_sha, tokens, cost))


def record(run_id, request_id, tokens, cost, outcome):
    with closing(_connect()) as db:
        changed = db.execute("""UPDATE anchor_requests SET tokens=?,cost=?,outcome=?
            WHERE run_id=? AND request_id=? AND outcome='reserved'""",
            (tokens, cost, outcome, run_id, request_id)).rowcount
        if changed != 1:
            raise ValueError("anchor_reservation_unavailable")


def unresolved_rows(draft, rows):
    result = []
    for i, row in enumerate(rows):
        quote = row["anchor_quote"]
        spans = bind_inventory_row(draft, row)
        if _row_anchor_validity(row["claim_text"], quote, spans) in ANCHOR_UNRESOLVED:
            result.append({"row_id": i, "claim_id": compute_claim_id(row["claim_text"]),
                           "claim_text": row["claim_text"], "anchor_quote": quote})
    return result


def repair(draft, rows, raw):
    """Repair only unresolved raw rows and never take the model's word for
    which repeated example it meant. An independently unique exact proposition
    in the proposed context is required. Otherwise the ambiguity remains.
    """
    unresolved = {r["row_id"]: r for r in unresolved_rows(draft, rows)}
    proposals = json.loads(raw)
    if not isinstance(proposals, list) or len(proposals) != len(unresolved):
        raise ValueError("anchor_repair_roster_mismatch")
    result = copy.deepcopy(rows)
    seen = set()
    for item in proposals:
        if not isinstance(item, dict) or set(item) != {"row_id", "claim_id", "anchor_quote"}:
            raise ValueError("anchor_repair_schema")
        i, quote = item["row_id"], item["anchor_quote"]
        if type(i) is not int or i not in unresolved or i in seen or item["claim_id"] != unresolved[i]["claim_id"]:
            raise ValueError("anchor_repair_identity")
        seen.add(i)
        original = unresolved[i]
        claim = original["claim_text"]
        if not isinstance(quote, str) or not 1 <= len(quote) <= 500:
            raise ValueError("anchor_repair_quote")
        # A model-selected extension alone isn't evidence of referent identity.
        # Need unique, literal claim text in the extension and in the draft.
        if (len(bind_anchor_occurrences(draft, quote)) != 1 or claim not in quote
                or len(bind_anchor_occurrences(draft, claim)) != 1
                or (bind_anchor_occurrences(draft, original["anchor_quote"])
                    and original["anchor_quote"] not in quote)):
            raise ValueError("anchor_repair_unresolved")
        result[i]["anchor_quote"] = quote
    if unresolved_rows(draft, result):
        raise ValueError("anchor_repair_unresolved")
    return result


def request_messages(draft, rows):
    return [
        {"role": "system", "content": "Repair only anchor location. Return strict JSON array of objects "
            "with row_id, claim_id, anchor_quote only. Exact unique verbatim context must include "
            "the exact proposition and original quote if present; never guess a repeated referent. "
            "If impossible return an empty array. No offsets or other edits."},
        {"role": "user", "content": json.dumps({"draft": draft, "unresolved": unresolved_rows(draft, rows)}, ensure_ascii=True)},
    ]
