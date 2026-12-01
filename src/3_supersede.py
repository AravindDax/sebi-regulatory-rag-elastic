"""
STEP 3: Find superseded circulars and flag them in the Elastic index.

Why: an outdated rule presented as current is the most dangerous error a
compliance tool can make. Newer circulars often say things like
    "the provisions of the circular ref. no. HO/38/... dated December 10, 2025
     ... shall stand superseded"
This script reads every circular, finds those sentences, works out WHICH
circular in your data is being superseded, and flags it in the index so the
answer step (5_ask.py) leaves it out.

Two kinds:
  FULL     - the whole earlier circular is replaced   -> excluded from answers
  PARTIAL  - only a paragraph/clause is replaced      -> kept, but the LLM is
             told "parts of this circular were later modified by ..."

Run from the project folder - two steps, with YOU checking in between:
    1. python src/3_supersede.py
         Finds supersessions and saves them to data/supersessions.json.
         Changes nothing in Elastic.
    2. Open data/supersessions.json and review it:
         - fix "type" if needed ("full" or "partial")
         - delete any entry that is wrong
    3. python src/3_supersede.py --apply
         Applies YOUR REVIEWED FILE to Elastic (it does not re-detect).

Re-run with --apply every time you rebuild the index (step 2), because a
rebuild starts from a clean index.
"""

# ============================================================================
# IMPORTS
# ============================================================================
import json
import re
import sys
from pathlib import Path

from elasticsearch import Elasticsearch


# ============================================================================
# SETTINGS
# ============================================================================
from config import ES_URL, ES_API_KEY, INDEX_NAME   # settings come from your .env file

CIRCULARS_FILE = Path("data/circulars.json")       # output of stage 1 (has full text)
REPORT_FILE = Path("data/supersessions.json")      # what was found - for you to review

# Words that signal one circular replacing another
TRIGGER = re.compile(r"supersed|supersession|rescind", re.IGNORECASE)

# If the clause names a paragraph/clause/annexure, only PART of the circular is replaced
PARTIAL_HINT = re.compile(
    r"\b(para(graph)?s?|clauses?|sub-?para(graph)?s?|points?|annexures?|chapters?|sections?)\s*[\d(A-Z]",
    re.IGNORECASE)


# ============================================================================
# HELPERS
# ============================================================================
def norm(s):
    """
    Circular numbers are written inconsistently, e.g.
        HO/38/30/12(1)2025-MIRSD-SEC-FATF   vs   HO/38/30/12(1)2025-MIRSD SEC FATF
    Keep only letters and digits so both become HO38301212025MIRSDSECFATF.
    """
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def clause_around(text, start, end):
    """
    Return the clause containing a trigger word: cut at the nearest ';' or
    paragraph number ("8.4. ") before and after, within a sensible window.
    """
    left = text[max(0, start - 600):start]
    right = text[end:end + 400]
    boundary = re.compile(r";|\n\n|\s\d+(\.\d+)*\.\s")
    cuts = [m.end() for m in boundary.finditer(left)]
    left = left[cuts[-1]:] if cuts else left
    m = boundary.search(right)
    right = right[:m.start()] if m else right
    return (left + text[start:end] + right).strip()


def find_supersessions(circulars):
    """
    For every circular, look at each 'superseded' clause and check which
    OTHER circulars in your data are named inside that clause.
    (Matching known numbers is more reliable than trying to parse every
     possible way SEBI writes a circular number.)
    """
    known = {}
    for c in circulars:
        n = norm(c.get("circular_number"))
        if len(n) >= 10:                       # skip missing/too-short numbers
            known[n] = c
            if n.startswith("SEBI"):           # also match without the "SEBI/" prefix
                known[n[4:]] = c

    found = []
    for newer in circulars:
        text = newer.get("text") or ""
        for m in TRIGGER.finditer(text):
            clause = clause_around(text, m.start(), m.end())
            clause_n = norm(clause)
            for num_n, older in known.items():
                if older["id"] == newer["id"] or num_n not in clause_n:
                    continue
                # The superseding circular must be the newer one
                if (older.get("date") or "") > (newer.get("date") or ""):
                    continue
                # Is a specific paragraph named BEFORE the circular number? -> partial
                pos = clause.upper().find(older["circular_number"].upper()[:12])
                before = clause[:pos] if pos > 0 else clause
                kind = "partial" if PARTIAL_HINT.search(before) else "full"
                found.append({
                    "superseded_id": older["id"],
                    "superseded_number": older["circular_number"],
                    "superseded_date": older.get("date"),
                    "superseded_title": " ".join((older.get("title") or "").split()),
                    "by_id": newer["id"],
                    "by_number": newer["circular_number"],
                    "by_date": newer.get("date"),
                    "type": kind,
                    "evidence": " ".join(clause.split())[:500],
                })

    # Remove duplicates (same pair found via several trigger words); 'full' wins
    best = {}
    for f in found:
        key = (f["superseded_id"], f["by_id"])
        if key not in best or (f["type"] == "full" and best[key]["type"] == "partial"):
            best[key] = f
    return sorted(best.values(), key=lambda f: (f["type"], f["superseded_date"] or ""))


def apply_flags(es, findings):
    """Write the flags onto every chunk of each superseded circular."""
    # Add the new fields to the index mapping (safe to run repeatedly)
    es.indices.put_mapping(index=INDEX_NAME, properties={
        "superseded": {"type": "boolean"},
        "superseded_by": {"type": "keyword"},
        "partially_superseded_by": {"type": "keyword"},
    })

    full = {}
    partial = {}
    for f in findings:
        by = f"{f['by_number']} dated {f['by_date']}"
        (full if f["type"] == "full" else partial).setdefault(f["superseded_id"], []).append(by)

    for cid, by_list in full.items():
        r = es.update_by_query(
            index=INDEX_NAME, refresh=True, conflicts="proceed",
            query={"term": {"circular_id": cid}},
            script={"source": "ctx._source.superseded = true; ctx._source.superseded_by = params.by",
                    "params": {"by": by_list}},
        )
        print(f"  FULL     {cid}: flagged {r['updated']} chunks")

    for cid, by_list in partial.items():
        if cid in full:
            continue
        r = es.update_by_query(
            index=INDEX_NAME, refresh=True, conflicts="proceed",
            query={"term": {"circular_id": cid}},
            script={"source": "ctx._source.partially_superseded_by = params.by",
                    "params": {"by": by_list}},
        )
        print(f"  PARTIAL  {cid}: flagged {r['updated']} chunks")


# ============================================================================
# MAIN
# ============================================================================
def main():
    # --- APPLY: use the reviewed file exactly as it is (human decision wins)
    if "--apply" in sys.argv:
        if not REPORT_FILE.exists():
            sys.exit(f"{REPORT_FILE} not found - run without --apply first to create it.")
        findings = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
        print(f"Applying {len(findings)} reviewed supersession links from {REPORT_FILE}:")
        for f in findings:
            print(f"  [{f['type'].upper():7}] {f['superseded_id']} superseded by {f['by_id']}")
        es = Elasticsearch(ES_URL, api_key=ES_API_KEY, request_timeout=600)
        print("\nWriting flags to Elastic...")
        apply_flags(es, findings)
        print("Done. 5_ask.py will now leave out fully superseded circulars.")
        return

    # --- REVIEW: detect and save for checking. Don't overwrite a file you've reviewed.
    if REPORT_FILE.exists() and "--redetect" not in sys.argv:
        sys.exit(f"{REPORT_FILE} already exists (maybe with your edits).\n"
                 "Run with --apply to use it, or --redetect to overwrite it with a fresh detection.")
    circulars = json.loads(CIRCULARS_FILE.read_text(encoding="utf-8"))
    findings = find_supersessions(circulars)

    print(f"Checked {len(circulars)} circulars. Found {len(findings)} supersession links:\n")
    for f in findings:
        print(f"[{f['type'].upper():7}] {f['superseded_id']} ({f['superseded_date']}) "
              f"{f['superseded_title'][:60]}")
        print(f"          superseded by {f['by_id']} ({f['by_date']})")
        print(f"          evidence: \"{f['evidence'][:220]}...\"\n")

    REPORT_FILE.write_text(json.dumps(findings, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Report saved to {REPORT_FILE.resolve()}")
    print("\nNothing changed in Elastic. Review/edit that file, then run with --apply.")


if __name__ == "__main__":
    main()
