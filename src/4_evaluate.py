"""
STEP 4: Measure search quality - baseline vs improved search.

Compares 7 search setups on the same answer key (eval_questions.json):

  BASELINE (v1)
    keyword            BM25 word matching
    semantic           ELSER meaning-based search
    hybrid             keyword + semantic merged with RRF, equal weights

  IMPROVED (v2)
    keyword+recent     keyword, with newer circulars boosted
    semantic+recent    semantic, with newer circulars boosted
    hybrid_w           hybrid, semantic counts 2x keyword (weighted RRF)
    hybrid_w+recent    weighted hybrid AND newer circulars boosted

Run from the project folder:
    python src/4_evaluate.py

METRICS (per CIRCULAR, not per chunk)
    Hit@1  - % of questions where the right circular is ranked #1
    Hit@3  - % where it's in the top 3
    Hit@5  - % where it's in the top 5
    MRR    - 1 if right circular is #1, 0.5 if #2, 0.33 if #3 ... averaged
"""

# ============================================================================
# IMPORTS
# ============================================================================
import csv
import json
from pathlib import Path

from elasticsearch import Elasticsearch


# ============================================================================
# SETTINGS
# ============================================================================
from config import ES_URL, ES_API_KEY, INDEX_NAME   # settings come from your .env file

QUESTIONS_FILE = Path("eval/eval_questions.json")
RESULTS_FILE = Path("eval/results/search_eval_results.csv")

FETCH_CHUNKS = 30          # chunks fetched per search (collapsed to circulars)
TOP_K = [1, 3, 5]

# --- Fix 2: weighted hybrid. Semantic was much stronger in v1, so it counts more.
KEYWORD_WEIGHT = 1.0
SEMANTIC_WEIGHT = 2.0

# --- Fix 1: recency boost settings
#   Each chunk's score is multiplied by a factor between 1.0 and 1 + RECENCY_STRENGTH.
#   Brand-new circular       -> x1.5
#   ~6 months old (scale)    -> about x1.25
#   ~1 year+ old             -> close to x1.0 (no boost)
#   It's a TIE-BREAKER: it nudges newer circulars up, it can't make an
#   irrelevant new circular beat a clearly relevant old one.
RECENCY_SCALE = "180d"
RECENCY_STRENGTH = 0.5
# Recency is measured from the NEWEST circular's date (set in main), not today,
# so results stay the same whenever you re-run.
RECENCY_ORIGIN = "now"


# ============================================================================
# BUILDING BLOCKS
# ============================================================================
def keyword_q(q):
    """Plain BM25 keyword query (title counts double)."""
    return {"multi_match": {"query": q, "fields": ["title^2", "content"]}}


def semantic_q(q):
    """ELSER semantic query."""
    return {"semantic": {"field": "content_semantic", "query": q}}


def with_recency(query):
    """
    Wrap any query in a function_score that multiplies its score by a
    recency factor:  factor = 1 + RECENCY_STRENGTH * gauss(date)
      - gauss(date) is 1.0 for today's date and fades towards 0 for older dates
      - the extra {"weight": 1} function adds the constant 1, so the factor
        never drops below 1 (old circulars are never punished, just not boosted)
    """
    return {
        "function_score": {
            "query": query,
            "functions": [
                {"gauss": {"date": {"origin": RECENCY_ORIGIN, "scale": RECENCY_SCALE, "decay": 0.5}},
                 "weight": RECENCY_STRENGTH},
                {"weight": 1},
            ],
            "score_mode": "sum",        # factor = recency part + 1
            "boost_mode": "multiply",   # final score = original score x factor
        }
    }


def standard(query):
    """Wrap a query as a 'standard' retriever (needed inside RRF)."""
    return {"standard": {"query": query}}


def rrf(kw_query, sem_query, weighted=False):
    """
    Merge keyword + semantic results with RRF.
    weighted=False -> v1 style, both lists count equally
    weighted=True  -> v2 style, each list gets its own weight (Elastic 9.2+)
    """
    if weighted:
        retrievers = [
            {"retriever": standard(kw_query), "weight": KEYWORD_WEIGHT},
            {"retriever": standard(sem_query), "weight": SEMANTIC_WEIGHT},
        ]
    else:
        retrievers = [standard(kw_query), standard(sem_query)]
    return {"retriever": {"rrf": {"retrievers": retrievers, "rank_window_size": 50}}}


# ============================================================================
# THE 7 SEARCH SETUPS
# Each returns the keyword arguments for es.search()
# ============================================================================
METHODS = {
    # --- baseline (v1)
    "keyword":         lambda q: {"query": keyword_q(q)},
    "semantic":        lambda q: {"query": semantic_q(q)},
    "hybrid":          lambda q: rrf(keyword_q(q), semantic_q(q)),
    # --- improved (v2)
    "keyword+recent":  lambda q: {"query": with_recency(keyword_q(q))},
    "semantic+recent": lambda q: {"query": with_recency(semantic_q(q))},
    "hybrid_w":        lambda q: rrf(keyword_q(q), semantic_q(q), weighted=True),
    "hybrid_w+recent": lambda q: rrf(with_recency(keyword_q(q)),
                                     with_recency(semantic_q(q)), weighted=True),
}


def ranked_circulars(es, method, question):
    """
    Run one search; return DISTINCT circulars in ranked order as
    a list of (circular_id, title, date).  Chunks [A, A, B, A, C] -> [A, B, C]
    """
    resp = es.search(index=INDEX_NAME, size=FETCH_CHUNKS,
                     source=["circular_id", "title", "date"],
                     **METHODS[method](question))
    seen, out = set(), []
    for hit in resp["hits"]["hits"]:
        s = hit["_source"]
        if s["circular_id"] not in seen:
            seen.add(s["circular_id"])
            out.append((s["circular_id"], s.get("title", ""), s.get("date", "")))
    return out


# ============================================================================
# SCORING
# ============================================================================
def first_correct_rank(ranked_ids, expected):
    """Position (1, 2, 3...) of the first correct circular, or None."""
    for pos, cid in enumerate(ranked_ids, 1):
        if cid in expected:
            return pos
    return None


def summarise(ranks):
    """List of ranks (None = not found) -> Hit@k and MRR."""
    n = len(ranks)
    out = {f"Hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in TOP_K}
    out["MRR"] = sum((1 / r) if r else 0 for r in ranks) / n
    return out


def print_table(title, rows):
    metrics = [f"Hit@{k}" for k in TOP_K] + ["MRR"]
    print(f"\n{title}")
    print(f"{'Method':<17}" + "".join(f"{m:>8}" for m in metrics))
    print("-" * (17 + 8 * len(metrics)))
    for method, vals in rows.items():
        if vals is None:
            print(f"{method:<17}   (failed - see error above)")
            continue
        cells = "".join(f"{vals[m]*100:>7.0f}%" if m != "MRR" else f"{vals[m]:>8.2f}"
                        for m in metrics)
        print(f"{method:<17}{cells}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    global RECENCY_ORIGIN
    es = Elasticsearch(ES_URL, api_key=ES_API_KEY, request_timeout=120)
    print(f"Elasticsearch {es.info()['version']['number']}")
    r = es.search(index=INDEX_NAME, size=0,
                  aggs={"newest": {"max": {"field": "date", "format": "yyyy-MM-dd"}}})
    RECENCY_ORIGIN = r["aggregations"]["newest"]["value_as_string"]
    print(f"Recency measured from newest circular: {RECENCY_ORIGIN}")
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    print(f"Evaluating {len(questions)} questions x {len(METHODS)} setups...\n")

    ranks = {m: [] for m in METHODS}
    failed = set()          # setups that error out (e.g. weighted RRF on old Elastic)
    csv_rows = []

    for q in questions:
        row = {"qid": q["qid"], "type": q["type"], "question": q["question"],
               "expected": "|".join(q["expected_circular_ids"])}
        for method in METHODS:
            if method in failed:
                ranks[method].append(None)
                continue
            try:
                ranked = ranked_circulars(es, method, q["question"])
            except Exception as e:
                # Don't stop the whole run - report once and skip this setup
                print(f"\n!! '{method}' failed: {str(e)[:200]}\n   Skipping it.\n")
                failed.add(method)
                ranks[method].append(None)
                continue
            r = first_correct_rank([c[0] for c in ranked], q["expected_circular_ids"])
            ranks[method].append(r)
            row[f"{method}_rank"] = r if r else "miss"
            # What came #1? (tells us WHICH circular beat the right one)
            if ranked:
                row[f"{method}_top1"] = f"{ranked[0][0]} [{ranked[0][2]}] {ranked[0][1][:60]}"
        csv_rows.append(row)
        # Progress line: rank of the right circular for each setup
        short = {"keyword": "kw", "semantic": "sem", "hybrid": "hyb",
                 "keyword+recent": "kw+r", "semantic+recent": "sem+r",
                 "hybrid_w": "hyb_w", "hybrid_w+recent": "hyb_w+r"}
        print(f"{q['qid']} " + "  ".join(f"{short[m]}={row.get(f'{m}_rank', '-')}" for m in METHODS))

    # --- Overall comparison
    results = {m: (None if m in failed else summarise(ranks[m])) for m in METHODS}
    print_table("OVERALL (all 45 questions)", results)

    # --- By question type
    for qtype in ["exact", "everyday", "detail"]:
        idx = [i for i, q in enumerate(questions) if q["type"] == qtype]
        print_table(f"{qtype.upper()} questions ({len(idx)})",
                    {m: (None if m in failed else summarise([ranks[m][i] for i in idx]))
                     for m in METHODS})

    # --- Misses, with what beat the right answer
    print("\nMISSES (right circular not #1) and what came #1 instead:")
    for method in METHODS:
        if method in failed:
            continue
        misses = [(q, r, row) for q, r, row in zip(questions, ranks[method], csv_rows) if r != 1]
        print(f"\n  {method}: {len(misses)} misses")
        for q, r, row in misses:
            print(f"    {q['qid']} (rank {r or 'miss'})  #1 was: {row.get(f'{method}_top1', '?')}")

    # --- Save everything
    fields = sorted({k for row in csv_rows for k in row},
                    key=lambda k: (k not in ("qid", "type", "question", "expected"), k))
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nDetailed results saved to {RESULTS_FILE.resolve()}")


if __name__ == "__main__":
    main()
