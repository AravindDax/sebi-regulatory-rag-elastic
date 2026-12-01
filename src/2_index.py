"""
STEP 2: Load SEBI circular chunks into Elasticsearch and compare search methods.

Before running this: Elastic is running (see README) and .env is filled in.
Rebuilding deletes the index, so run step 3 (--apply) again afterwards.

Run from the project folder:  python src/2_index.py

WHAT THIS SCRIPT DOES
    1. Connect to Elastic and check it's alive
    2. Create the index (the "table") with the right field types
    3. Warm up the ELSER embedding model (first use downloads it)
    4. Load data/chunks.jsonl into the index (embeddings computed automatically)
    5. Run the same question 3 ways: keyword, semantic, hybrid - and compare
"""

# ============================================================================
# IMPORTS
# ============================================================================
import json
import time
from pathlib import Path

from elasticsearch import Elasticsearch, helpers  # official Elastic Python client


# ============================================================================
# SETTINGS - edit these
# ============================================================================
from config import ES_URL, ES_API_KEY, INDEX_NAME   # settings come from your .env file

CHUNKS_FILE = Path("data/chunks.jsonl")   # output of stage 1

# Built-in ELSER model endpoint that runs inside your local Elastic.
# ELSER = Elastic's own English model that turns text into "sparse vectors"
# (weighted lists of related words), which powers semantic search.
INFERENCE_ID = ".elser-2-elasticsearch"

# True = delete and rebuild the index every run (handy while learning)
RECREATE_INDEX = True


# ============================================================================
# STEP 1: CONNECT
# ============================================================================
def connect():
    """Create the client and print cluster version + license type."""
    # request_timeout is long because ELSER runs on your CPU and can be slow
    es = Elasticsearch(ES_URL, api_key=ES_API_KEY, request_timeout=300)

    info = es.info()                                  # basic cluster info
    lic = es.license.get()["license"]                 # which license is active
    print(f"Connected to Elasticsearch {info['version']['number']}")
    print(f"License: {lic['type']}  (status: {lic['status']})")
    if lic["type"] == "basic":
        print("WARNING: Basic license - ELSER semantic search needs the trial license.")
    return es


# ============================================================================
# STEP 2: CREATE THE INDEX
# ============================================================================
# The "mapping" tells Elastic what type each field is - like a table schema.
MAPPING = {
    "properties": {
        # Main text, searchable two ways:
        #  - "content" as normal text (keyword/BM25 search, English stemming
        #    so "settle", "settled", "settlement" match each other)
        #  - copy_to sends the same text into "content_semantic",
        #    where ELSER creates embeddings automatically
        "content": {
            "type": "text",
            "analyzer": "english",
            "copy_to": "content_semantic",
        },
        "content_semantic": {
            "type": "semantic_text",
            "inference_id": INFERENCE_ID,
        },

        # Title: searchable text, plus an exact copy (title.raw) for grouping
        "title": {
            "type": "text",
            "analyzer": "english",
            "fields": {"raw": {"type": "keyword"}},
        },

        # Metadata used for filters, sorting and showing citations.
        # "keyword" = exact value (good for filters like topic = "Mutual Funds")
        "date": {"type": "date"},
        "circular_number": {"type": "keyword"},
        "department": {"type": "keyword"},
        "topic": {"type": "keyword"},
        "is_master_circular": {"type": "boolean"},
        "circular_id": {"type": "keyword"},
        "chunk_id": {"type": "keyword"},
        "chunk_index": {"type": "integer"},
        "chunk_count": {"type": "integer"},
        # Links are stored for display only - no need to search them
        "page_url": {"type": "keyword", "index": False},
        "pdf_url": {"type": "keyword", "index": False},
    }
}


def create_index(es):
    """Create the index (optionally deleting an old one first)."""
    if es.indices.exists(index=INDEX_NAME):
        if RECREATE_INDEX:
            es.indices.delete(index=INDEX_NAME)
            print(f"Deleted old index '{INDEX_NAME}'")
        else:
            print(f"Index '{INDEX_NAME}' already exists - keeping it")
            return
    es.indices.create(index=INDEX_NAME, mappings=MAPPING)
    print(f"Created index '{INDEX_NAME}'")


# ============================================================================
# STEP 3: WARM UP THE ELSER MODEL
# ============================================================================
def warm_up_model(es, attempts=10):
    """
    The first call to ELSER makes Elastic download + start the model.
    That can take a few minutes, so we send a tiny test text and retry
    until it answers. Without this, the bulk load could time out.
    """
    print("Warming up ELSER model (first time can take a few minutes)...")
    for i in range(1, attempts + 1):
        try:
            es.inference.inference(inference_id=INFERENCE_ID, input=["warm up"])
            print("ELSER model is ready.")
            return
        except Exception as e:
            print(f"   not ready yet (try {i}/{attempts}): {str(e)[:120]}")
            time.sleep(30)
    raise RuntimeError("ELSER did not start. Check Docker memory (give it 8 GB) and Kibana > ML > Trained Models.")


# ============================================================================
# STEP 4: LOAD THE CHUNKS
# ============================================================================
def load_chunks(es):
    """Read chunks.jsonl and bulk-insert every chunk into the index."""
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"{CHUNKS_FILE} not found - run stage 1 first")

    def actions():
        # A generator: yields one "insert this document" action per chunk
        with open(CHUNKS_FILE, encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                yield {
                    "_index": INDEX_NAME,
                    "_id": doc["chunk_id"],   # fixed ID -> re-running won't create duplicates
                    "_source": doc,           # the document itself
                }

    print("Loading chunks (ELSER embeds each one - this takes a while on a laptop)...")
    start = time.time()
    # chunk_size=20: send 20 docs per request so each request finishes in time
    ok, errors = helpers.bulk(es, actions(), chunk_size=20, raise_on_error=False)
    es.indices.refresh(index=INDEX_NAME)          # make new docs searchable now
    print(f"Loaded {ok} chunks in {time.time() - start:.0f}s, errors: {len(errors)}")
    if errors:
        print("First error:", json.dumps(errors[0])[:500])


# ============================================================================
# STEP 5: SEARCH THREE WAYS
# ============================================================================
# Fields we want back in results (skip the big embedding data)
RETURN_FIELDS = ["title", "date", "circular_number", "topic", "content", "page_url"]


def keyword_search(es, question, size=5):
    """Classic search (BM25): matches the actual words. Title counts double (^2)."""
    return es.search(
        index=INDEX_NAME, size=size, source=RETURN_FIELDS,
        query={"multi_match": {"query": question, "fields": ["title^2", "content"]}},
    )


def semantic_search(es, question, size=5):
    """Meaning-based search: ELSER embeds the question and finds similar chunks."""
    return es.search(
        index=INDEX_NAME, size=size, source=RETURN_FIELDS,
        query={"semantic": {"field": "content_semantic", "query": question}},
    )


def hybrid_search(es, question, size=5):
    """
    Runs keyword AND semantic search, then merges both ranked lists with
    RRF (Reciprocal Rank Fusion): a chunk ranked high in either list,
    or decently in both, ends up near the top.
    """
    return es.search(
        index=INDEX_NAME, size=size, source=RETURN_FIELDS,
        retriever={
            "rrf": {
                "retrievers": [
                    {"standard": {"query": {"multi_match": {
                        "query": question, "fields": ["title^2", "content"]}}}},
                    {"standard": {"query": {"semantic": {
                        "field": "content_semantic", "query": question}}}},
                ],
                "rank_window_size": 50,   # how many results from each list to merge
            }
        },
    )


def show(results, label):
    """Print results neatly: rank, date, circular number, title, snippet."""
    print(f"\n--- {label} ---")
    for rank, hit in enumerate(results["hits"]["hits"], 1):
        s = hit["_source"]
        snippet = " ".join(s["content"].split())[:160]
        print(f"{rank}. [{s.get('date')}] {s.get('circular_number')}")
        print(f"   {s.get('title')}")
        print(f"   score={hit['_score']:.3f}  \"{snippet}...\"")


def compare(es, question):
    """Ask one question all three ways, side by side."""
    print("\n" + "=" * 80)
    print(f"QUESTION: {question}")
    show(keyword_search(es, question), "KEYWORD (BM25)")
    show(semantic_search(es, question), "SEMANTIC (ELSER)")
    show(hybrid_search(es, question), "HYBRID (RRF)")


# ============================================================================
# MAIN - run all steps
# ============================================================================
def main():
    es = connect()                    # Step 1
    create_index(es)                  # Step 2
    warm_up_model(es)                 # Step 3
    load_chunks(es)                   # Step 4

    # Step 5: try a few questions. Change these to anything you like!
    for q in [
        "margin rules for commodity derivatives",
        "KYC for NRIs",                                      # NRI isn't the wording SEBI uses
        "can REIT units be listed abroad?",                  # meaning, not exact words
    ]:
        compare(es, q)
    return es


if __name__ == "__main__":
    es = main()
