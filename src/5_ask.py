"""
STEP 5: Ask a question -> get a written ANSWER (not just a list of circulars).

How it answers:
  1. Searches your SEBI index (best setup: weighted hybrid + recency)
  2. Drops junk passages (blank forms, garbled text)
  3. Sends the best passages to an LLM, which writes the answer
  4. The answer has two clearly separated parts:
       FROM SEBI CIRCULARS  - only what the passages support, with citations
       GENERAL INFORMATION  - used only when the circulars don't cover it,
                              clearly labelled as NOT from SEBI circulars

Run from the project folder:
    python src/5_ask.py            (ask questions one by one)
    python src/5_ask.py --batch    (answer the 15 held-out questions -> CSV)

Works with any LLM that offers an "OpenAI-compatible" API: OpenAI, Gemini,
Groq, Ollama (free, runs on your laptop), and others. Set it up in your .env file.
"""

# ============================================================================
# IMPORTS
# ============================================================================
import csv
import json
import re
import sys
import time
from pathlib import Path

from elasticsearch import Elasticsearch
from openai import OpenAI, RateLimitError   # generic client for many LLM providers


# ============================================================================
# SETTINGS
# ============================================================================
from config import ES_URL, ES_API_KEY, INDEX_NAME, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
# (all set in your .env file - see .env.example. Works with any OpenAI-compatible
#  LLM API: Groq, OpenAI, Gemini, Ollama...)

# True  = if circulars don't cover the question, still give a general answer
#         (clearly labelled as NOT from SEBI circulars)
# False = strict mode: only answer from circulars, otherwise say "not covered"
ALLOW_GENERAL_KNOWLEDGE = True

PASSAGES_TO_LLM = 6          # how many passages the LLM reads
KEYWORD_WEIGHT, SEMANTIC_WEIGHT = 1.0, 2.0
RECENCY_SCALE, RECENCY_STRENGTH = "180d", 0.5

BATCH_OUTPUT = Path("eval/results/heldout_answers.csv")
# Free tiers limit tokens per minute (Groq free: 8,000/min; one question ~4,000).
# So in batch mode we pause between questions, and retry if we still hit the limit.
BATCH_PAUSE_SECONDS = 30
MAX_RETRIES = 6
# 15 real held-out questions written by a domain expert WITHOUT looking at the
# documents (typos kept on purpose - real users make typos)
HELDOUT_FILE = Path("eval/heldout_questions.json")


# ============================================================================
# STEP 1: SEARCH (same winning setup as stage 3)
# ============================================================================
def warm_up_elser(es, attempts=12, wait=20):
    """
    Elastic shuts the ELSER model down when it hasn't been used for a while
    (or after Docker / the laptop restarts). The first search then times out
    while the model starts. So: send a tiny test text first and wait until
    the model answers.
    """
    for i in range(1, attempts + 1):
        try:
            es.inference.inference(inference_id=".elser-2-elasticsearch", input=["warm up"])
            if i > 1:
                print("ELSER model is ready.\n")
            return
        except Exception as e:
            if i == 1:
                print("Starting the ELSER model (can take a minute or two)...")
            print(f"   not ready yet (try {i}/{attempts}): {str(e)[:90]}")
            time.sleep(wait)
    sys.exit("ELSER did not start. Check that Docker Desktop is running and has enough memory, "
             "then look at Kibana > Machine Learning > Trained Models.")


def newest_circular_date(es):
    """Recency is measured from the newest circular, so results don't drift."""
    r = es.search(index=INDEX_NAME, size=0,
                  aggs={"newest": {"max": {"field": "date", "format": "yyyy-MM-dd"}}})
    return r["aggregations"]["newest"]["value_as_string"]


def with_recency(query, origin):
    return {"function_score": {
        "query": query,
        "functions": [
            {"gauss": {"date": {"origin": origin, "scale": RECENCY_SCALE, "decay": 0.5}},
             "weight": RECENCY_STRENGTH},
            {"weight": 1},
        ],
        "score_mode": "sum", "boost_mode": "multiply",
    }}


def not_superseded(query):
    """
    Leave out chunks of circulars flagged as fully superseded (see 3_supersede.py).
    Chunks without the flag (the normal case) are kept.
    """
    return {"bool": {"must": [query], "must_not": [{"term": {"superseded": True}}]}}


def search(es, question, origin, size=20):
    kw = not_superseded({"multi_match": {"query": question, "fields": ["title^2", "content"]}})
    sem = not_superseded({"semantic": {"field": "content_semantic", "query": question}})
    resp = es.search(
        index=INDEX_NAME, size=size,
        source=["circular_id", "circular_number", "title", "date", "content", "page_url",
                "partially_superseded_by"],
        retriever={"rrf": {
            "retrievers": [
                {"retriever": {"standard": {"query": with_recency(kw, origin)}}, "weight": KEYWORD_WEIGHT},
                {"retriever": {"standard": {"query": with_recency(sem, origin)}}, "weight": SEMANTIC_WEIGHT},
            ],
            "rank_window_size": 50,
        }},
    )
    return [h["_source"] for h in resp["hits"]["hits"]]


# ============================================================================
# STEP 2: DROP JUNK PASSAGES
# ============================================================================
def is_junk(text):
    """
    Simple rules for passages that confuse the LLM:
      - garbled text (lots of non-English characters, e.g. broken Hindi from PDFs)
      - blank form templates ("From: To: ... Folio No. ...")
    """
    if not text:
        return True
    non_ascii = sum(1 for ch in text if ord(ch) > 127) / len(text)
    if non_ascii > 0.15:
        return True
    if text.count("From:") >= 3 or text.count("To:") >= 4:
        return True
    return False


# Signature block: everything from "Yours sincerely/faithfully" onwards is the
# signing officer's name, designation and contact details - not regulation.
SIGNOFF = re.compile(r"\bYours\s+(sincerely|faithfully|truly)\b", re.IGNORECASE)
# Contact details that can appear anywhere (e.g. if a chunk starts mid-signature)
CONTACTS = [
    re.compile(r"\b(Tel|Telephone|Phone|Ph|Fax|Mobile)\s*(No\.?)?\s*[:.]?\s*\+?[\d][\d\s\-()]{6,}\d",
               re.IGNORECASE),
    re.compile(r"(\+91[\s-]?)?\b0\d{2,3}[\s-]\d{3,4}[\s-]?\d{4}\b"),   # e.g. 022-2644 9293
    re.compile(r"\b(E-?mail|Email\s*id)\s*[:.]?\s*", re.IGNORECASE),
    re.compile(r"\S+@\S+\.\w+"),                                            # email addresses
]


def strip_contacts(text):
    """Remove the sign-off block and any phone numbers / email addresses."""
    m = SIGNOFF.search(text)
    if m:
        text = text[:m.start()]
    for pattern in CONTACTS:
        text = pattern.sub(" ", text)
    return " ".join(text.split())


def pick_passages(hits, n):
    """Keep the top n clean passages, with contact details removed."""
    out = []
    for h in hits:
        if is_junk(h.get("content", "")):
            continue
        cleaned = strip_contacts(h["content"])
        if len(cleaned) < 80:          # nothing left but a signature -> skip
            continue
        out.append({**h, "content": cleaned})
        if len(out) == n:
            break
    return out


# ============================================================================
# STEP 3: ASK THE LLM
# ============================================================================
SYSTEM_PROMPT = """You answer questions about Indian securities market regulation for retail users.

You are given numbered passages from SEBI circulars. Follow these rules strictly:

1. Start with a section titled "FROM SEBI CIRCULARS".
   - Use ONLY facts stated in the passages. Do not add anything from memory here.
   - After each fact, cite the passage it came from, exactly like this: [Passage 2]
     (several: [Passage 1][Passage 4]). Never type circular numbers as citations -
     the system converts passage numbers into circular numbers automatically.
   - If a passage says an earlier circular is superseded, do not rely on the earlier one.
   - If a passage is marked "PARTLY MODIFIED", mention that a later circular changed parts of it.
   - If the passages do not answer the question, write exactly:
     "The SEBI circulars in this database do not cover this question."
{general_rule}
Keep the answer short, plain and practical. Do not invent circular numbers or dates."""

GENERAL_ALLOWED = """
2. If (and only if) the circulars did not fully answer the question, add a second
   section titled "GENERAL INFORMATION (not from SEBI circulars - please verify)".
   - Give a brief, careful explanation from general knowledge of HOW this works
     and WHICH authority governs it (e.g. Income Tax Department, RBI under FEMA).
   - Do NOT state specific numbers from memory: no tax rates, percentages,
     thresholds, limits, fees, section numbers or dates. Your memory may be out
     of date (for example, India replaced the Income Tax Act, 1961 with the
     Income-tax Act, 2025 from 1 April 2026, and tax rates change in each Budget).
     Instead, say where the user can find the current figure.
   - End by saying the user should verify with the official source or a professional.
"""

GENERAL_BLOCKED = """
2. Do not answer from general knowledge. If the circulars don't cover it, say so and stop.
"""


def build_context(passages):
    """Number each passage and label it with its circular number and date."""
    blocks = []
    for i, p in enumerate(passages, 1):
        note = ""
        if p.get("partially_superseded_by"):
            note = f"\nNOTE: PARTLY MODIFIED later by {'; '.join(p['partially_superseded_by'])}"
        blocks.append(
            f"[Passage {i}] Circular {p.get('circular_number')} dated {p.get('date')} "
            f"- {p.get('title')}{note}\n{' '.join(p['content'].split())}"
        )
    return "\n\n".join(blocks)


def ask_llm(client, question, passages):
    system = SYSTEM_PROMPT.format(
        general_rule=GENERAL_ALLOWED if ALLOW_GENERAL_KNOWLEDGE else GENERAL_BLOCKED)
    user = f"PASSAGES:\n\n{build_context(passages)}\n\nQUESTION: {question}"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0,          # same question -> same answer, no creativity
            )
            return resp.choices[0].message.content.strip()
        except RateLimitError as e:
            # The error usually says "Please try again in 2.04s" - wait that long (+ margin)
            m = re.search(r"try again in ([\d.]+)s", str(e))
            wait = float(m.group(1)) + 3 if m else 30
            print(f"   rate limit hit - waiting {wait:.0f}s (retry {attempt}/{MAX_RETRIES})")
            time.sleep(wait)
    raise RuntimeError("Still rate-limited after several retries - try again in a few minutes.")


# ============================================================================
# STEP 4: TURN [Passage N] INTO REAL CITATIONS, AND CHECK THEM
# ============================================================================
# Matches [Passage 2], 【Passage 2】, (Passage 2), [Passages 1, 4], [Passage 1 & 4] ...
PASSAGE_REF = re.compile(
    r"[\[【(]\s*Passages?\s+(\d+(?:\s*(?:,|&|and)\s*(?:Passage\s+)?\d+)*)\s*[\]】)]",
    re.IGNORECASE)
BARE_PASSAGE = re.compile(r"\bPassages?\s+(\d+)\b", re.IGNORECASE)
CIRCULAR_NO = re.compile(r"(?:SEBI/)?HO/[A-Za-z0-9()/\-]+(?:[ -][A-Z]{2,}[A-Za-z0-9()/\-]*)*")


def cite(p):
    return f"[Circular {p.get('circular_number')}, dated {p.get('date')}]"


def map_citations(text, passages):
    """
    The LLM cites passage numbers (easy for it to get right).
    Code swaps each one for that passage's real circular number and date,
    so citations can't be mistyped or invented.
    """
    bad = []

    def lookup(n):
        n = int(n)
        if 1 <= n <= len(passages):
            return cite(passages[n - 1])
        bad.append(f"Passage {n} (does not exist)")
        return f"[unknown source #{n}]"

    def replace_group(m):
        nums = re.findall(r"\d+", m.group(1))
        return "".join(dict.fromkeys(lookup(n) for n in nums))   # no repeats

    text = PASSAGE_REF.sub(replace_group, text)
    text = BARE_PASSAGE.sub(lambda m: lookup(m.group(1)), text)
    # "[Circular X][Circular X]" -> "[Circular X]"
    text = re.sub(r"(\[Circular [^\]]+\])(\s*\1)+", r"\1", text)
    return text, bad


def check_citations(text, passages):
    """
    Any circular number written in the answer must exist in what the LLM was
    given (a passage's own number, or a number mentioned inside a passage).
    Anything else is flagged as UNVERIFIED - a possible made-up citation.
    """
    def n(s):
        return re.sub(r"[^A-Z0-9]", "", s.upper())
    given = n(" ".join(f"{p.get('circular_number')} {p.get('content')}" for p in passages))
    unverified = []
    for m in CIRCULAR_NO.finditer(text):
        core = n(m.group(0))
        core = core[4:] if core.startswith("SEBI") else core
        if len(core) >= 8 and core[:14] not in given:
            unverified.append(m.group(0))
    return list(dict.fromkeys(unverified))


# Figures the general section must NOT state from memory
FIGURES = re.compile(
    r"\d+(\.\d+)?\s*%"                         # 20%, 12.5 %
    r"|(₹|Rs\.?|INR)\s*\d[\d,.]*(\s*(lakh|crore))?"   # ₹1.25 lakh, Rs 10,000
    r"|\d+(\.\d+)?\s*(lakh|crore|million)"      # 1.25 lakh
    r"|\bsections?\s+\d+\w*"                     # section 112A
    r"|\b\d+\s*(days|months|years)\b",           # 30 days
    re.IGNORECASE)


def check_general_section(text):
    """Return any figures that appear in the GENERAL INFORMATION section."""
    m = re.search(r"GENERAL INFORMATION", text, re.IGNORECASE)
    if not m:
        return []
    general = text[m.end():]
    return list(dict.fromkeys(f.group(0).strip() for f in FIGURES.finditer(general)))


# ============================================================================
# PUTTING IT TOGETHER
# ============================================================================
def answer(es, client, origin, question):
    passages = pick_passages(search(es, question, origin), PASSAGES_TO_LLM)
    raw = ask_llm(client, question, passages)
    text, bad_refs = map_citations(raw, passages)
    issues = (bad_refs
              + [f"UNVERIFIED {c}" for c in check_citations(text, passages)]
              + [f"FIGURE IN GENERAL SECTION: {f}" for f in check_general_section(text)])
    # Covered = the SEBI section actually cites at least one circular
    sebi_part = re.split(r"GENERAL INFORMATION", text, flags=re.IGNORECASE)[0]
    covered = "[Circular " in sebi_part
    sources = []
    for p in passages:          # list each circular once, in rank order
        s = f"{p.get('circular_number')} [{p.get('date')}] {p.get('title')}"
        if s not in sources:
            sources.append(s)
    return text, covered, sources, issues


def main():
    es = Elasticsearch(ES_URL, api_key=ES_API_KEY, request_timeout=120)
    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    warm_up_elser(es)                 # make sure the embedding model is running
    origin = newest_circular_date(es)

    if "--batch" in sys.argv:
        # Answer all 15 NRI questions and save to CSV for review
        questions = json.loads(HELDOUT_FILE.read_text(encoding="utf-8"))
        BATCH_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, q in enumerate(questions, 1):
            if i > 1:
                time.sleep(BATCH_PAUSE_SECONDS)   # stay under the free tier's per-minute limit
            print(f"[{i}/{len(questions)}] {q}")
            text, covered, sources, issues = answer(es, client, origin, q)
            if issues:
                print(f"   flagged: {issues}")
            rows.append({"qid": f"H{i:02d}", "question": q,
                         "covered_by_circulars": "yes" if covered else "no",
                         "answer": text, "passages_from": " | ".join(sources[:3]),
                         "checks": "; ".join(issues) if issues else "ok",
                         "your_verdict": ""})   # fill in: correct / partly / wrong
            # Save after EVERY question, so nothing is lost if the run stops midway
            with open(BATCH_OUTPUT, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        print(f"\nSaved answers to {BATCH_OUTPUT.resolve()}")
        return

    # Interactive mode: type a question, get an answer. Empty line to quit.
    print("Ask a question about SEBI rules (press Enter on an empty line to quit).\n")
    while True:
        q = input("Question: ").strip()
        if not q:
            break
        text, covered, sources, issues = answer(es, client, origin, q)
        print("\n" + text)
        print("\nChecks: " + ("ok" if not issues else "; ".join(issues)))
        print("\nPassages used came from:")
        for s in sources[:3]:
            print(f"  - {s}")
        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    main()
