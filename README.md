# SEBI Regulatory RAG on Elasticsearch

A question-answering assistant over **SEBI (Securities and Exchange Board of India) circulars**, built on **Elasticsearch hybrid search (BM25 + ELSER)** with an LLM answer layer that cites the circular number and date for every SEBI fact.

The interesting part is not the RAG pipeline itself. It is the **evaluation-driven iteration**: measuring search and answer quality, finding *why* things fail on real regulatory data, and fixing the causes, the way a forward-deployed engineer would on a customer deployment.

---

## Results at a glance

**Search** (45 questions, 150 circulars, *right circular ranked #1*):

| Setup | Hit@1 | MRR |
|---|---|---|
| Keyword (BM25) | 76% | 0.84 |
| Hybrid (RRF, equal weights) | 82% | 0.90 |
| Semantic (ELSER) | 93% | 0.95 |
| **Weighted hybrid + recency boost** | **100%** | **1.00** |

On plain-language questions, keyword search managed 61% and the final setup 100%.

**Answers** (15 real held-out questions, written by a domain expert without looking at the documents, manually reviewed):

| | v1 | v2 | v3 |
|---|---|---|---|
| Correct | 6 | 9 | **10** |
| Partly correct | 7 | 5 | 5 |
| Wrong | 2 | 1 | **0** |
| Answers relying on a superseded circular | 2 | 0 | **0** |
| Invalid / unmapped citations | 3 | 0 | **0** |

> Caveat: the search setup was tuned on the same 45 questions it is scored on, so 100% is optimistic. The 15 held-out questions are the honest test.

---

## Architecture

```mermaid
flowchart LR
    A[SEBI website<br/>circular pages + PDFs] -->|1_collect.py| B[Text extraction<br/>+ 300-word chunks<br/>+ metadata]
    B -->|2_index.py| C[(Elasticsearch<br/>text + semantic_text<br/>ELSER embeddings)]
    D[Supersession detection<br/>+ human review] -->|3_supersede.py --apply| C
    Q[User question] --> S[Weighted hybrid search<br/>BM25 + ELSER, RRF<br/>+ recency boost<br/>- superseded circulars]
    C --> S
    S --> F[Clean passages<br/>drop junk, strip<br/>signatures/contacts]
    F --> L[LLM<br/>OpenAI-compatible API]
    L --> P[Post-processing<br/>passage → circular citations<br/>citation + figure checks]
    P --> ANS[Answer:<br/>FROM SEBI CIRCULARS cited<br/>+ GENERAL INFO labelled]
```

| Step | Script | What it does |
|---|---|---|
| 1 | `src/1_collect.py` | Downloads circular PDFs, extracts text, tags department/topic, splits into ~300-word chunks with overlap |
| 2 | `src/2_index.py` | Creates the index (`text` field for BM25, `semantic_text` field with ELSER), bulk-loads chunks, compares keyword/semantic/hybrid |
| 3 | `src/3_supersede.py` | Finds "shall stand superseded" clauses, links them to circulars in the data, writes a report for **human review**, then flags superseded circulars in the index |
| 4 | `src/4_evaluate.py` | Scores 7 search setups (Hit@1/3/5, MRR) on the answer key |
| 5 | `src/5_ask.py` | Interactive Q&A, or `--batch` to answer the held-out questions to a CSV for review |

---

## What I found, and what I changed

**1. The first evaluation was too easy.** With 25 circulars, every method scored ~98–100%. Each circular covered a different topic, and the test questions borrowed the documents' own wording. I grew the data to 150 circulars, which brought in several on the same topics, and the methods separated (keyword 76% vs semantic 93%).

**2. Most search misses were outdated versions of the same rule.** For 7 of keyword search's 11 misses, the #1 result was an *older* circular on the same topic that a newer one had replaced or extended (for example, a December 2025 NRI KYC relaxation superseded in November 2026). Fix: a **recency boost** (newer circulars get up to ×1.5, as a tie-breaker), measured from the newest circular's date so results are reproducible.

**3. Equal-weight hybrid search lost to semantic search alone.** RRF with equal weights let a confidently wrong keyword result outrank a correct semantic one. Fix: **weighted RRF** (semantic ×2).

**4. Real users ask about things the documents don't cover.** Of the 15 held-out questions, only about 5 could be answered from SEBI circulars (others: tax, bank accounts, broker lists). Search still returns *something* for every question, so the guard lives in the answer step: a **SEBI section** that answers only from passages, and a separately labelled **general-information section**.

**5. The LLM's memory was out of date.** Asked about NRI tax, it gave pre-July-2024 capital-gains rates and cited the Income Tax Act, 1961, which was replaced by the Income-tax Act, 2025 from 1 April 2026. Fix: the general section may not state figures from memory, and a **code check flags any figure** that slips through.

**6. "Ignore superseded circulars" in the prompt was not reliable.** Fix: **supersession detection at index time**, with a human-reviewed report (the detector misclassified one case as partial, caught in review), and superseded circulars **filtered out of search** before the LLM sees anything.

**7. Citations drifted.** The LLM wrote "[Passage 5]" or wrong formats. Fix: the LLM cites passage numbers only, and **code maps them to real circular numbers and dates**, then checks that every circular number in the answer exists in what the LLM was given.

**8. Grounded is not the same as correct.** The system answered "NRI helpline: 022-…". The number was really in the passage, but it was the *signing officer's* contact block. The citation check passed. Fix: **strip signature and contact blocks** before passages reach the LLM.

---

## Known limitations

- **Templates are treated as rules.** Some circulars contain disclosure formats that restate tax rates. One answer (H03) presents those rates as SEBI rules while a near-identical question (H08) declines. Fix (not done): tag annexure/template chunks at indexing.
- **The general section can be wrong without figures.** It is clearly labelled "not from SEBI circulars – please verify", and keeps helpfulness at the cost of occasional errors (for example, claiming NRI position limits differ from residents', which the corpus itself contradicts). A stricter mode is a one-line setting (`ALLOW_GENERAL_KNOWLEDGE = False`).
- **Only explicit supersessions are detected** ("shall stand superseded", "in supersession of"). Amendments and timeline extensions are handled by the recency boost instead.
- **Similar questions can get inconsistent answers**, and LLM output varies a little between runs.
- **Footnotes can be split from the sentence that refers to them** by chunking.
- **Small evaluation sets** (45 + 15 questions), judged manually.

---

## Setup

### 1. Elasticsearch (local, free 30-day trial license)

On Windows, use WSL (`wsl --install`) and Docker Desktop with WSL integration enabled for Ubuntu. Then, in the Ubuntu terminal:

```bash
curl -fsSL https://elastic.co/start-local | sh
```

This starts Elasticsearch (`localhost:9200`) and Kibana (`localhost:5601`), and prints the API key. After a restart: open Docker Desktop, then run `cd ~/elastic-start-local && ./start.sh`.

ELSER (semantic search) needs the trial license, which lasts 30 days, or an Elastic Cloud trial.

### 2. Python

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### 3. Settings

Copy `.env.example` to `.env` and fill in the Elasticsearch API key and an LLM key. Any OpenAI-compatible API works; the example uses Groq's free tier with `openai/gpt-oss-120b`.

### 4. Collect circular links

SEBI's site blocks automated paging beyond the first page of the listing, so links are collected in your own browser. Open the [SEBI circulars listing](https://www.sebi.gov.in/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0), press F12 → Console, and run this on each page (1, 2, 3, …):

```js
const saved = new Set(JSON.parse(localStorage.getItem('sebiLinks') || '[]'));
document.querySelectorAll('a[href*="/legal/circulars/"]').forEach(a => {
  if (/_\d+\.html$/.test(a.href)) saved.add(a.href);
});
localStorage.setItem('sebiLinks', JSON.stringify([...saved]));
console.log(`Saved so far: ${saved.size} links`);
```

Then download the list as `urls.txt`:

```js
const links = JSON.parse(localStorage.getItem('sebiLinks') || '[]');
const a = document.createElement('a');
a.href = URL.createObjectURL(new Blob([links.join('\n')], { type: 'text/plain' }));
a.download = 'urls.txt'; a.click();
```

### 5. Run the pipeline (from the project folder)

```bash
python src/1_collect.py --urls urls.txt --limit 150   # PDFs → data/
python src/2_index.py                                 # build the index (15–30 min on a laptop CPU)
python src/3_supersede.py                             # detect → review data/supersessions.json
python src/3_supersede.py --apply                     # apply the reviewed flags
python src/4_evaluate.py                              # search evaluation
python src/5_ask.py                                   # ask questions
python src/5_ask.py --batch                           # answer the held-out set → eval/results/
```

---

## Repository layout

```
src/
  config.py            settings from .env
  1_collect.py         collect + extract + chunk
  2_index.py           index into Elasticsearch, compare methods
  3_supersede.py       detect and flag superseded circulars
  4_evaluate.py        search evaluation (7 setups)
  5_ask.py             answers with citations and checks
eval/
  eval_questions.json      45-question search answer key
  heldout_questions.json   15 real held-out questions
  results/                 evaluation outputs
docs/
  demo_script.md       2-minute demo walkthrough
```

## Tech

Elasticsearch 9 (`semantic_text`, ELSER, RRF retrievers with weights, `function_score` decay), Python, PyMuPDF, BeautifulSoup, an OpenAI-compatible LLM API (Groq, `gpt-oss-120b`), Docker, WSL.

*Data: public SEBI circulars. This is a portfolio project, not investment, legal or tax advice.*
