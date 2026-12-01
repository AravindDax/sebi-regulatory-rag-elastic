"""
SEBI circulars collector -> PDFs, metadata, and RAG-ready chunks.

STEP 1 of the pipeline. Runs on your laptop (no Elastic needed).

Run from the project folder:
    python src/1_collect.py --urls urls.txt --limit 150   # recommended (see README: collecting links)
    python src/1_collect.py --limit 25                    # first listing page only

SEBI's site blocks automated paging, so links beyond page 1 are collected in
your own browser (README explains how) and passed in with --urls.

Output (in ./data):
    pdfs/<id>.pdf          raw PDFs
    circulars.json         one record per circular (metadata + full text)
    chunks.jsonl           one chunk per line -> ready for Elasticsearch _bulk
    failed.txt             anything that could not be processed

Re-running is safe: already-downloaded PDFs are skipped.

HOW THE SCRIPT FLOWS (big picture)
    1. Find circular page links from SEBI's "Legal > Circulars" listing
    2. For each circular page: read title, date, circular number, PDF link
    3. Download the PDF (skip if already downloaded)
    4. Pull the text out of the PDF and clean it
    5. Tag it with department + topic (useful filters later in Elastic)
    6. Cut the text into ~300-word chunks (what RAG actually searches over)
    7. Save everything to JSON files and print a summary
"""

# ============================================================================
# IMPORTS - libraries the script needs
# ============================================================================
import argparse                # reads command-line options like --limit 50
import json                    # writes our output files in JSON format
import re                      # "regular expressions": pattern matching in text
import sys                     # used to exit the script with a message
import time                    # used to pause between requests (politeness)
from datetime import datetime  # converts "Nov 25, 2025" -> "2025-11-25"
from pathlib import Path       # easy handling of folders and file paths
from urllib.parse import parse_qs, urljoin, urlparse  # tools to work with URLs

import requests                # downloads web pages and PDFs
from bs4 import BeautifulSoup  # reads HTML pages so we can find things in them

# PyMuPDF reads text out of PDFs. Newer versions are imported as "pymupdf",
# older versions as "fitz" - so we try both.
try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        sys.exit("Missing PyMuPDF. Run: pip install pymupdf")


# ============================================================================
# SETTINGS - fixed values used throughout the script
# ============================================================================

# SEBI website addresses
BASE = "https://www.sebi.gov.in"
# The "Legal > Circulars" listing page (first page of the list)
LISTING_URL = f"{BASE}/sebiweb/home/HomeAction.do?doListing=yes&sid=1&ssid=7&smid=0"
# The behind-the-scenes address SEBI's site calls when you click "next page"
AJAX_URL = f"{BASE}/sebiweb/ajax/home/getnewslistinfo.jsp"

# Pattern that matches a circular page link, e.g.
#   /legal/circulars/nov-2025/some-title-words_97943.html
# [a-z]{3}-\d{4}  -> month-year like "nov-2025"
# _\d+\.html      -> ends with "_<number>.html" (the number is SEBI's ID)
CIRCULAR_LINK_RE = re.compile(r"/legal/circulars/[a-z]{3}-\d{4}/[^\"'\s<>]+_\d+\.html")

# Identifies our script to SEBI's server, like a browser would
HEADERS = {
    "User-Agent": "Mozilla/5.0 (personal research project; SEBI circulars RAG)",
    "Accept-Language": "en-US,en;q=0.9",
}

# Wait this many seconds between requests so we don't overload sebi.gov.in
DELAY_SECONDS = 1.5

# SEBI circular numbers contain a department code, e.g.
#   HO/17/11/12(3)2025-DDHS-POD1/I/145/2025  -> "DDHS"
# This table turns the code into a readable department name.
DEPARTMENTS = {
    "MRD": "Market Regulation",
    "MIRSD": "Market Intermediaries Regulation and Supervision",
    "IMD": "Investment Management (Mutual Funds, PMS)",
    "CFD": "Corporation Finance (Listing, Disclosures, Issues)",
    "DDHS": "Debt and Hybrid Securities",
    "AFD": "Alternative Investment Funds and Foreign Portfolio Investors",
    "ISD": "Integrated Surveillance",
    "ITD": "Information Technology",
    "CDMRD": "Commodity Derivatives Market Regulation",
    "OIAE": "Investor Assistance and Education",
    "EFD": "Enforcement",
    "LAD": "Legal Affairs",
    "DEPA": "Economic and Policy Analysis",
}

# Simple topic tagging: if any keyword appears in the circular's title,
# it gets that topic. Checked top to bottom - the FIRST match wins,
# so more specific topics are listed first.
TOPIC_RULES = [
    ("Mutual Funds", ["mutual fund", "amc", "scheme", "nav"]),
    ("Debt & Bonds", ["debenture", "non-convertible", "bond", "debt", "commercial paper", "municipal"]),
    ("AIF / FPI", ["alternative investment", "aif", "foreign portfolio", "fpi"]),
    ("REIT / InvIT", ["reit", "invit", "real estate investment", "infrastructure investment"]),
    ("Listing & Disclosures", ["listing obligation", "lodr", "disclosure", "listed entit", "ipo", "icdr", "issue of capital"]),
    ("Trading & Settlement", ["settlement", "clearing", "trading", "stock exchange", "derivative", "f&o", "margin", "t+1", "t+0", "algo"]),
    ("Intermediaries", ["stock broker", "depositor", "registrar", "investment adviser", "research analyst",
                        "portfolio manager", "kyc", "intermediar", "custodian"]),
    ("Investor Protection", ["investor", "grievance", "scores", "odr", "dispute"]),
    ("Cybersecurity & IT", ["cyber", "technology", "it framework", "cloud"]),
    ("Commodities", ["commodit"]),
]


# ============================================================================
# HELPER FUNCTIONS - small building blocks used by main()
# ============================================================================

def get(session, url, **kw):
    """Download a URL. If it fails, wait and retry (up to 3 tries total)."""
    for attempt in range(3):
        try:
            r = session.get(url, headers=HEADERS, timeout=40, **kw)
            r.raise_for_status()          # treat HTTP errors (404, 500...) as failures
            return r                      # success -> hand back the response
        except requests.RequestException as e:
            if attempt == 2:              # third failure -> give up, raise the error
                raise
            print(f"   retry {attempt + 1} for {url}: {e}")
            time.sleep(3 * (attempt + 1))  # wait 3s, then 6s, before retrying


def extract_circular_links(html):
    """Find every circular page link inside a chunk of HTML (no duplicates)."""
    links = []
    for m in CIRCULAR_LINK_RE.finditer(html):
        url = urljoin(BASE, m.group(0))   # turn "/legal/..." into a full https:// link
        if url not in links:              # keep each link only once
            links.append(url)
    return links


def collect_listing_urls(session, limit):
    """
    STEP 1: Build the list of circulars to process.
    Reads SEBI's listing page 1, then asks for page 2, 3, ... until
    we have `limit` links (or the pages run out).
    """
    urls = []

    # Page 1 is a normal web page
    print("Reading circular listing page 1 ...")
    html = get(session, LISTING_URL).text
    urls.extend(extract_circular_links(html))

    # Pages 2+ are loaded by SEBI's site via a hidden form request (AJAX).
    # We imitate that request. "doDirect" is the page number (0 = first page).
    page = 1
    while len(urls) < limit and page < 20:     # safety cap: max 20 pages
        time.sleep(DELAY_SECONDS)
        print(f"Reading circular listing page {page + 1} ...")
        form = {
            "nextValue": "1", "next": "n", "search": "", "fromDate": "", "toDate": "",
            "fromYear": "", "toYear": "", "deptId": "", "sid": "1", "ssid": "7", "smid": "0",
            "ssidhidden": "7", "intmid": "-1", "sText": "Legal", "ssText": "Circulars",
            "smText": "", "doDirect": str(page),
        }
        try:
            r = session.post(AJAX_URL, data=form, headers=HEADERS, timeout=40)
            r.raise_for_status()
            # keep only links we haven't already seen
            new = [u for u in extract_circular_links(r.text) if u not in urls]
        except requests.RequestException as e:
            print(f"   pagination request failed: {e}")
            new = []

        # No new links -> either we reached the end or SEBI changed their site
        if not new:
            print("   no more pages found (SEBI may have changed pagination).")
            print("   Tip: use --urls with a text file of circular page URLs to go further.")
            break
        urls.extend(new)
        page += 1

    return urls[:limit]   # trim to exactly the number requested


def parse_circular_page(html, page_url):
    """
    STEP 2: Read one circular's web page and pull out:
      title, date, circular number, and the link to its PDF.
    """
    soup = BeautifulSoup(html, "html.parser")   # turn raw HTML into a searchable object
    text = soup.get_text("\n", strip=True)      # all visible text on the page

    # --- Title: the main <h1> heading; fall back to the browser tab title
    title = None
    h1 = soup.find("h1")
    if h1:
        title = h1.get_text(" ", strip=True)
    if not title and soup.title:
        title = soup.title.get_text(strip=True).replace("SEBI |", "").strip()

    # --- Date: first thing that looks like "Nov 25, 2025", saved as "2025-11-25"
    #     (ISO format so Elasticsearch can sort and filter by date)
    date_iso = None
    m = re.search(r"\b([A-Z][a-z]{2}) (\d{1,2}), (\d{4})\b", text)
    if m:
        try:
            date_iso = datetime.strptime(m.group(0), "%b %d, %Y").date().isoformat()
        except ValueError:
            pass

    # --- Circular number: the text right after the label "Circular No.:"
    #     Spaces around "/" are removed so the number is consistent.
    circ_no = None
    m = re.search(r"Circular No\.?\s*:?\s*\n?\s*([^\n]+)", text)
    if m:
        circ_no = re.sub(r"\s*/\s*", "/", m.group(1).strip())

    # --- PDF link: SEBI shows the PDF in a viewer whose link looks like
    #       ../../../web/?file=https://www.sebi.gov.in/sebi_data/attachdocs/.../123.pdf
    #     We grab the real PDF address from the "file=" part.
    pdf_url = None
    for tag in soup.find_all(["iframe", "a", "embed", "object"]):
        src = tag.get("src") or tag.get("href") or tag.get("data") or ""
        if "file=" in src:
            q = parse_qs(urlparse(src).query)
            if q.get("file"):
                pdf_url = q["file"][0]
                break
        if src.lower().endswith(".pdf"):          # a direct PDF link also works
            pdf_url = urljoin(page_url, src)
            break
    # Last resort: search the raw HTML for any SEBI attachment PDF address
    if not pdf_url:
        m = re.search(r"https?://www\.sebi\.gov\.in/sebi_data/attachdocs/[^\"'\s#<>]+\.pdf", html, re.I)
        if m:
            pdf_url = m.group(0)
    # Remove viewer extras like "#page=1&zoom=..." from the end of the link
    if pdf_url:
        pdf_url = pdf_url.split("#")[0]

    return {"title": title, "date": date_iso, "circular_number": circ_no, "pdf_url": pdf_url}


def department_from_number(circ_no):
    """
    STEP 5a: Find the department code inside the circular number
    (e.g. "DDHS") and return (code, readable name).
    """
    if not circ_no:
        return None, None
    upper = circ_no.upper()
    # Check longer codes first so "CDMRD" isn't mistaken for "MRD"
    for code in sorted(DEPARTMENTS, key=len, reverse=True):
        # match the code only as a whole word (not inside a longer word)
        if re.search(rf"(?<![A-Z]){code}(?![A-Z])", upper):
            return code, DEPARTMENTS[code]
    return None, None


def topic_from_title(title):
    """STEP 5b: Give the circular a topic based on keywords in its title."""
    t = (title or "").lower()
    for topic, keys in TOPIC_RULES:
        if any(k in t for k in keys):
            return topic
    return "General"     # nothing matched


def pdf_to_text(pdf_path):
    """
    STEP 4: Extract and clean all text from a PDF.
    Returns (text, number_of_pages).
    """
    doc = fitz.open(pdf_path)
    pages = []
    for p in doc:
        t = p.get_text("text")                                  # text of one page
        t = re.sub(r"(?im)^\s*page \d+ of \d+\s*$", "", t)      # remove "Page 2 of 5" footers
        pages.append(t)
    doc.close()

    text = "\n".join(pages)
    text = re.sub(r"[ \t]+", " ", text)          # collapse repeated spaces/tabs
    text = re.sub(r"\n\s*\n+", "\n\n", text)     # collapse many blank lines into one
    return text.strip(), len(pages)


def chunk_text(text, max_words=300, overlap_words=50):
    """
    STEP 6: Cut a long document into smaller pieces ("chunks").

    Why: RAG searches and feeds the LLM small relevant pieces, not
    whole 30-page circulars.

    - Each chunk is up to ~300 words.
    - Consecutive chunks share 50 words (overlap) so a sentence cut at
      a boundary still appears whole in one of the chunks.
    - We try to end chunks at a paragraph break so they read naturally.
    """
    # Split the text into paragraphs (separated by blank lines)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    # Flatten into one long list of words, with a marker where paragraphs end
    words_stream = []
    for p in paras:
        words_stream.extend(p.split())
        words_stream.append("\n\n")  # paragraph-end marker

    chunks, start = [], 0
    n = len(words_stream)
    while start < n:
        # Tentative end of this chunk: start + 300 words
        end = min(start + max_words, n)

        # Look backwards for a paragraph break in the last third of the window;
        # if found, end the chunk there instead of mid-paragraph
        if end < n:
            for i in range(end, start + int(max_words * 0.66), -1):
                if words_stream[i - 1] == "\n\n":
                    end = i
                    break

        # Join the words back into text (paragraph markers become blank lines)
        piece = " ".join(words_stream[start:end]).replace(" \n\n ", "\n\n").strip()
        if piece:
            chunks.append(piece)

        if end >= n:          # reached the end of the document
            break
        # Next chunk starts 50 words before this one ended (the overlap)
        start = max(end - overlap_words, start + 1)
    return chunks


# ============================================================================
# MAIN - runs all the steps in order
# ============================================================================
def main(limit=None, urls=None, out_dir=None):
    """
    Works two ways:
      - Terminal:          python src/1_collect.py --limit 50
      - Jupyter notebook:  main(limit=50)
    """
    # --- Read command-line options (with defaults)
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)       # how many circulars
    ap.add_argument("--urls", help="text file with one SEBI circular page URL per line")
    ap.add_argument("--out", default="data")                # output folder
    # parse_known_args ignores extra arguments Jupyter adds (like --f=...kernel.json)
    args, _unknown = ap.parse_known_args()

    # Values passed directly to main(...) (e.g. from a notebook) take priority
    if limit is not None:
        args.limit = limit
    if urls is not None:
        args.urls = urls
    if out_dir is not None:
        args.out = out_dir

    # --- Create output folders: data/ and data/pdfs/
    out = Path(args.out)
    pdf_dir = out / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    # A session reuses the same connection for all requests (faster)
    session = requests.Session()

    # --- STEP 1: get the list of circular pages
    #     Either from your own file (--urls) or from SEBI's listing
    if args.urls:
        urls_path = Path(args.urls)
        if not urls_path.exists():
            sys.exit(f"Could not find '{urls_path}'. Looked in: {urls_path.resolve()}\n"
                     "Move urls.txt into this folder, or pass the full path with --urls.")
        lines = [l.strip() for l in urls_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        # dict.fromkeys removes duplicate links but keeps their original order
        page_urls = list(dict.fromkeys(lines))[: args.limit]
    else:
        page_urls = collect_listing_urls(session, args.limit)
    print(f"\nFound {len(page_urls)} circular pages. Processing...\n")

    records, failed = [], []        # successful circulars, and failures with reasons
    chunks_path = out / "chunks.jsonl"

    # Open chunks.jsonl once; we write one line per chunk as we go
    with open(chunks_path, "w", encoding="utf-8") as chunk_file:
        for i, url in enumerate(page_urls, 1):
            # SEBI's ID is the number at the end of the page URL: ..._97943.html
            cid = re.search(r"_(\d+)\.html", url)
            cid = cid.group(1) if cid else str(i)

            # If anything goes wrong with one circular, record it and move on
            try:
                # --- STEP 2: read the circular's page for its details
                time.sleep(DELAY_SECONDS)
                meta = parse_circular_page(get(session, url).text, url)
                if not meta["pdf_url"]:
                    raise ValueError("no PDF link on page")

                # --- STEP 3: download the PDF (skipped if we already have it)
                pdf_path = pdf_dir / f"{cid}.pdf"
                if not pdf_path.exists():
                    time.sleep(DELAY_SECONDS)
                    pdf_path.write_bytes(get(session, meta["pdf_url"]).content)

                # --- STEP 4: extract the text from the PDF
                text, n_pages = pdf_to_text(pdf_path)
                # Very little text usually means a scanned image PDF (needs OCR) -> skip
                if len(text) < 200:
                    raise ValueError("PDF has little/no text (probably scanned)")

                # --- STEP 5: build the circular's record with tags
                dept_code, dept_name = department_from_number(meta["circular_number"])
                rec = {
                    "id": cid,
                    "title": meta["title"],
                    "date": meta["date"],
                    "circular_number": meta["circular_number"],
                    "department_code": dept_code,
                    "department": dept_name,
                    "topic": topic_from_title(meta["title"]),
                    "is_master_circular": "master circular" in (meta["title"] or "").lower(),
                    "page_url": url,
                    "pdf_url": meta["pdf_url"],
                    "num_pages": n_pages,
                    "text": text,
                }

                # --- STEP 6: chunk the text and write each chunk to chunks.jsonl
                #     Every chunk carries the circular's metadata, so search
                #     results can show title/date/number and be filtered by them.
                chunks = chunk_text(text)
                for j, c in enumerate(chunks):
                    chunk_doc = {k: rec[k] for k in (
                        "title", "date", "circular_number", "department", "topic",
                        "is_master_circular", "page_url", "pdf_url")}
                    chunk_doc.update({
                        "chunk_id": f"{cid}_{j:03d}",   # e.g. 97943_000, 97943_001
                        "circular_id": cid,
                        "chunk_index": j,               # position within the circular
                        "chunk_count": len(chunks),
                        "content": c,                   # the actual text Elastic will search
                    })
                    chunk_file.write(json.dumps(chunk_doc, ensure_ascii=False) + "\n")

                rec["chunk_count"] = len(chunks)
                records.append(rec)
                print(f"[{i}/{len(page_urls)}] OK  {rec['date']}  {len(chunks):>3} chunks  {(rec['title'] or '')[:70]}")

            except Exception as e:
                failed.append(f"{url}\t{e}")
                print(f"[{i}/{len(page_urls)}] FAIL {url}  ({e})")

    # --- STEP 7: save the per-circular file and the failure list
    (out / "circulars.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "failed.txt").write_text("\n".join(failed), encoding="utf-8")

    # --- Print a summary so you can sanity-check the run
    total_chunks = sum(r["chunk_count"] for r in records)
    print("\n================ SUMMARY ================")
    print(f"Circulars processed : {len(records)}")
    print(f"Failed              : {len(failed)}  (see {out / 'failed.txt'})")
    print(f"Total chunks        : {total_chunks}")
    if records:
        dates = sorted(r["date"] for r in records if r["date"])
        if dates:
            print(f"Date range          : {dates[0]}  to  {dates[-1]}")
        # count how many circulars fall under each topic
        topics = {}
        for r in records:
            topics[r["topic"]] = topics.get(r["topic"], 0) + 1
        print("Topics              : " + ", ".join(f"{k} ({v})" for k, v in sorted(topics.items(), key=lambda x: -x[1])))
    print(f"\nFiles written to: {out.resolve()}")


# Run main() only when this file is executed directly (python src/1_collect.py)
if __name__ == "__main__":
    main()
