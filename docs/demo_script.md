# 2-minute demo script

Record your screen with a terminal and Kibana open. Speak to the problem first, then show it.

## 0:00–0:20 The problem
"Regulatory search has a specific trap: SEBI keeps issuing circulars that replace older ones. A search tool that returns an outdated rule confidently is worse than no tool. I built a Q&A assistant over 150 SEBI circulars on Elasticsearch and measured where it goes wrong."

## 0:20–0:50 Search: why hybrid + recency
Run `python src/4_evaluate.py` (or show the saved table).
"On plain-language questions, keyword search finds the right circular first 61% of the time. Semantic search with ELSER does better. But most misses were older versions of the same rule, so I added weighted hybrid search plus a recency boost, which got the right circular first on all 45 test questions."

## 0:50–1:30 Answers: grounded, cited, current
Run `python src/5_ask.py` and ask: **KYC for NRIs**
- Point at: every SEBI fact carries a circular number and date, and the superseded December 2025 circular does not appear.
- Ask: **What is the tax rate for NRIs on stock market exit?**
- Point at: "The SEBI circulars do not cover this" plus a clearly labelled general section that names the authority and gives no figures from memory. "The LLM's memory had pre-2024 tax rates, so figures are blocked and flagged in code."

## 1:30–1:50 One real failure I fixed
"The system once answered 'NRI helpline: 022-…'. That number really was in the circular: it was the signing officer's contact block. The citation check passed. Grounded isn't the same as correct, so contact blocks are now stripped before the LLM sees them."

## 1:50–2:00 Close
"Real users asked 15 questions; only about a third were answerable from SEBI circulars. Measuring that, and designing for it, was the main lesson. The README has the full results and the known limitations."
