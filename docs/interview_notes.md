# P2: Hybrid RAG Assistant. Interview notes

Repo: github.com/siddhantjain603/hybrid-rag-assistant. Live on Streamlit (main). M5 to M7 are on branches until merged.

## 30-second pitch
"A RAG system built as a lab: eight retrieval variants run through one pipeline, so I can compare BM25, dense, hybrid with rank fusion, rerankers, HyDE and parent-child on the same data with confidence intervals. On top is answer generation with citations, a grounding check that withholds unsupported answers, and a judge from a different provider. The main finding is that no strategy wins everywhere."

## Pipeline (in order)
1. Question trimmed, max 300 characters. Semantic cache can answer repeats (from P1).
2. Optional HyDE: the LLM writes a hypothetical answer passage, used for dense search only. BM25 keeps the original question.
3. BM25 and dense each return the top 50.
4. **RRF** (reciprocal rank fusion, k=60) merges them to the top 20. It uses ranks only, so BM25 scores and cosine scores never need to be compared.
5. Optional cross-encoder rerank (FlashRank TinyBERT or MiniLM-L12) keeps the top 5.
6. Optional parent-child: searched small children (about 200 tokens), answered from larger parents (about 600), deduplicated, 2000-token budget.
7. LLM answers from numbered sources, cites `[Source n]`, or says it cannot find the answer.
8. Optional grounding check: a second call says grounded, partial or unsupported. Unsupported answers are replaced by the abstention sentence.
9. Response carries the answer, passages, verdict, model used and a per-stage latency trace.

## Key components, in one line each
- **BM25** (own implementation): keyword match, inverted index, keeps technical identifiers like error codes. Good on exact terms.
- **Dense**: Sentence Transformers (MiniLM or bge-small), embeddings cached on disk. Good on paraphrases.
- **Chunking**: heading-aware, 200 tokens with 40 overlap.
- **Fallback chain** via LiteLLM: Groq gpt-oss-120b, then gpt-oss-20b, then Gemini Flash-Lite. gpt-oss needs `reasoning_effort="low"` or it spends tokens thinking. LiteLLM is pinned to 1.110.3 because 1.82.7/1.82.8 had a malware incident.
- **Cache rule**: failed, empty and abstained answers are never cached.

## Retrieval results (test split, run once)
Custom corpus (30 questions):

| Variant | Recall@5 | MRR@5 |
|---|---|---|
| bm25 | 0.73 | 0.66 |
| dense-minilm | 0.83 | 0.60 |
| hybrid-rrf | 0.85 | 0.66 |
| hybrid-tinybert | 0.90 | 0.81 |
| hybrid-minilm-l12 | 0.92 | 0.86 (12x slower than TinyBERT) |
| hybrid-hyde | 0.68 | 0.56 |

BEIR SciFact (300 queries): all variants fall between 0.72 and 0.79 Recall@5. `dense-bge` has the best MRR (0.67), HyDE the best recall (0.79). Reranking does not help there.

**Findings to say out loud**
1. No single strategy wins on both corpora.
2. Hybrid is not automatically better: on SciFact `dense-bge` alone beats the hybrids on MRR.
3. TinyBERT is the default: MRR 0.66 to 0.81 for about 70 ms more.
4. HyDE helped on SciFact and hurt on the custom corpus, so it is optional.

## How I evaluated (this is the strongest part)
- Gold questions written first; a question counts as retrieved if the **evidence text** is in the result, not by chunk ID (chunking can change).
- 60 answerable (30 dev, 30 test) plus 8 unanswerable. Tune on dev, run test once.
- Metrics: Recall@5, MRR@5, nDCG@5, seeded bootstrap 95% intervals.
- Generation: Gemini judges faithfulness (claims supported by sources) and correctness (against reference answers). **The judge is a different provider from the generator**, so the model does not grade its own work. Evaluation uses one fixed model with no fallback, so runs are comparable.
- Long runs happen on GitHub Actions and publish to an `eval-results` branch.

## Generation and grounding check (dev split, 34 questions)
- Correct 0.97 with and without the check, faithful 1.0, false abstention 0.03 (one retrieval miss), unanswerable questions abstained 4 of 4.
- The check adds about 415 ms (p50), 718 ms (p95).
- The check flagged nothing on dev, because dev answers were already good. So dev cannot show its value. I built a **stress test**: answers wrong on purpose (fabricated, or taken from the wrong source) where the label is known by construction.
- Stress test status: a first full run was cut short by the Groq daily token limit, so many cases did not run. Partial numbers (not final): fabricated 15 of 15 flagged, wrong-source 12 of 16 flagged, clean answers falsely flagged 2 of 16. Do not quote these as results. The final run and the test split are still pending.
- Design rule: if the check itself fails, keep the answer and mark it `unknown`. A failing checker must never hide an answer.

## Honest limits (say them first)
- The custom set is small: intervals are wide (MRR for hybrid-rrf spans 0.51 to 0.80), so small gaps mean nothing.
- Dev and test disagreed: TinyBERT helped little on dev and a lot on test.
- Before the test run the HyDE prompt got domain context and an empty-passage bug was fixed using dev results. Stated in the README.
- Groq free limits are per organisation, not per key, which limited how many runs fit in a day.
- No authentication or rate limit on the API yet.

## Likely questions
**Why RRF and not a weighted score sum?** BM25 and cosine are on different scales. RRF uses ranks, needs no normalisation or tuning, and is robust.

**Why does reranking help on one corpus and not the other?** Custom corpus has focused passages where a cross-encoder can read the question and passage together. SciFact documents are whole abstracts and the first stage was already good. I would not claim a cause I have not tested.

**What is HyDE and why can it hurt?** The LLM writes a fake answer and you search with that. It helps when the question is short and the corpus is technical. It hurts when the model's guess drifts from the corpus vocabulary.

**Why parent-child?** Small chunks match precisely, big chunks give the LLM enough context. Note the parent row is scored on parents, so it is not directly comparable.

**How do you reduce hallucination?** Cite or abstain prompt, ignore instructions inside sources, a grounding check, and an evaluation that measures faithfulness with an independent judge.

**How do you know the judge is right?** Reference answers were reviewed by me, the judge is a different provider, abstentions are scored in code. Judge agreement with humans is not measured yet.

**What would you do next?** More gold questions, measure judge agreement on a sample, run the stress test to completion, add auth and rate limits.

## Terms
BM25, dense retrieval, RRF, cross-encoder, HyDE, chunk overlap, Recall@k, MRR, nDCG, bootstrap interval, faithfulness, abstention, fallback chain.
