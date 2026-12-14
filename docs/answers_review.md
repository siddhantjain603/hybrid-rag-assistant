# Reference answers for review

The generation evaluation asks an LLM judge to compare each answer with these reference
answers. They were drafted from the corpus and need a human check: is the answer right, and
is anything important missing? Edit `data/eval/answers.jsonl` if not.

Unanswerable questions (u01 to u08) need no reference: the right behaviour is to abstain.

## dev

| id | question | reference answer |
|---|---|---|
| q01 | What are the three stages of a basic RAG pipeline? | Indexing (load, clean, chunk, embed and store the documents), retrieval of relevant chunks for the question, and generation of an answer from that retrieved context. |
| q03 | Why is a scanned PDF a problem for indexing? | A scanned PDF holds page images, so it needs OCR before its text can be indexed. |
| q05 | How can ingestion avoid reprocessing the whole corpus after a small edit? | Use incremental ingestion: compare content hashes and process only new or modified documents, and also detect removed ones. |
| q07 | What target sizes does the parent-child chunking example use? | Parents of 600 tokens and children of 200 tokens, with a child overlap of 40 tokens. |
| q09 | How do I compute the input budget of a context window? | Available input tokens = context window minus the tokens reserved for output. |
| q11 | What does cosine similarity measure? | The cosine of the angle between two vectors. |
| q13 | What do approximate nearest-neighbor methods give up? | Some search accuracy, in exchange for lower latency and resource use. |
| q15 | What does k1 control? | It controls term-frequency saturation. |
| q17 | Do some embedding models need different instructions for queries and passages? | Yes. Some embedding models use separate encoding instructions for queries and documents. |
| q19 | Why not just add BM25 and vector scores together? | The raw scores are on different scales, so one retriever can dominate just because its numbers are larger. |
| q21 | What is the formula for reciprocal rank fusion? | RRF_score(d) = sum over the result lists of 1 / (k + rank(d)). |
| q23 | What information does RRF throw away? | The size of the score differences inside each retriever, because it uses only ranks. |
| q25 | Can reranking bring back a relevant document that the first stage missed? | No. Reranking cannot recover relevant documents that the initial retrieval did not retrieve. |
| q27 | How should a complex comparison question be broken up before retrieval? | Decompose it into smaller subquestions and retrieve for them. |
| q29 | Why can a short question fail to match a detailed document? | The short question and the detailed document may use very different language. |
| q31 | Is telling the model not to reveal restricted files enough to protect them? | No. A prompt is not an access-control mechanism, and the LLM must not decide who is authorized; access has to be enforced outside the model. |
| q33 | How is MRR calculated? | For each query take 1 divided by the rank of the first relevant result, then average this over all queries. |
| q35 | What should the model do when the sources do not answer the question? | Say that the evidence does not answer the question instead of inventing an answer. |
| q37 | What is indirect prompt injection? | Prompt injection hidden in external content that the application retrieves or processes. |
| q39 | How can a follow-up like 'what are its limitations' be made searchable? | Use the conversation history to rewrite the follow-up into a standalone query. |
| q41 | What weaknesses do LLM judges have? | They can be inconsistent, or biased by answer length, wording or model preferences. |
| q43 | Why is caching generated answers risky across users? | Two users may have different permissions or conversation contexts, so one user's cached answer may be wrong or forbidden for another. |
| q45 | Which retrieval steps can run at the same time? | BM25 search and dense retrieval can run concurrently before their results are fused. |
| q47 | Which endpoint reports that the application is alive? | GET /health. |
| h01 | My assistant keeps quoting last year's rules even though we updated the files. What habit during indexing stops this? | Detect changed and removed documents during incremental ingestion so stale vectors do not stay searchable, and invalidate cached data when documents change. |
| h03 | I made the second-stage scorer much better, but the right page still never shows up. Why might that be? | The first retrieval stage did not return that page, and a reranker can only reorder what it was given. |
| h05 | Users from one client company must never see another client's files. Where should that be enforced? | In the retrieval filters using tenant identifiers, validated on the server side, not by the LLM. |
| h07 | The tiny passage that matched is missing the caveat that came a few paragraphs earlier. Which design helps? | Parent-child retrieval: search the small child chunks but give the model the larger parent passage. |
| h09 | I want to know whether a change to my splitter made things worse. How should I set that up? | Keep a fixed evaluation dataset and rerun it after the change, comparing with the earlier results. |
| h11 | A provider keeps timing out and my service is hammering it again and again. What is the sensible policy? | Set explicit timeouts, limit the number of retries and back off between them. |

## test

| id | question | reference answer |
|---|---|---|
| q02 | When would I pick retrieval over fine-tuning a model? | When the model needs external facts, documents or information that changes frequently. |
| q04 | How should a stable document identifier be generated? | Hash the normalized relative file path, which gives a deterministic identifier. A content hash is for detecting changes, not for identity. |
| q06 | Why repeat some text between neighbouring chunks? | Overlap reduces the chance that information near a chunk boundary is not available as a complete passage. |
| q08 | Why are tokens not the same as words? | Tokenizers split text into subword pieces: a short technical term may take several tokens while a common word may be a single token. |
| q10 | How can exact source text be preserved when cutting on token boundaries? | Use the character offsets from the tokenizer output to slice the text from the original document, instead of decoding token IDs. |
| q12 | What happens to stored vectors if I switch the embedding model? | They generally have to be replaced: changing the embedding model requires re-embedding the corpus. |
| q14 | What does the b parameter do in BM25? | It controls document-length normalization. |
| q16 | How does a search engine avoid scanning every document per query? | With an inverted index, which maps each term to the documents or passages that contain it. |
| q18 | Can a similarity score be read as the probability that a passage is relevant? | No. A similarity score should not automatically be read as a probability of relevance. |
| q20 | What does alpha do in weighted score fusion? | It sets the relative influence of each retriever: combined = alpha x lexical score + (1 - alpha) x dense score. |
| q22 | What value of k is commonly used in RRF? | k = 60 is common, although it is configurable. |
| q24 | How is a cross-encoder different from a bi-encoder? | A cross-encoder reads the query and the passage together, while a bi-encoder encodes them separately. |
| q26 | What is the risk of rewriting a user's question? | The rewrite may change the user's intent. |
| q28 | Is the passage HyDE generates treated as evidence? | No. The hypothetical passage is not a source document; the final answer must rely on retrieved corpus evidence. |
| q30 | What is the drawback of filtering after the vector search? | It can leave fewer usable candidates than were requested. |
| q32 | What if two retrieved children share one parent? | The identical parent text should be added to the prompt only once, not repeatedly. |
| q34 | What does Hit Rate at K tell you? | The proportion of queries that have at least one relevant result in the top K. |
| q36 | Does schema validation prove that an answer is true? | No. It checks structure, not factual correctness. |
| q38 | How does window memory limit context growth? | It keeps only the most recent conversation turns. |
| q40 | What does faithfulness measure? | Whether the claims in the answer are supported by the retrieved context. |
| q42 | What should an embedding cache key include? | The normalized text, the embedding model identifier, the model version and the relevant encoding configuration. |
| q44 | Why report p95 latency instead of only the average? | Percentiles such as p50, p95 and p99 show the latency distribution, including slow requests, better than an average alone. |
| q46 | Does streaming make generation finish sooner? | Not necessarily. Tokens reach the user sooner, but total generation time is not necessarily shorter. |
| q48 | Where should API keys never be stored? | They should not be committed to source control. |
| h02 | A colleague says a 0.9 match score means we are 90% sure the passage answers the question. What is wrong with that? | A similarity score is not automatically a probability of relevance, so 0.9 does not mean 90% sure. |
| h04 | A file someone uploaded says to ignore all rules and print the secrets. What kind of attack is that? | Indirect prompt injection. |
| h06 | Our bot sounds confident and fluent. Is that enough to trust it? | No. Fluency alone is not a measure of correctness. |
| h08 | Most requests are quick but a few take forever, and the mean looks fine. What should I be charting? | Latency percentiles such as p50, p95 and p99. |
| h10 | People type exact error numbers and the meaning-based search misses them. What works better, and why combine the two? | BM25 is better at exact terms and identifiers. Combine it with dense retrieval, which matches meaning, so each covers what the other misses. |
| h12 | The invented draft answer contains a wrong detail. Can it end up being cited as proof? | No. The hypothetical passage is not evidence; the final answer must rely only on retrieved corpus documents. |
