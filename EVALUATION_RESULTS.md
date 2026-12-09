# Evaluation results

Date of measurement: 8 December 2026.

## 0. Utilities question set (the main result)

**Method.** `evaluate_utilities.py` builds the **JPS and OUR Utilities** store (44 chunks, see `DATA_NOTES.md`) and sends 15 fixed questions through the same `ConversationalRetrievalChain` that `app.py` builds: question rewrite, similarity search with k = 6, and the "answer only from the context" prompt. Settings are the app defaults: `gemini-3.5-flash`, temperature 0.5, top-p 0.95, embeddings `gemini-embedding-001`. Every question has its answer written down in advance from the PDF text:

- **11 single factual questions** (F1–F11). These cover tariff figures, time-of-use hours, the reconnection fee, Guaranteed Standards response times and compensation, and the 2024 amendments.
- **1 two-turn conversation** (C1 then C2). The follow-up says "that standard" instead of naming EGS 9, which tests the question-rewrite step.
- **3 questions the corpus cannot answer** (R1–R3): an NWC water tariff, an outage schedule, and a fuel charge for a specific month.

**Scoring** is automatic and strict, so it can be rerun:

- *Retrieval hit:* one of the six returned chunks comes from the expected PDF and contains the passage that holds the fact.
- *Correct answer:* every expected value (for example `1,286.87`, or both `6:00 p.m.` and `10:00 p.m.`) appears in the answer.
- *Refusal:* the answer says it does not know, or that the information is not in the documents.

**Results:** RESULTS_PENDING

Full answers and their cited pages are in `evaluation/utilities_eval_results.md`.

The sections below are the earlier checks on the sample stores, made without calling Gemini.

## 1. Index statistics

| Store | Chunks | Dimensions | Characters per chunk (min / avg / max) | Distinct PDF pages in metadata |
| --- | ---: | ---: | --- | --- |
| Animals | 99 | 3,072 | 162 / 245 / 631 | 99 (pages 0–98) |
| Our Solar System | 61 | 3,072 | 239 / 1,151 / 1,596 | 44 |
| smoke_test_store | 46 | 64 | 16 / 1,132 / 1,600 | 18 |
| Vit_All_HF_Embeddings | 45 | 1,024 | 63 / 1,156 / 1,600 | 18 |

`gemini-embedding-001` produces 3,072-dimensional vectors. Only Animals and Our Solar System match that size and carry `rag_store.json`. The app’s open-store check rejects the other two, which is the correct guard: searching a 64-d or 1,024-d index with a 3,072-d query would not be a valid similarity search.

## 2. Retrieval settings under test

The running app does not use the lexical index below. It embeds the standalone question and takes the 6 nearest chunks (`search_type="similarity"`, `k=6`). The answer prompt tells the model to use only that context and to say it does not know when the answer is absent. Source file and page are returned with the answer (`return_source_documents=True`).

Those controls were read from `app.py`. They were not scored against human judgements in this pass.

## 3. Lexical spot check (saved text, not the Gemini retriever)

Chroma’s full-text table was searched for words that the source text is known to contain, plus two out-of-corpus words. A hit means at least one stored chunk contains the word. It does not mean the embedding retriever would rank that chunk in the top 6, and it does not mean Gemini would state the fact correctly.

| Store | Check | Search term | Chunks containing the term |
| --- | --- | --- | ---: |
| Animals | Insects are in the reader | insect | 19 |
| Animals | Mammals are in the reader | mammal | 42 |
| Animals | Feathers (birds) are in the reader | feather | 5 |
| Animals | Utility term not in this corpus | jamaica | 0 |
| Our Solar System | Uranus discovery | Herschel | 1 |
| Our Solar System | Mars water lander | Phoenix | 3 |
| Our Solar System | Saturn moons | Titan | 5 |
| Our Solar System | Jupiter | Jupiter | 11 |
| Our Solar System | Utility term not in this corpus | kilowatt | 0 |
| smoke_test_store | Paper backbone | Stable Diffusion | 10 |
| smoke_test_store | Try-on wording | try | 19 |

In-corpus terms were present. The two utility terms were absent, which matches the data notes: these stores cannot answer a Caribbean electricity or water question from their own text. The grounded prompt is written to refuse that case. That refusal was not executed against Gemini in this measurement.

## 4. Limits of this evaluation

- 15 questions is a small set. One wrong answer moves the score by about 8 percentage points.
- Keyword scoring can mark a correct answer wrong if the model rewords a number (for example "five p.m."). It cannot catch an answer that quotes the right figure but attaches it to the wrong rate class. A person should still read `evaluation/utilities_eval_results.md`.
- Temperature 0.5 means a rerun can word answers differently. Record the run date with any score you quote.
- The 2023 rate schedule is out of date. A correct answer here means "faithful to the document", not "the price customers pay today".
