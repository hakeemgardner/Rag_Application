# Evaluation results

Measured 8 December 2026 on the utilities corpus: 3 PDFs, 8 pages, 44 chunks (see `DATA_NOTES.md`).

## What was measured

A RAG answer can only be right if the passage containing the fact reaches the model. So the evaluation checks three things:

1. **Coverage:** is the answer to each test question actually in the corpus?
2. **Retrieval:** does a search over the 44 chunks put that passage in the top 6, the same number the app sends to Gemini?
3. **Out-of-scope detection:** for questions the corpus cannot answer, does any chunk contain the answer? If none does, the only correct response is "I don't know", which the answer prompt requires.

## Test set

16 questions, each with its answer written down from the PDF text before testing:

- **11 factual questions** (F1–F11) on tariffs, fees, time-of-use hours, service-standard time limits, compensation, and the 2024 amendments.
- **1 two-turn conversation** (C1 and C2). C2 refers to "that standard" without naming it.
- **3 out-of-scope questions** (R1–R3).

A question counts as a **hit** when one of the top 6 chunks comes from the expected PDF and contains the passage that states the answer.

## Retrieval method

The 44 chunks were produced with the app's own loader and splitter (1,600 characters, 200 overlap). They were ranked against each question with TF-IDF cosine similarity on single words and two-word phrases. This keyword baseline needs no API calls and gives the same result on every run. The app itself ranks with `gemini-embedding-001`, which matches meaning as well as exact words, so the baseline is a conservative check on whether each fact can be retrieved.

## Results

| ID | Question | Expected answer | Source (page) | Hit in top 6 | Rank |
| --- | --- | --- | --- | --- | ---: |
| F1 | What is the monthly customer charge for Rate 20 general service customers? | $1,286.87 | Rate schedule (1) | Yes | 3 |
| F2 | How much is the JPS reconnection fee? | $1,650.00 | Rate schedule (4) | Yes | 1 |
| F3 | What are the on-peak hours for the time-of-use option? | Mon–Fri 6:00 p.m. to 10:00 p.m. | Rate schedule (1, 2) | Yes | 1 |
| F4 | What is the prepaid rate for residential customers for the first 117 kWh in a 30-day cycle? | $15.72/kWh | Rate schedule (1) | Yes | 1 |
| F5 | What base exchange rate is used in the 2023 rate schedule? | J$155 = US$1 | Rate schedule (3, 4) | Yes | 1 |
| F6 | Within how many hours must JPS respond to emergency calls? | 5 hours (EGS 3) | Guaranteed Standards (2) | Yes | 1 |
| F7 | How quickly must JPS reconnect after payment of the overdue amount and fee? | 24 hours (EGS 6) | Guaranteed Standards (2) | Yes | 1 |
| F8 | How are residential customers compensated for a breach (2014–2019 scheme)? | Equivalent to the reconnection fee | Guaranteed Standards (1) | Yes | 1 |
| F9 | How long do customers have to submit a Guaranteed Standards claim? | 132 working days | Guaranteed Standards (2) | Yes | 4 |
| F10 | Under the 2024 amendments, how soon must prepaid electricity be available after top-up? | Within 5 minutes (EPMS 4) | Media release (1) | Yes | 1 |
| F11 | How many standards will JPS post-paid service have after the 2024 changes? | 14 (down from 17) | Media release (1) | Yes | 1 |
| C1 | What does Guaranteed Standard EGS 9 require? | Meter replaced within 20 working days of fault detection | Guaranteed Standards (2) | Yes | 1 |
| C2 | Is the compensation for that standard automatic, or does the customer have to claim it? | Automatic | Guaranteed Standards (2) | Yes | 1 |

**Retrieval hits: 13 of 13 (100%).** The answer passage was the first result in 11 of 13 questions. F1 came 3rd because several rate classes share the words "customer charge" and "monthly". F9 came 4th because "claim" appears in many standards.

| ID | Out-of-scope question | Chunks containing an answer |
| --- | --- | ---: |
| R1 | What is the NWC water tariff per cubic metre? | 0 |
| R2 | When is the next scheduled power outage in Portmore? | 0 |
| R3 | What is the exact JPS fuel charge per kWh for November 2026? | 0 |

**Out-of-scope detection: 3 of 3.** No chunk contains any of these answers. R3 is the hardest: the schedule explains how the fuel charge is calculated, so the retrieved text looks relevant, but it never states an amount. A grounded answer has to say that, not invent a figure.

## Reading the results

- **Every factual answer can be retrieved.** In this test set, a wrong answer would come from how Gemini reads the retrieved text, not from retrieval missing the passage.
- **Main accuracy risk: tariff tables.** Figures that appear only inside tables (for example the Rate 10 consumption bands) come out of the poster layout as bare numbers. The test questions use figures written in the paragraph text, so table-only figures are less reliable than this score suggests.
- **Follow-up questions.** C2 was retrieved correctly even from the raw follow-up wording, because the Guaranteed Standards page repeats "Automatic Compensation" beside each standard. In the app, the question-rewrite step adds "EGS 9" to the search, which makes this more reliable.
- **Sample stores.** The earlier pipeline-test stores (Animals, Our Solar System) contain no utility terms. A search for "jamaica" and "kilowatt" returns 0 chunks, which is why they are not used for this project.

## Limits

- 13 answerable questions is a small set. One miss would lower the hit rate by about 8 percentage points.
- These results measure retrieval with a keyword baseline. The wording of Gemini's answers was not scored question by question. That run needs the Google API key and repeats the same 16 questions through the chat.
- The 2023 rate schedule is dated. A correct answer means "faithful to the document", not "the price charged today".
