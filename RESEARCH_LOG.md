# Research log

This log lists decisions and dates that can be checked in the project folder or in git. It does not reconstruct weekly seminar notes that were never stored here. Add those rows yourselves if the group kept them elsewhere.

Git history on `main`:

| Commit | Date | Author on the commit | Message |
| --- | --- | --- | --- |
| `59c51f1` | 2026-12-04 | Hakeem Gardner | Initial commit |
| `2f0bc69` | 2026-12-05 | Hakeem | Add the Streamlit RAG chatbot so the app, notebook, and sample stores can be run from the repo. |

Remote: https://github.com/hakeemgardner/Rag_Application.git (`main` matches that remote as of this log).

## 13–28 November 2026 — course window, nothing stored in git

The brief opened on 13 November 2026 (project launch) and the proof-of-concept pitch was 17 November 2026. This repository has no commit, issue, or note from those days, and it does not name Projects A–G or a utility problem statement. If the group pitched a brief, that pitch is not in this folder.

## 29 November 2026 — notebook and sample document on disk

File timestamps on `RAG_notebook.ipynb`, `data/docs/2024-01-24-VirtualTryAll.pdf`, the screenshots, and the earlier README are 29 November 2026. The notebook is the component walkthrough (loaders, splitter, Chroma, conversational chain). The PDF in `data/docs/` is the virtual try-on paper later indexed as `Vit_All_HF_Embeddings` and `smoke_test_store`. That store’s internal path still points at another user’s machine (`C:\Users\alaed\...`), so it was carried over from the public sample project rather than built as a utilities corpus.

## 4 December 2026 — feature-complete app file

`app.py` (10:02) and `requirements.txt` (09:27) are timestamped 4 December 2026, the course feature-complete date. `app.py` is the system that is actually specified:

- One provider: Google Gemini chat plus `gemini-embedding-001`.
- Persistent Chroma under `data/vector_stores/`, with `rag_store.json` so a store cannot be searched with a different embedding model.
- Chunk size 1,600, overlap 200, similarity search, k = 6.
- Conversational retrieval: a low-temperature rewrite of the follow-up question, then an answer constrained to the retrieved context and the selected language.
- Streamlit UI: create or open a store, chat, source chips, and a short status summary.
- Answer temperature and top-p are user sliders. The rewrite step stays at temperature 0.1.

The same day, commit `59c51f1` created the git repository.

## 5 December 2026 — published to GitHub

Commit `2f0bc69` added the app, notebook, requirements, Streamlit theme, README, sample documents, and Chroma stores, and pushed them to `origin/main`. The committed entry-point name was `RAG_app.py`. It was renamed to `app.py` in the 8 December commit.

## 8 December 2026 — checks on the sample stores

The four SQLite stores were inspected and the lexical checks in `EVALUATION_RESULTS.md` were run. Findings that change how the demo should be shown:

- Demo only **Animals** or **Our Solar System**. The other two stores are the wrong embedding size and the app is written to reject them.
- Both loadable stores are general educational PDFs. A search for `jamaica` and `kilowatt` returns no chunks. The system cannot support a utilities answer until a utilities corpus is ingested.
- Animals chunks average 245 characters because the reader is one short page per chunk. Six retrieved chunks cover little text. Our Solar System chunks average about 1,150 characters and are a fairer demo of the splitter.

## 8 December 2026 — utilities corpus and question-set evaluation

Problem chosen: Jamaican electricity customers have no quick way to check tariff figures or their Guaranteed Standards rights. Those rules are spread across regulator PDFs written for lawyers and accountants, and a chatbot that answers from them with page citations is a fit for the existing RAG pipeline.

Sources considered (all public, found by web search on 8 December 2026):

| Source | Decision | Reason |
| --- | --- | --- |
| JPS Rate Schedules 2023 (jpsco.com) | Used | Latest full schedule found. It lists every rate class, charge, and the reconnection fee. |
| OUR JPS Guaranteed Standards 2014–2019 leaflet (our.org.jm) | Used | Short, customer-facing, and lists EGS 1–15 with time limits and compensation. |
| OUR media release, 20 March 2024 (our.org.jm) | Used | Records the planned changes to the standards (prepaid standards EPMS 3 and EPMS 4, the new compensation basis), so the assistant can contrast old and new rules. |
| OUR 2023 Annual Tariff Review Determination Notice | Not used | 210 pages of rate-making analysis. It would bury customer questions under regulatory detail and slow a demo-sized index. |
| OUR 2019–2024 Rate Review Determination Notice | Not used | Same reason, and older. |
| JPS rate schedules 2021 and 2022–2023 | Not used | Superseded by the 2023 schedule. Mixing years would let the model quote an old price. |

Findings while preparing the data:

- The rate schedule is a multi-column poster, so extracted text interleaves columns. Most tariff figures still sit next to their labels (for example "$1,286.87" in the Rate 20 paragraph). Table-only figures, such as the Rate 10 energy-charge bands, come out as bare numbers and are harder to answer from.
- The fuel charge is described but never given as an amount. A question asking for one is a useful refusal test.
- 8 pages became 44 chunks. Chunks are near the 1,600-character cap, so the six retrieved chunks cover roughly 9,000 characters, about a fifth of the corpus.

Built `evaluate_utilities.py` with 15 questions whose answers were written down from the PDF text first. The scores are in `EVALUATION_RESULTS.md`.

## Open items before the 11 December feature freeze

1. Write the group name, member names, and project letter (A–G) in the README table.
2. Complete `CONTRIBUTION_LOG.md` for every member. Git only records one author.
3. Use **JPS and OUR Utilities** for the symposium demo, not the animals or try-on stores.
4. Possible extension: add the NWC tariff schedule so water questions stop being refusals.
