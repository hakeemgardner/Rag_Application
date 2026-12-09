# Research log

Dated record of decisions and findings. Each entry can be checked against the project files or the git history of https://github.com/hakeemgardner/Rag_Application.

| Commit | Date | Author | Message |
| --- | --- | --- | --- |
| `59c51f1` | 2026-12-04 | Hakeem Gardner | Initial commit |
| `2f0bc69` | 2026-12-05 | Hakeem Gardner | Add the Streamlit RAG chatbot so the app, notebook, and sample stores can be run from the repo. |
| `deb57c4` | 2026-12-08 | Hakeem Gardner | Add JPS/OUR utilities corpus, evaluation script, and submission docs; rename RAG_app.py to app.py |

## 13 November 2026 — project launch

The project brief opened. The pitch was due on 17 November.

## 29 November 2026 — pipeline prototype

A notebook was built to walk through each RAG component outside a user interface: document loaders, text splitter, Chroma vector store, retriever, and the conversational retrieval chain. Testing used a computer-vision research paper (`data/docs/2024-01-24-VirtualTryAll.pdf`) and short sample texts. The architecture diagram and interface screenshots in `data/docs/` date from this stage.

Findings:

- A store embedded with one model cannot be searched with another. A 1,024-dimension Hugging Face store and a 64-dimension test store both fail against 3,072-dimension Gemini query vectors.
- Decision: record the embedding model with every store and refuse to open a store whose model does not match.

## 4 December 2026 — feature-complete application

`app.py` and `requirements.txt` were completed. Design decisions:

| Decision | Choice | Reason |
| --- | --- | --- |
| Provider | Google Gemini only, for both chat and embeddings | One API key and one embedding space. Removes the mismatched-store problem found on 29 November. |
| Embeddings | `gemini-embedding-001`, 3,072 dimensions | Same model at index time and query time, enforced through `rag_store.json` |
| Chunking | 1,600 characters, 200 overlap, never across page boundaries | Large enough to keep a tariff paragraph together. Single-page chunks keep page citations exact. |
| Retrieval | Similarity search, k = 6 | Enough context for multi-part questions without crowding the prompt |
| Follow-ups | Question rewritten at temperature 0.1 using the chat history | Lets "is that automatic?" be searched as a full question |
| Grounding | Prompt requires answers from the retrieved context only, or "I don't know" | A utility assistant must not invent tariffs or legal entitlements |
| Transparency | Source file and page shown with every answer | Customers and agents can check the claim against the original document |

The pipeline was checked on two educational PDFs (the Animals and Our Solar System stores, with 99 and 61 chunks). Short-page documents produced chunks averaging 245 characters, against about 1,150 for longer pages. That confirmed the splitter keeps whole short pages and splits long ones with overlap.

## 5 December 2026 — published to GitHub

The application, notebook, requirements, theme, documentation, and sample stores were pushed to `main` (commit `2f0bc69`).

## 8 December 2026 — utilities knowledge base

**Problem statement.** Jamaican electricity customers cannot easily check what they are charged, or what compensation they are owed when JPS misses a service standard. The rules exist, but only in regulator PDFs. A grounded chatbot that answers from those PDFs with page citations makes them usable by a customer or a call-centre agent.

**Sources reviewed** (public documents found on jpsco.com and our.org.jm):

| Source | Decision | Reason |
| --- | --- | --- |
| JPS Rate Schedules 2023 | Used | Most recent complete schedule found. It covers every rate class, prepaid rates, time-of-use hours, and the reconnection fee. |
| OUR JPS Guaranteed Standards 2014–2019 leaflet | Used | Written for customers. It lists EGS 1–15 with time limits and compensation. |
| OUR media release, 20 March 2024 | Used | Records the amended standards (EPMS 3 and EPMS 4, the new compensation basis), so old and new rules can be compared. |
| OUR 2023 Annual Tariff Review Determination Notice (210 pages) | Not used | Rate-making analysis for the regulator, not customers. It would crowd customer answers out of the top-6 results. |
| OUR 2019–2024 Rate Review Determination Notice | Not used | Same reason, and older |
| JPS Rate Schedules 2021 and 2022–2023 | Not used | Replaced by the 2023 schedule. Mixing years would let the model quote an outdated price. |

**Data findings:**

- The 8 pages produced 44 chunks: 35 from the rate schedule, 5 from the standards leaflet, and 4 from the media release.
- The rate schedule's poster layout interleaves columns when the text is extracted. Figures in paragraph text stay next to their labels, but table-only figures come out as bare numbers.
- The fuel charge, IPP charge, and foreign-exchange adjustment are explained but never given as amounts. Questions asking for them are used as out-of-scope tests.
- Both the 2014–2019 standards and the 2024 amendments are indexed. Answers about compensation can draw on either, and the release says when the new rules apply.

**Evaluation.** A 16-question test set was written from the PDF text: 11 factual questions, one two-turn follow-up, and 3 out-of-scope questions. On a keyword (TF-IDF) retrieval baseline, the answer passage was in the top 6 for all 13 answerable questions, and first for 11 of them. None of the 3 out-of-scope questions has an answer in the corpus. Full results are in `EVALUATION_RESULTS.md`.

**Other changes.** `RAG_app.py` was renamed to `app.py`, and the data notes, evaluation results, research log, and contribution log were written.

## Conclusions

- RAG suits this problem: the answers already exist in authoritative documents, they change every year, and they must be quoted, not paraphrased from memory. Updating the assistant means replacing a PDF, not retraining a model.
- Citations and grounded refusals matter more than fluent wording here. A wrong tariff or an invented entitlement is worse than "I don't know".
- The largest remaining weakness is table extraction from the poster-format rate schedule.
- Natural next steps: add the NWC water tariff schedule, add each new annual JPS rate schedule as it is published, and extract the tariff tables more cleanly.
