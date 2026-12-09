# RAG Chatbot — Smart Caribbean Utilities group project

Utility customer-information assistant, built as a document question-answering proof of concept. Jamaican electricity customers have to dig through long regulator documents to learn what they are charged and what JPS owes them when service standards are missed. This app indexes those public documents (the 2023 JPS rate schedule and the Office of Utilities Regulation's Guaranteed Standards material) and answers plain-language questions from them, with the source file and page shown under every answer so the claim can be checked.

Any PDF, TXT, DOCX, or CSV file can be indexed the same way: the app splits and embeds the files in a local Chroma store, and Google Gemini answers from the retrieved chunks only.

**Repository:** https://github.com/hakeemgardner/Rag_Application

**Fill in before you submit**

| Item                 | Value                                                                        |
| -------------------- | ---------------------------------------------------------------------------- |
| Group name           | Group 18                                                                     |
| Members (full names) | Hakeem Gardner, Marcelle Morris, Dashawn Lynch, Leonardo Brown, Shemar Allen |
| Project (A–G)        |                                                                              |
| GitHub               | https://github.com/hakeemgardner/Rag_Application                             |

The utilities knowledge base is **JPS and OUR Utilities**: three public PDFs in `data/docs/utilities/` (44 chunks). The older sample stores (an animals reader, a solar-system booklet, and a virtual try-on paper) are kept only as pipeline tests. See `DATA_NOTES.md`.

## What the app does

1. The sidebar takes a Google API key, a Gemini chat model, temperature, top-p, and the answer language.
2. **Create new** writes the uploads to a temp folder, loads them, splits them, embeds them with `gemini-embedding-001`, and saves a Chroma store under `data/vector_stores/<name>/`.
3. **Open saved** reloads a store that was built with that same embedding model.
4. A question is rewritten as a standalone query using the chat history, the six most similar chunks are retrieved, and Gemini is instructed to answer only from that context, in the selected language.
5. The chat shows the answer and the source file and page for each retrieved chunk.

Fixed settings in `app.py`:

| Setting      | Value                                        |
| ------------ | -------------------------------------------- |
| Chat models  | `gemini-3.5-flash`, `gemini-3.1-pro-preview` |
| Embeddings   | `gemini-embedding-001`                       |
| Retriever    | similarity search, top 6 chunks              |
| Splitter     | 1,600 characters, 200 overlap                |
| Vector store | Chroma, persisted on disk                    |
| Chain        | conversational retrieval with chat memory    |
| UI           | Streamlit (`app.py`)                         |

`RAG_notebook.ipynb` walks through the same pipeline outside the UI. `evaluate_utilities.py` scores it on the utilities corpus.

The interface and pipeline follow the public LangChain RAG chatbot pattern published by Ala Grine (Medium, 2024). This copy keeps a single provider, Google Gemini, and the Streamlit layout in `app.py`.

## Run it

Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Put the key in the sidebar, or set `GOOGLE_API_KEY` before you start. Open **JPS and OUR Utilities** for the utilities demo (or create a new store from the three PDFs in `data/docs/utilities/`). **Animals** and **Our Solar System** also open. **Vit_All_HF_Embeddings** and **smoke_test_store** were built with other embedding sizes and the app will refuse them. Details are in `DATA_NOTES.md`.

Example questions for the demo:

- What is the monthly customer charge for Rate 20 general service customers?
- Within how many hours must JPS respond to emergency calls?
- Under the 2024 amendments, how soon must prepaid electricity be available after a top-up?

## Evaluate it

```powershell
$env:GOOGLE_API_KEY = "<your key>"
python evaluate_utilities.py
```

The script builds the **JPS and OUR Utilities** store if it does not exist yet, runs 15 fixed questions through the same chain the app uses (12 factual turns including one follow-up, and 3 questions the documents cannot answer), and writes `evaluation/utilities_eval_results.md` and `.json`. Scores are summarised in `EVALUATION_RESULTS.md`.

## Files to upload with the submission

| File                    | Contents                                                                   |
| ----------------------- | -------------------------------------------------------------------------- |
| `README.md`             | This file                                                                  |
| `DATA_NOTES.md`         | What was indexed, where it came from, and what can be loaded               |
| `EVALUATION_RESULTS.md` | Index measurements and the utilities question-set scores (8 December 2026) |
| `RESEARCH_LOG.md`       | Decisions and dates that are visible in the project files and git history  |
| `CONTRIBUTION_LOG.md`   | Work attributed by the git history, plus rows for the rest of the group    |

Slides (PDF) are not in this repository.
