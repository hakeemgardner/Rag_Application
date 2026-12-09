# Data notes

Recorded from the source PDFs and the Chroma databases in `data/vector_stores/` on 8 December 2026. Counts are measured, not estimated.

## Rules this build actually follows

- Accepted uploads are PDF, TXT, DOCX, and CSV. Files are copied into `data/tmp/`, loaded, then the temp copies are deleted.
- Each file becomes LangChain documents (one document per PDF page). Those documents are split with a recursive character splitter: 1,600 characters, 200 overlap. Empty chunks are dropped.
- Embeddings are `gemini-embedding-001` (3,072 dimensions). The store folder also gets `rag_store.json` with `{"embedding_model": "gemini-embedding-001"}`. Opening a store fails if that file is missing or names a different model, so query embeddings stay in the same space as the index.
- Raw customer, billing, or grid records are not in this repository. Nothing here is a live utility feed, and no personal data is indexed.

## Utilities corpus (the project knowledge base)

Downloaded 8 December 2026 into `data/docs/utilities/`. All three are public documents published for customers by the regulator or the utility. They are indexed unchanged.

| File | Publisher | Document date | Pages | Chunks | Source URL |
| --- | --- | --- | ---: | ---: | --- |
| `JPS-Rate-Schedule-2023.pdf` | Jamaica Public Service Co. (approved by the OUR) | Effective 9 August 2023 | 4 | 35 | https://www.jpsco.com/wp-content/uploads/2023/10/JPS-RATE-SCHEDULE-2023-O-Full-Page-25.6x35cm.pdf |
| `OUR-JPS-Guaranteed-Standards-2014-2019.pdf` | Office of Utilities Regulation | Published 31 January 2018 | 2 | 5 | https://our.org.jm/wp-content/uploads/2021/04/jps_gs_2014-2019_reprinted_2018_jan_31_-_bleed.pdf |
| `OUR-Media-Release-GS-Amendments-2024-03-20.pdf` | Office of Utilities Regulation | 20 March 2024 | 2 | 4 | https://our.org.jm/wp-content/uploads/2024/03/Media-Release-OUR-Amends-JPS-and-NWC-Guaranteed-Standards.pdf |

Total: 8 pages, 44 chunks. Chunk length is 499 / 1,521 / 1,597 characters (min / average / max). The rate schedule is printed as a poster with several columns, so text extraction interleaves columns. Some chunks mix two rate classes, and table figures come out as bare numbers on separate lines. That is the main data-quality risk for tariff questions.

Things the corpus does not cover, so the assistant should refuse rather than guess:

- The monthly fuel charge, IPP charge, and foreign-exchange adjustment values. The schedule explains how they are calculated but gives no amounts.
- Water (NWC) tariffs. The media release mentions NWC compensation only.
- Outage schedules, account data, or anything after March 2024. Tariffs are revised every year, so the 2023 figures are dated and the answers must be shown with that date.

The store is built by `evaluate_utilities.py` (or from the app's **Create new** panel) as `data/vector_stores/JPS and OUR Utilities/`, using the same splitter and `gemini-embedding-001`.

## Saved sample stores

| Store | Chunks | Embedding size | Loadable in `app.py` | Source file recorded in the index |
| --- | ---: | ---: | --- | --- |
| Animals | 99 | 3,072 | Yes | `CVWP-Animals-of-All-Shapes-and-Sizes-Bundle.pdf` |
| Our Solar System | 61 | 3,072 | Yes | `Our-Solar-System-Book.pdf` |
| smoke_test_store | 46 | 64 | No | `2024-01-24-VirtualTryAll.pdf` (45) and `notes.txt` (1) |
| Vit_All_HF_Embeddings | 45 | 1,024 | No | `2024-01-24-VirtualTryAll.pdf` |

Only **Animals** and **Our Solar System** include `rag_store.json` for `gemini-embedding-001`. The other two stores cannot be opened by the current app. `smoke_test_store` is 64-dimensional, which is not a Gemini embedding. `Vit_All_HF_Embeddings` is 1,024-dimensional and its metadata path points at an older Hugging Face build on another machine (`C:\Users\alaed\...`).

## What each corpus is

**Animals (99 chunks, pages 0–98, 99 pages).**  
Children’s reader *Animals of All Shapes and Sizes — Types and Characteristics of Animals* (TextProject, author metadata: Jessie Thorsen). Chunks are short because each page has little text: shortest 162 characters, longest 631, average 245. Topics in the index include insects, mammals, pets, fish, birds, and reptiles. The PDF itself is not in the repo. The index still stores the path it was built from: `C:\Users\Hakeem\Desktop\New folder\RAG_chatabot_with_Langchain\data\tmp\`. TextProject marks the work as some rights reserved (2015). It is demo text, not utility data.

**Our Solar System (61 chunks, 46-page booklet, pages 1–45 represented).**  
Educational booklet on the Sun, planets, moons, and comets (Phoenix on Mars, Jupiter’s clouds, Saturn’s moons, Uranus and William Herschel, comet Hartley 2). Chunk length: shortest 239 characters, longest 1,596, average about 1,151. Some pages were split because they are longer than 1,600 characters. The PDF is not in the repo. Same temp-folder path as Animals. This is astronomy teaching material. It is not a solar-generation or grid dataset, even though the store name contains “Solar”.

**Virtual try-on paper (two stores).**  
`data/docs/2024-01-24-VirtualTryAll.pdf` (about 6.3 MB, file timestamp 29 November 2026) is the paper *Diffuse to Choose: Enriching Image Conditioned Inpainting in Latent Diffusion Models for Virtual Try-All*. The smoke-test store has 45 chunks from that PDF plus one short `notes.txt` chunk. `Vit_All_HF_Embeddings` has 45 chunks from the same paper. Chunks run up to the 1,600-character cap (average about 1,130–1,160). The paper is a computer-vision article (Stable Diffusion, inpainting, virtual try-on). It is not energy or water utility data.

Screenshots and a RAG diagram live under `data/docs/` and are not part of the searchable index.

## Chunking behaviour that affects answers

The splitter does not join pages before splitting. A short page stays one chunk. A long page becomes several chunks with 200 characters of overlap. Retrieval returns six chunks, so a short-page corpus (Animals) can cover six pages, while a long-page corpus can return several pieces of the same page.

Source metadata kept for citations is the file name and the PDF page. The chat shows a 1-based page label when the loader stored `page` or `page_label`.

## Keeping the stores separate

The utilities documents live only in **JPS and OUR Utilities**. Do not add them to Animals or Our Solar System, and do not open the 64-d or 1,024-d stores with `gemini-embedding-001`. To extend the assistant, add documents with a known publisher and date (for example the NWC tariff schedule or a newer JPS rate schedule), record them in the table above, and build a new store.
