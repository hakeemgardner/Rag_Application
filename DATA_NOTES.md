# Data notes

All figures below were measured from the source PDFs and the Chroma databases on 8 December 2026.

## Data rules

- Only public documents published for customers by the regulator (OUR) or the utility (JPS) are indexed. No customer, billing, meter, or grid records are used, and no personal data is stored.
- Documents are indexed unchanged. Nothing is edited, summarised, or translated before indexing.
- Every document is recorded with its publisher, date, and source URL, so any answer can be traced back to the original.
- Each knowledge base is tied to one embedding model (`gemini-embedding-001`) through `rag_store.json`. The app refuses to search a store built with a different model.

## Utilities corpus

Downloaded 8 December 2026 into `data/docs/utilities/`.

| File                                             | Publisher                                       | Document date             | Pages | Chunks | Source URL                                                                                                  |
| ------------------------------------------------ | ----------------------------------------------- | ------------------------- | ----: | -----: | ----------------------------------------------------------------------------------------------------------- |
| `JPS-Rate-Schedule-2023.pdf`                     | Jamaica Public Service Co., approved by the OUR | Effective 9 August 2023   |     4 |     35 | https://www.jpsco.com/wp-content/uploads/2023/10/JPS-RATE-SCHEDULE-2023-O-Full-Page-25.6x35cm.pdf           |
| `OUR-JPS-Guaranteed-Standards-2014-2019.pdf`     | Office of Utilities Regulation                  | Published 31 January 2018 |     2 |      5 | https://our.org.jm/wp-content/uploads/2021/04/jps_gs_2014-2019_reprinted_2018_jan_31_-_bleed.pdf            |
| `OUR-Media-Release-GS-Amendments-2024-03-20.pdf` | Office of Utilities Regulation                  | 20 March 2024             |     2 |      4 | https://our.org.jm/wp-content/uploads/2024/03/Media-Release-OUR-Amends-JPS-and-NWC-Guaranteed-Standards.pdf |
| **Total**                                        |                                                 |                           | **8** | **44** |                                                                                                             |

Chunk length is 499 / 1,521 / 1,597 characters (minimum / average / maximum).

### What the corpus covers

- **Tariffs (rate schedule):** customer, energy, demand and IPP charges for Rate 10 (residential), Rate 20 (general service), Rate 40 and Rate 50 (power service), Rate 60 (streetlights and traffic signals), Rate 70 (medium voltage), the two standby classes, and EV charging. It also covers prepaid rates, time-of-use hours, the J$155 = US$1 base exchange rate, the $1,650 reconnection fee, and how the fuel charge, foreign-exchange adjustment and annual adjustment are calculated.
- **Service standards (Guaranteed Standards leaflet):** EGS 1–15, covering connections, emergency response, first bill, complaints, reconnection, estimated bills, meter replacement and changes, wrongful disconnection, and compensation. It also gives compensation amounts and the 132-working-day claim window.
- **2024 changes (media release):** JPS post-paid standards reduced from 17 to 14, the new prepaid standards EPMS 3 and EPMS 4, the new residential compensation basis (20% of the average residential bill), and the NWC compensation changes.

### What the corpus does not cover

- Monthly fuel charge, IPP charge, and foreign-exchange adjustment amounts. The schedule explains how they are calculated but gives no values.
- NWC water and sewerage tariffs.
- Outage schedules, account information, and anything published after March 2024.

Questions in these areas are outside the knowledge base, and the answer prompt tells the model to say it does not know.

### Data quality

- **Column interleaving.** The rate schedule is a multi-column poster, so the extracted text interleaves columns. Some chunks contain the end of one rate class and the start of another. Figures written in the paragraph text (for example "monthly contribution of $1,286.87" under Rate 20) stay next to their labels. Figures that only appear in tables, such as the Rate 10 consumption bands, come out as bare numbers on separate lines.
- **Dated figures.** The 2023 tariffs are adjusted every year, so answers reflect the document as of 9 August 2023, not current prices. Each answer cites its source document, so the date is visible.
- **Old and new standards side by side.** The 2014–2019 Guaranteed Standards and the 2024 amendments are both indexed. A question about compensation can therefore retrieve both the old rule (equal to the reconnection fee) and the new one (20% of the average bill). The release states that the new rules take effect after the next five-year tariff review.

## Processing

1. Each PDF is loaded with PyPDF, one document per page, keeping the file name and page number as metadata.
2. Pages are split with a recursive character splitter (1,600 characters, 200 overlap). Empty chunks are dropped. Pages are not joined, so chunks never cross a page boundary and every chunk cites one page.
3. Chunks are embedded with `gemini-embedding-001` (3,072 dimensions) and stored in Chroma with their metadata.
4. The chat shows the file name and a 1-based page number for every retrieved chunk.

## Other stores in `data/vector_stores/`

These were used to test the pipeline before the utilities corpus was added. They are not part of the utilities assistant.

| Store                 | Chunks | Embedding size | Opens in `app.py` | Content                                                             |
| --------------------- | -----: | -------------: | ----------------- | ------------------------------------------------------------------- |
| Animals               |     99 |          3,072 | Yes               | Children's reader _Animals of All Shapes and Sizes_ (TextProject)   |
| Our Solar System      |     61 |          3,072 | Yes               | Educational astronomy booklet. Not solar-generation data.           |
| smoke_test_store      |     46 |             64 | No                | Virtual try-on research paper plus a one-line `notes.txt` test file |
| Vit_All_HF_Embeddings |     45 |          1,024 | No                | The same virtual try-on paper, embedded with a Hugging Face model   |

The two stores with 64- and 1,024-dimension embeddings cannot be searched with Gemini's 3,072-dimension embeddings, so the app's model check rejects them.
