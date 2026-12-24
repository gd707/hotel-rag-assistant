# Hotel Operations Knowledge Assistant (RAG)

A Streamlit chatbot for the **fictional Grand Horizon Hotel** chain (Chennai, Bangalore, Mumbai). It answers
guest and employee questions **only from approved hotel documents**, cites the source file and page, keeps
properties separate, and stops guests from reaching internal employee SOPs.

> All hotel names, prices, timings and policies are **synthetic sample data** created for a student assignment.

---

## Features

| Area | What is implemented |
|---|---|
| Ingestion | PDF, DOCX, TXT; text + tables + page numbers; empty / corrupt / unsupported files reported, not crashed; duplicate chunks skipped |
| Chunking | Recursive splitter, 800 characters, 150 overlap; every chunk carries `hotel_id`, `doc_type`, `source`, `page`, `access_level` and a header naming the hotel and document |
| Vector store | ChromaDB, persisted in `vector_db/`, reloaded automatically on the next run |
| Retrieval | Semantic search, top 5 (3 per property in compare mode); property + role filter applied **inside** the vector query |
| Generation | Gemini; answers only from retrieved context, cites `[Source n]`, says "not available" when the answer is missing |
| Multi-property | Chennai, Bangalore, Mumbai kept separate; a "Compare all properties" mode searches each property separately so data never mixes |
| Access control | Guests never retrieve `access_level=employee` chunks (3 layers, see below) |
| Conversation memory | Last 6 messages resolve follow-ups ("And checkout?") via query rewriting, without bypassing role or property limits |
| Cost guards | Greetings, other-property questions and clearly unrelated questions are answered by code, with no LLM call |
| UI | Property selector, Guest/Employee role, document upload (employee only) with ingestion status, chat history, sources panel, clear chat, error messages |
| Evaluation | 24 documented test questions, automatic retrieval check, results in `evaluation/results.csv` |

---

## Architecture

![Architecture diagram](docs/architecture.png)

The same flow in text (Mermaid, renders on GitHub):

```mermaid
flowchart TD
    subgraph A[Ingestion]
        D[PDF / DOCX / TXT in data/] --> L[Document loader<br/>PyMuPDF, python-docx]
        L --> M[Metadata<br/>hotel_id, doc_type, access_level]
        M --> S[Recursive splitter<br/>800 / 150]
        S --> E[Embeddings<br/>all-MiniLM-L6-v2]
        E --> C[(ChromaDB<br/>vector_db/)]
    end
    subgraph B[Query]
        U[Streamlit UI<br/>property + role] --> G[Code guards<br/>greeting, other-property]
        G --> R[Query rewriting<br/>follow-ups only]
        R --> Q[Embed query]
        Q --> F{{Access filter<br/>role + property}}
        F --> V[Vector search top-5]
        C -.-> V
        V --> K[Safety checks<br/>access re-check, distance <= 0.92]
        K --> X[Gemini<br/>grounded prompt]
        K -.too far.-> N[Not available<br/>LLM skipped]
        X --> O[Answer + sources]
    end
```

### How a question is answered

1. **UI**: the user picks a property and a role. Both travel with every question.
2. **Code guards**: "hi" / "thanks" get a fixed reply. If the question names a *different* property than the selected one, the app asks the user to switch the selector. Neither case calls the API.
3. **Query rewriting**: only for follow-ups ("And checkout?", "What are its timings?"). Gemini rewrites them into a standalone search query using the last few messages. The result is only a search string; it never changes the access filters.
4. **Retrieval**: the query is embedded and ChromaDB is searched with a filter `access_level IN (role's levels) AND hotel_id IN (selected property, "all")`. In compare mode each property is searched separately.
5. **Safety checks**: each returned chunk is re-checked for role and property. If even the best chunk is farther than 0.92 (cosine distance), the question is clearly unrelated and the LLM is skipped. Borderline questions still go to Gemini, whose prompt answers "not available".
6. **Generation**: the prompt contains only the retrieved chunks and strict rules (answer only from context, cite sources, never invent prices or policies, say "not available" otherwise).
7. **Display**: the answer is shown with a Sources panel (file, page, distance, text preview). The chat is cleared whenever role or property changes.

---

## Technology choices and why

| Component | Choice | Why |
|---|---|---|
| Frontend | Streamlit | Fastest way to build a chat UI with selectors, uploads and status tables in pure Python |
| PDF extraction | PyMuPDF | Fast, keeps page numbers, and `find_tables()` recovers pricing and menu tables as rows |
| DOCX extraction | python-docx | Reads paragraphs and tables in document order |
| Chunking | `langchain-text-splitters` (recursive) | Splits on paragraphs, then lines, then sentences, so policy statements stay together. Only this module of LangChain is used; the rest is a small modular implementation |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) | Free, runs locally, no API key, small (384-dim) and good enough for short hotel documents. English only |
| Vector DB | ChromaDB | Persistent on disk, built-in metadata filtering (needed for property and role filters). FAISS is faster at scale but has no native metadata filtering, so the filter would have to be hand-built |
| LLM | Gemini (`gemini-3.5-flash-lite`) via Google AI Studio | Free tier, low latency, follows grounding instructions well. Model name is configurable in `.env` |
| Chunk size | 800 chars / 150 overlap | Matches the assignment's starting point; hotel policies are short, so most sections fit in one or two chunks |
| Distance threshold | 0.92 | Calibrated on all 23 on-topic test questions with `evaluation/check_distances.py`: the highest on-topic distance is 0.86, clearly unrelated questions are 0.95. A first cut-off of 0.80 wrongly blocked "Is Wi-Fi free?" (0.86), so it was raised |

---

## Security and access control

Enforced in the retrieval pipeline, not only in the UI:

1. **Metadata filter inside the vector query.** `src/access_control.py` builds the filter from the selected role and property, so employee chunks are never returned to a guest and never reach the LLM.
2. **Defence in depth.** After retrieval each chunk is checked again, and a code guard blocks questions that name another property.
3. **History isolation.** Conversation memory only uses messages from the same role and property chat; the chat is wiped on any switch, so earlier answers cannot leak across roles.

Other points: API keys live in `.env` (git-ignored); only the Employee role can upload documents; data is synthetic. Roles are **simulated with a selector**, not a real login.

---

## Project structure

```
hotel-rag-assistant/
├── app.py                      # Streamlit app
├── requirements.txt
├── README.md
├── .env.example                # copy to .env and add your key
├── data/
│   ├── manifest.json           # hotel_id, doc_type, access_level per file
│   ├── chennai/    (hotel_info.pdf, room_details.pdf, amenities.pdf, restaurant.pdf, guest_policies.docx)
│   ├── bangalore/  (same 5 documents; guest_policies.txt)
│   ├── mumbai/     (same 5 documents; guest_policies.pdf)
│   └── employee_sop/employee_guidelines.pdf
├── src/
│   ├── config.py               # settings, thresholds, paths
│   ├── document_loader.py      # PDF / DOCX / TXT loading + metadata
│   ├── text_splitter.py        # chunking
│   ├── embedding.py            # sentence-transformers
│   ├── vector_store.py         # ChromaDB (persist, dedupe, search)
│   ├── access_control.py       # role + property filters
│   ├── retriever.py            # filtered retrieval, compare mode
│   ├── prompt_template.py      # grounded prompt + rewrite prompt
│   └── rag_pipeline.py         # ingestion, guards, rewriting, Gemini call
├── evaluation/
│   ├── test_questions.json     # 24 questions with expected source
│   ├── evaluate_rag.py         # runs them, writes results.csv
│   ├── check_distances.py      # prints best distance per question (threshold calibration, no API calls)
│   └── results.csv
├── docs/
│   ├── architecture.png / .svg
│   └── screenshots/
└── vector_db/                  # created automatically (git-ignored)
```

---

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          # then open .env and paste your GOOGLE_API_KEY
streamlit run app.py
```

Python 3.11+ is required. Linux / macOS: `python3 -m venv .venv`, `source .venv/bin/activate`, `cp .env.example .env`.

### Configuration (`.env`)

| Variable | Meaning | Default |
|---|---|---|
| `GOOGLE_API_KEY` | Key from Google AI Studio (never commit it) | none |
| `GEMINI_MODEL` | Gemini model id | `gemini-3.5-flash-lite` |
| `MAX_DISTANCE` | Cut-off for clearly unrelated questions (cosine distance) | `0.92` |

On the first run the documents are indexed automatically and the embedding model is downloaded once (about a minute). The index is stored in `vector_db/` and reloaded on later runs; unchanged chunks are skipped, so re-indexing is cheap. Use **Rebuild index from scratch** in the sidebar after changing documents.

---

## Evaluation

Run: `python evaluation/evaluate_rag.py` (stop Streamlit first). It asks all 24 questions with the right role and property and saves expected source, retrieved files, best distance, whether the LLM was called, and the answer to `evaluation/results.csv`.

| Metric | Result |
|---|---|
| Questions | 24 (the assignment's 20 plus 4 multi-property questions) |
| Retrieval hit@5 (expected file in top 5) | **23 / 23** scored (Q16 is out-of-scope and checked by reading the answer) |
| Retrieval hit@1 (expected file ranked first) | 16 / 19 single-file questions |
| Guest asking an employee-only question (Q12) | No employee SOP content retrieved or shown |
| Multi-property questions (Q21 to Q23) | Chennai, Bangalore, Mumbai answered separately, no mixing (for example Bangalore has no pool and no Suite) |
| Out-of-scope question (Q16) | "Not available in the hotel's knowledge base" |

Answers were also read manually; no invented prices, timings or policies were found.

**Finding:** the three hit@1 misses (Q1, Q2, Q24: check-in / checkout time) had the right file at rank 3 to 4, because early-check-in and restaurant-timing chunks use similar words. The answer was still correct, but this shows where hybrid search and a reranker would help.

**Limits of this evaluation:** a small, hand-written test set; answer quality was judged manually and RAGAS was not used.

---

## Demo script (the five cases required by the assignment)

| Case | Setup | Question | Expected |
|---|---|---|---|
| Guest question | Chennai, Guest | Is Wi-Fi free? | Yes, with source |
| Employee-only (blocked) | Chennai, Guest | What if a guest loses a room key? | "Not available" |
| Employee-only (allowed) | Chennai, Employee | What if a guest loses a room key? | SOP steps with source |
| Property-specific | Chennai, Guest | What is the check-in time at the Chennai property? | 2:00 PM |
| Multi-document / multi-property | Compare all properties, Guest | Compare room categories across the three properties | Separate answer per hotel |
| Out-of-scope | Chennai, Guest | What is the hotel's stock market performance? | "Not available" |
| Follow-up memory | Chennai, Guest | What time is check-in? then And checkout? | 2:00 PM then 11:00 AM |
| Property isolation | Chennai, Guest | What about Mumbai? | Asks to switch the property selector |

## Screenshots

Add your screenshots to `docs/screenshots/` with these names:

| File | Shows |
|---|---|
| `01_guest_checkin.png` | Guest question with sources |
| `02_guest_blocked_sop.png` | Guest blocked from employee SOP |
| `03_employee_sop.png` | Employee getting the SOP answer |
| `04_compare_properties.png` | Multi-property comparison |
| `05_followup_rewrite.png` | Follow-up with "Searched as" line |

![Guest question](docs/screenshots/01_guest_checkin.png)
![Guest blocked from SOP](docs/screenshots/02_guest_blocked_sop.png)
![Employee SOP](docs/screenshots/03_employee_sop.png)
![Compare properties](docs/screenshots/04_compare_properties.png)
![Follow-up rewrite](docs/screenshots/05_followup_rewrite.png)

---

## Known limitations and future work

- A distance threshold cannot separate every off-topic question: a hotel-sounding one such as "stock market performance" sits at 0.63, closer than some real questions (0.82 to 0.86). The threshold only removes clearly unrelated questions; the grounded prompt handles the rest. Splitting large documents (for example amenities) into one chunk per section would improve this.
- Embedding model is English only; Hindi questions are not supported yet (would need a multilingual model).
- Retrieval is vector-only. Hybrid search (BM25 + vector) and a cross-encoder reranker are planned to improve ranking (see the hit@1 finding above).
- Roles are simulated; production would need real authentication.
- No feedback (thumbs up/down) mechanism yet.
- Rate limits of the free Gemini tier can cause errors under heavy use.

## Scaling to 100 properties

Keep one collection with `hotel_id` and `access_level` metadata (already how this project works), add a manifest-driven ingestion job per property, put the vector DB on a server (Chroma server or a managed vector database), authenticate users and derive role and property from their account instead of a selector, cache frequent answers, and monitor retrieval quality with the same test-set approach.

---

*Sample data only. Not real hotel policies.*
