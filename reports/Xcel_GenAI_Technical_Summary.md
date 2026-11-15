# Xcel GenAI Microservice — Technical Implementation Summary

**Document Type:** Technical Architecture & Implementation Summary  
**System Name:** Xcel RAG Multi-Modal GenAI Microservice  
**Architecture Paradigm:** Retrieval-Augmented Generation (RAG) — 100% Local Inference  
**Author:** Sreehari Harshan (GenAI Integration Engineer)  
**Date of Audit:** November 2026  
**Repository Branch:** `feature/genai-service`  
**Test Suite Status:** 38 / 38 Unit & Integration Tests Passed (100% Pass Rate)

---

## 1. Executive Summary & Purpose

The **Xcel GenAI Microservice** is an independent, high-performance Retrieval-Augmented Generation (RAG) backend engineered to synthesize factual, grounded answers across heterogeneous corporate data sources—specifically **unstructured PDF documents** and **structured tabular CSV datasets**.

Unlike conventional cloud-tethered GenAI applications that incur recurring token costs, introduce data sovereignty concerns, or rely on remote proprietary APIs, the Xcel system operates **strictly on local hardware infrastructure**:
- **Local Large Language Model:** Qwen 2.5 7B (`qwen2.5:7b`), served via an Ollama daemon on `http://localhost:11434`.
- **Local Dense Embeddings:** Sentence Transformers `all-MiniLM-L6-v2` (384-dimensional dense vectors).
- **Local Vector Storage:** ChromaDB (`PersistentClient` stored in `./data/chroma`).
- **Core Microservice API:** FastAPI (`backend/app/main.py` on port 8000).
- **Service Security & Attribution:** Header-based internal authentication (`X-API-Key` or `Authorization: Bearer <key>`).

### Clarification on "Model Training" vs. Pipeline Implementation
> [!IMPORTANT]
> **No parameters or weights of the Qwen 2.5 7B model or the Sentence Transformer embedding model were updated, fine-tuned, or re-trained.**
> The underlying neural networks are utilized strictly in inference mode. The engineering work undertaken in this project comprises **data preprocessing pipelines, layout-aware PDF extraction, dual-representation CSV parsing, vector database indexing, a composite multi-factor reranking algorithm, stateless conversation history injection, client correlation tracking, and standardized RESTful microservice contracts.**

---

## 2. Technical Stack & Configuration

| Layer | Technology | Version / Configuration | Purpose |
| :--- | :--- | :--- | :--- |
| **Language & Runtime** | Python | 3.11.10 | Core microservice execution runtime |
| **Web Framework** | FastAPI | 0.142.4 (Uvicorn 0.54.0) | High-performance asynchronous REST API |
| **LLM Inference Engine** | Ollama | Local daemon (`localhost:11434`) | Runs quantized local weights of Qwen 2.5 7B |
| **Active Model** | Qwen 2.5 7B | `qwen2.5:7b` (Alibaba Cloud) | 7B-parameter instruction-tuned causal LLM |
| **Embedding Model** | Sentence Transformers | `all-MiniLM-L6-v2` (384 dims) | Dense semantic vectorization (normalized) |
| **Vector Database** | ChromaDB | 1.5.9 (`PersistentClient`) | HNSW vector indexing over Cosine metric space |
| **Relational / Cache DB** | SQLite | 3.x (`data/processed/xcel_rag.db`) | Query execution traces and multi-turn sessions |
| **PDF Extraction** | PyMuPDF (`fitz`) | 1.28.2 | Layout, typography, and Markdown table extraction |
| **CSV Processing** | Pandas | 3.0.6 | Schema inference, normalization, SQL filtering |
| **Validation & Schema** | Pydantic | 2.13.5 (`BaseModel`) | Data validation, contract typing, serialization |
| **Testing Harness** | PyTest | 9.1.1 (`anyio` 4.15.1) | Automated regression & integration test suite |
| **Frontend UI (Demo)** | React + Vite | React 18, Vite 5, TailwindCSS | Standalone visual testing interface (:5173) |

---

## 3. High-Level System Architecture

The following diagram reflects the end-to-end architecture implemented in the repository:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                CLIENT & CONSUMER LAYER                                 │
│                                                                                        │
│   ┌─────────────────────────────────────────┐    ┌─────────────────────────────────┐   │
│   │        Main MIRA Backend Server         │    │     React + Vite Testing UI     │   │
│   │     POST /api/v1/generate (JSON)        │    │    POST /api/v1/query (JSON)    │   │
│   └─────────────────────────────────────────┘    └─────────────────────────────────┘   │
└────────────────────────────────────┬───────────────────────────────┬───────────────────┘
                                     │                               │
                                     ▼                               ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                          FASTAPI GENAI MICROSERVICE (:8000)                            │
│                                                                                        │
│   ┌────────────────────────────────────────────────────────────────────────────────┐   │
│   │ • Auth Dependency: Service API Key Verification (X-API-Key or Bearer Token)    │   │
│   │ • Correlation Handler: Echoes caller-provided request_id across all logs       │   │
│   │ • Exception Handlers: Standardized error envelopes with machine codes          │   │
│   │ • Query Analysis Engine: Classifies intent (Factual, Numerical, Mixed, Schema) │   │
│   └────────────────────────────────────────────────────────────────────────────────┘   │
└────────────┬───────────────────────────────┬───────────────────────────────┬───────────┘
             │                               │                               │
             ▼                               ▼                               ▼
┌─────────────────────────┐     ┌─────────────────────────┐     ┌────────────────────────┐
│   DOCUMENT INGESTION    │     │   HYBRID RETRIEVAL &    │     │      LOCAL LLM         │
│        PIPELINE         │     │        RERANKING        │     │    INFERENCE ENGINE    │
│                         │     │                         │     │                        │
│ • PyMuPDF Parser        │     │ • ChromaDB Vector Query │     │ • Ollama Local Daemon  │
│   - Typography Analysis │     │   - pdf_documents (HNSW)│     │   (localhost:11434)    │
│   - Markdown Tables     │     │   - csv_records (HNSW)  │     │ • Qwen 2.5 7B Model    │
│   - Heading Detection   │     │   - csv_schemas (HNSW)  │     │ • Strict Grounding     │
│ • Structure Chunker     │     │ • Structured Pandas     │     │   System Prompt        │
│   - 800 char window     │     │   - Condition Filtering │     │ • Stateless History    │
│   - 150 char overlap    │     │   - Aggregate Statistics│     │   Turn Injection       │
│ • CSV Service           │     │ • Modular Reranker      │     │ • Zero Cloud API Keys  │
│   - Schema Chunk        │     │   - Formulaic Weighting │     │ • Real Token Metrics   │
│   - Record Row Chunks   │     │ • Citations Builder     │     │   (Prompt/Eval Counts) │
└────────────┬────────────┘     └────────────┬────────────┘     └────────────┬───────────┘
             │                               │                               │
             ▼                               ▼                               ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                             DATA STORAGE & OBSERVABILITY                               │
│                                                                                        │
│ • ChromaDB Store (data/chroma): 3 Isolated Collections (pdf, records, schemas)        │
│ • SQLite Store (data/processed/xcel_rag.db): query_traces (86), conversation_turns(150)│
│ • Cleaned CSV Cache (data/processed/{doc_id}.csv): Normalized Tabular Cache            │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Implemented Pipeline Deep Dive

### 4.1 Document Ingestion & Structure-Aware Chunking
1. **PDF Processing (`backend/app/services/pdf_service.py`):**
   - Employs PyMuPDF (`fitz`) to inspect document layout dictionaries (`dict`).
   - Analyzes font sizes and bold flags to categorize spans into `heading`, `paragraph`, `list`, or `table`.
   - Extracts tabular data using `page.find_tables()` and converts them directly into GitHub Flavored Markdown tables.
   - Prevents meaningless OCR or image-only ingestion by rejecting PDFs yielding fewer than 50 characters.
2. **Layout-Aware Chunking (`backend/app/services/chunking_service.py`):**
   - Chunk window: **800 characters** with **150 characters overlap**.
   - Respects semantic document boundaries: tables are strictly preserved as standalone atomic chunks.
   - Page boundaries and heading changes flush the chunk accumulator once it reaches 250 characters.
3. **CSV Dual-Representation (`backend/app/services/csv_service.py`):**
   - Cleans headers (lowercased, underscores, deduped).
   - Generates two discrete chunk types:
     - **Schema Summary (`csv_schemas`):** Summary chunk containing dataset name, total row/column count, column data types, and sample unique values.
     - **Record Chunks (`csv_records`):** Natural language row cards (`File: {name} | Row {num}\nStudent Id: 103...`) with top-10 scalar column attributes injected into chunk metadata for metadata filtering.
   - Caches the sanitized DataFrame at `data/processed/{document_id}.csv` for rapid SQL-like queries.

### 4.2 Dense Embeddings & Vector Storage
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` instantiated via `SentenceTransformerEmbeddingService` (`backend/app/services/embedding_service.py`).
- **Characteristics:** 384-dimensional real-valued dense vector embeddings, normalized to unit length (`normalize_embeddings=True`).
- **Vector Database:** `chromadb.PersistentClient` initialized at `./data/chroma`.
- **Collections:**
  1. `pdf_documents` — Text paragraphs, sections, and Markdown tables from PDFs.
  2. `csv_records` — Row-level textual cards from CSV datasets.
  3. `csv_schemas` — Dataset structure and type descriptions.
- **Metric Space:** HNSW indexing using Cosine similarity. Distances are converted to similarity scores via:
  $$\text{score} = \max\left(0.0, \min\left(1.0, 1.0 - \text{cosine\_distance}\right)\right)$$

### 4.3 Multi-Stage Hybrid Retrieval & Custom Reranker
- **Stage 1 (Query Analysis):** Regex and heuristic classification identifies query intent as `numerical`, `pdf_only`, `csv_only`, `mixed`, or `general`.
- **Stage 2 (Candidate Over-Fetching):** Over-fetches $4 \times \text{top\_k}$ candidates from vector collections.
- **Stage 3 (Structured Tabular Engine):** `PandasStructuredDataRetriever` inspects cached DataFrames for numerical comparisons (`marks > 90`) and calculates aggregates (mean, min, max, sum, count).
- **Stage 4 (Modular Reranking):** Evaluates every candidate via the custom multi-factor scoring formula implemented in `backend/app/services/reranking_service.py`:
  $$\text{Score} = \min\left(1.0, 0.45 \cdot S_{\text{dense}} + 0.25 \cdot S_{\text{lexical}} + B_{\text{acronym}} + B_{\text{section}} + B_{\text{exact}} + B_{\text{structured}}\right)$$
  - $S_{\text{dense}}$: ChromaDB normalized cosine similarity score ($0.0 - 1.0$).
  - $S_{\text{lexical}}$: Ratio of non-stopword query tokens found in candidate text.
  - $B_{\text{acronym}}$: Up to $+0.25$ boost if technical acronyms (`1nf`, `2nf`, `3nf`, `bcnf`, `sql`, `acid`) match candidate text or section title.
  - $B_{\text{section}}$: Up to $+0.20$ boost if query terms appear in the chunk's parent section heading.
  - $B_{\text{exact}}$: $+0.15$ boost for verbatim query substring matches.
  - $B_{\text{structured}}$: $+0.12$ boost for candidates matching exact Pandas condition filters.
- **Stage 5 (Modal Balance):** When hybrid queries demand multi-document synthesis, quota slots are reserved for both PDF theory and CSV records.

### 4.4 Local LLM Answer Synthesis & Context Grounding
- **Engine:** Ollama HTTP REST API (`/api/chat`) running `qwen2.5:7b`.
- **Sampling Temperature:** $0.1 - 0.2$ (configured for factual precision).
- **Stream Setting:** `stream=False`.
- **System Prompt Rules:**
  1. Retrieved context is the absolute ground truth.
  2. Strictly no external hallucination.
  3. PDF facts must cite `[Document: {name}, Page: {num}]`.
  4. CSV records must cite `[File: {name}, Row: {num}]`.
  5. Clear demarcation between tabular data and conceptual documentation.
- **Stateless History Injection:** Upstream conversation turns (`[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]`) are injected directly into the Ollama messages array.
- **Token Usage Measurement:** Reads genuine token metrics emitted by Ollama (`prompt_eval_count` as `input_tokens` and `eval_count` as `output_tokens`).

---

## 5. Backend Integration API Contract (`POST /api/v1/generate`)

The primary integration contract negotiated with the core MIRA backend team:

### Request Schema
```json
{
  "request_id": "a3f124bc-918d-4e2a-a92c-5df61284beef",
  "conversation_id": "c7890123-4567-89ab-cdef-0123456789ab",
  "message": "What is database normalization and what are the benefits of 2NF and 3NF?",
  "conversation_history": [
    {
      "role": "user",
      "content": "We are designing a schema for high-throughput orders."
    },
    {
      "role": "assistant",
      "content": "Relational schema design requires eliminating redundancy."
    }
  ],
  "scope": "hybrid",
  "top_k": 5,
  "temperature": 0.2
}
```

### Success Response Schema (HTTP 200 OK)
```json
{
  "request_id": "a3f124bc-918d-4e2a-a92c-5df61284beef",
  "status": "success",
  "response": "Database normalization is the process of organizing data in a relational database...",
  "model": "qwen2.5:7b",
  "usage": {
    "input_tokens": 580,
    "output_tokens": 165
  },
  "conversation_id": "c7890123-4567-89ab-cdef-0123456789ab",
  "sources": [
    {
      "source_type": "pdf",
      "file_name": "dbms.pdf",
      "document_id": "doc_e4c831fa2b",
      "chunk_id": "chunk_0012",
      "page": 4,
      "row": null,
      "snippet": "Second Normal Form (2NF) addresses partial functional dependencies...",
      "score": 0.8842
    }
  ],
  "retrieval_metadata": {
    "query_type": "factual",
    "scope": "hybrid",
    "pdf_candidates": 3,
    "csv_candidates": 0,
    "structured_candidates": 0,
    "retrieval_count": 2,
    "latency_ms": 1420.5
  }
}
```

### Standardized Error Codes Table
```json
{
  "status": "error",
  "error": {
    "code": "MODEL_UNAVAILABLE | INVALID_REQUEST | RETRIEVAL_ERROR | TIMEOUT | UNAUTHORIZED | INTERNAL_ERROR",
    "message": "Human-readable explanation of error condition."
  },
  "request_id": "caller-provided-uuid"
}
```

---

## 6. Verification & Benchmark Results

### 6.1 Test Suite Execution
- **Command:** `PYTHONPATH=backend ./.venv/bin/pytest tests/ -v`
- **Total Tests:** 38
- **Passed:** 38 (100%)
- **Failed:** 0
- **Duration:** 45.71 seconds

### 6.2 Retrieval Precision Benchmark (`tests/test_eval.py`)
Tested across the 5 evaluation questions in `tests/evaluation_questions.json`:
- **Total Queries Evaluated:** 5
- **Hit@5 Score:** **100.0%** (5 / 5 queries placed the expected gold document within top 5 candidates)
- **Mean Reciprocal Rank (MRR):** **1.0000** (Gold reference placed at Rank 1 in every test query)

---

## 7. Implementation Status Checklist

- [x] **Local LLM Isolation:** 100% Ollama Qwen 2.5 7B; all cloud LLM SDKs (OpenAI, Anthropic) removed.
- [x] **Structure-Aware PDF Parsing:** PyMuPDF extraction of layout hierarchy, bold headers, and tables.
- [x] **Dual CSV Ingestion:** Schema summaries in `csv_schemas` and row cards in `csv_records`.
- [x] **Structured Pandas Retriever:** Numerical condition filtering (`>`, `<`, `==`) and statistical aggregations.
- [x] **Multi-Factor Reranker:** Dense cosine (45%) + Lexical overlap (25%) + Acronym/Heading/Match boosts.
- [x] **POST /api/v1/generate:** Dedicated inference endpoint matching MIRA contract.
- [x] **Caller Correlation Preservation:** Preserves and echoes caller's upstream `request_id`.
- [x] **Stateless Conversation History:** Dynamic injection of conversation history arrays.
- [x] **Accurate Token Reporting:** Direct extraction of Ollama prompt and completion token counts.
- [x] **Standardized Error Envelopes:** Error codes mapped to HTTP 400, 401, 500, 502, 504.
- [x] **Live Health Check:** `GET /api/v1/health` checks live Ollama socket and model availability.
- [x] **Security & Audit Trails:** `SERVICE_API_KEY` enforcement, SQLite trace logging (`xcel_rag.db`).
- [ ] **Production Deployment:** Containerization (Docker Compose) and cluster ingress (Pending team schedule).
- [ ] **Shared Key Distribution:** Provisioning of production `SERVICE_API_KEY` secret across microservices.

