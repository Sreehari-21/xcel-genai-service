# Xcel RAG — Multi-Modal GenAI Microservice (PDF + CSV)

A production-ready, modular **Retrieval-Augmented Generation (RAG) Microservice** engineered to ingest, parse, chunk, index, retrieve, and reason over both **unstructured PDF documents** and **structured CSV datasets** with hybrid retrieval, lexical re-ranking, and multi-provider LLM generation (**OpenAI GPT-4o**, **Claude 3.5 Sonnet**, and **Local Ollama**).

---

## 1. System Architecture

```text
                           ┌───────────────────────────────────────────────┐
                           │          External Backend / Web Client        │
                           └───────────────────────┬───────────────────────┘
                                                   │ HTTP REST (/api/v1)
                                                   ▼
                           ┌───────────────────────────────────────────────┐
                           │       Xcel RAG FastAPI Microservice (8001)    │
                           │   Service Auth (X-API-Key / Bearer Token)     │
                           └───────────────────────┬───────────────────────┘
                                                   │
                         ┌─────────────────────────┴─────────────────────────┐
                         ▼                                                   ▼
              ┌─────────────────────┐                             ┌─────────────────────┐
              │ Document Ingestion  │                             │   Query Pipeline    │
              │  (PDF / CSV Unified)│                             │  & Hybrid Retrieval │
              └──────────┬──────────┘                             └──────────┬──────────┘
                         │                                                   │
        ┌────────────────┴────────────────┐                 ┌────────────────┴────────────────┐
        ▼                                 ▼                 ▼                                 ▼
┌──────────────┐                  ┌──────────────┐   ┌──────────────┐                  ┌──────────────┐
│ PyMuPDF PDF  │                  │  Pandas CSV  │   │  ChromaDB    │                  │ Structured   │
│ Structure-   │                  │  Schema &    │   │ (3 Vector    │                  │ Pandas       │
│ Aware Parser │                  │  Row Chunks  │   │ Collections) │                  │ Filter Engine│
└───────┬──────┘                  └───────┬──────┘   └──────┬───────┘                  └──────┬───────┘
        │                                 │                 │                                 │
        └────────────────┬────────────────┘                 └────────────────┬────────────────┘
                         ▼                                                   ▼
              ┌─────────────────────┐                             ┌─────────────────────┐
              │   all-MiniLM-L6-v2  │                             │  Modular Reranker   │
              │ Dense Embeddings    │                             │ (Dense+Lexical+Row) │
              └─────────────────────┘                             └──────────┬──────────┘
                                                                             │
                                                                             ▼
                                                                  ┌─────────────────────┐
                                                                  │ LLM Provider Engine │
                                                                  │ (OpenAI / Claude /  │
                                                                  │   Local Ollama)     │
                                                                  └──────────┬──────────┘
                                                                             │
                                                                             ▼
                                                                  ┌─────────────────────┐
                                                                  │ Grounded Answer +   │
                                                                  │ Exact Page & Row    │
                                                                  │ Source Citations    │
                                                                  └─────────────────────┘
```

---

## 2. Key Capabilities

- **Unified Document Ingestion (`POST /api/v1/documents/upload`)**: Single endpoint supporting both PDF documents and structured CSV datasets with automatic file validation, heading extraction, table conversion, and row serialization.
- **Hybrid Numerical / Relational Filtering**: Directly parses operators (`>`, `<`, `==`, `above 90`, `scored 95`) and queries cached DataFrames via Pandas, eliminating vector drift on strict quantitative queries.
- **Local Offline Inference via Ollama**: Runs 100% locally on **Ollama (Qwen 2.5 7B)** with zero cloud API keys, zero internet dependencies for inference, and complete data privacy.
- **Persistent Trace & Conversation Store**: Stores sanitized query execution traces in SQLite accessible via `GET /api/v1/query/{request_id}/trace` for developer diagnostics and observability.
- **Internal Service Authentication**: Configurable `SERVICE_API_KEY` supporting `X-API-Key` or `Authorization: Bearer <key>` headers to protect service-to-service communication.
- **Backend Integration Ready**: Includes a reference Python client (`integration/backend_client_example.py`) demonstrating health checks, uploads, hybrid queries, and trace inspection for other backend teams.
- **Interactive Terminal Chat Client**: Lightweight, dependency-minimal Python CLI (`scripts/cli_chat.py`) supporting interactive multi-turn dialogue, citations display, slash commands (`/help`, `/clear`, `/status`, `/scope`), and connection resilience.
- **Archived Web Dashboard**: The legacy React 18 + Vite frontend is preserved in `archive/frontend/` for reference.

---

## 3. Directory Structure

```text
xcel/
├── backend/
│   ├── app/
│   │   ├── main.py                         # FastAPI microservice entrypoint & CORS
│   │   ├── api/
│   │   │   ├── v1/
│   │   │   │   ├── health.py               # /api/v1/health & /health
│   │   │   │   ├── generate.py             # POST /api/v1/generate (MIRA inference API)
│   │   │   │   ├── documents.py            # /api/v1/documents, upload, sync, and delete
│   │   │   │   └── query.py                # /api/v1/query & /api/v1/query/{id}/trace
│   │   │   ├── upload.py                   # Legacy /upload/* routes (backwards compatible)
│   │   │   ├── query.py                    # Legacy /query route
│   │   │   └── documents.py                # Legacy /documents routes
│   │   ├── services/
│   │   │   ├── watcher_service.py          # Background filesystem watcher & startup sync
│   │   │   ├── ingestion_service.py        # Unified PDF/CSV ingestion pipeline with SHA-256
│   │   │   ├── pdf_service.py              # PyMuPDF extractor (headings, tables, text)
│   │   │   ├── chunking_service.py         # Structure-aware recursive chunker
│   │   │   ├── csv_service.py              # Schema detection & row serializer
│   │   │   ├── structured_data_retriever.py# Pandas numerical & condition engine
│   │   │   ├── embedding_service.py        # Sentence-Transformers (all-MiniLM-L6-v2)
│   │   │   ├── vector_store.py             # ChromaDB multi-collection manager
│   │   │   ├── retrieval_service.py        # Multi-stage query analyzer & retriever
│   │   │   ├── reranking_service.py        # Lexical & semantic re-ranking engine
│   │   │   ├── llm_base.py                 # Abstract Base Class, prompt builder & ConversationManager
│   │   │   ├── llm_factory.py              # Factory for active LLM provider (Ollama)
│   │   │   ├── ollama_service.py           # Local Ollama REST client (qwen2.5:7b)
│   │   │   ├── trace_service.py            # SQLite persistent trace & history store
│   │   │   └── document_service.py         # Document registry and storage lifecycle
│   │   ├── models/
│   │   │   ├── document.py                 # Document metadata & upload models
│   │   │   ├── chunk.py                    # Chunk and ChunkMetadata models
│   │   │   └── query.py                    # Standardized QueryRequest & Response
│   │   └── core/
│   │       ├── auth.py                     # Service API Key verification
│   │       ├── config.py                   # Pydantic v2 application settings
│   │       └── logging.py                  # Structured stage-based logger
│   └── requirements.txt                    # Python dependencies
│
├── scripts/
│   ├── cli_chat.py                         # Interactive Terminal Chat Client
│   ├── build_reports.py                    # Training & implementation report builder
│   └── report_data.py                      # Architecture audit data generator
│
├── archive/
│   └── frontend/                           # Archived React 18 + Vite Web Dashboard
│
├── integration/
│   └── backend_client_example.py           # Reference client for other backend teams
│
├── data/
│   ├── uploads/                            # Stored uploaded files
│   ├── chroma/                             # Persistent ChromaDB vector collections
│   ├── processed/                          # SQLite DB, DataFrames, and registry JSON
│   └── samples/                            # Sample dbms.pdf & students.csv datasets
│
├── tests/                                  # 28 automated unit, integration & eval tests
│   ├── test_phase2_standardization.py      # Standardized v1 endpoints, auth, persistence
│   ├── test_ollama.py                      # Local Ollama provider tests
│   ├── test_pdf.py                         # PDF parsing & chunking tests
│   ├── test_csv.py                         # CSV schema detection & filtering tests
│   ├── test_retrieval.py                   # Hybrid multi-source retrieval tests
│   ├── test_api.py                         # Legacy API tests
│   ├── test_eval.py                        # Hit@K and MRR evaluation runner
│   └── evaluation_questions.json           # Benchmark evaluation dataset
│
├── API_DOCUMENTATION.md                    # Complete REST API specification
├── PHASE2_AUDIT.md                         # Architecture audit report
├── PHASE2_TEST_REPORT.md                   # Verification and test run report
├── .env.example                            # Configuration environment template
├── .env                                    # Active environment configuration
└── README.md
```

---

## 4. Setup & Installation

### Step 1: Set Up Python Virtual Environment

```bash
cd xcel
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

### Step 2: Configure Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

The template is pre-configured for local **Ollama** using `qwen2.5:7b` (no cloud API keys required).

#### Option A: Ollama (Local / Offline - Recommended Default)
1. **Install Ollama:**
   - **macOS:** `brew install ollama`
   - **Linux:** `curl -fsSL https://ollama.com/install.sh | sh`
   - **Windows:** Download from [https://ollama.com/download](https://ollama.com/download)
2. **Start Daemon & Pull Model:**
   ```bash
   ollama serve
   ollama pull qwen2.5:7b
   ```
3. **Environment Settings (`.env`):**
```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
```

#### Microservice Authentication (Optional)
To require backend authentication for MAIRA integration, set a key:
```env
GENAI_SERVICE_KEY=your-secure-internal-team-key
```

---

## 5. Running the Application

### 1. Start the GenAI Microservice (Backend)

```bash
source .venv/bin/activate
PYTHONPATH=backend uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

* **Target Microservice Address:** [http://127.0.0.1:8001](http://127.0.0.1:8001)
* **Interactive Swagger UI:** [http://localhost:8001/docs](http://localhost:8001/docs)
* **Microservice Health Check:** [http://localhost:8001/api/v1/health](http://localhost:8001/api/v1/health)
* **Automatic Document Ingestion:** The background filesystem watcher starts automatically on boot and monitors [`data/uploads/`](data/uploads/) for new or modified PDF and CSV files.

### 2. Launch the Terminal Chat Interface (CLI)

In a separate terminal window, launch the interactive CLI client:

```bash
source .venv/bin/activate
PYTHONPATH=backend:. python3 scripts/cli_chat.py
```

#### CLI Configuration & Options
You can configure the backend URL and optional authentication key via environment variables or command-line flags:

```bash
# Using environment variables:
export XCEL_API_URL="http://localhost:8000"
export XCEL_API_KEY="your-optional-service-key"
python3 scripts/cli_chat.py

# Using CLI arguments:
python3 scripts/cli_chat.py --url http://localhost:8000 --scope hybrid --top-k 8
```

#### Interactive Commands
* `/help` — Display command cheat-sheet and usage instructions.
* `/clear` — Clear in-memory conversation history and begin a fresh session.
* `/status` — Query `/api/v1/health` and display collection statistics and Ollama model connectivity.
* `/scope <hybrid|pdf|csv>` — Switch retrieval filter dynamically on the fly.
* `/history` — Review current session conversation turns.
* `/exit` or `/quit` — Exit the chat client.

---

### Archived React Web UI (Optional)

The legacy React 18 + Vite frontend is preserved in [`archive/frontend/`](archive/frontend/). It is not required for daily development or inference operations, but can be started if desired:

```bash
cd archive/frontend
npm install
npm run dev
```

---

## 6. How Backend Teams Can Integrate with Xcel RAG

A complete, standalone Python client is provided in `integration/backend_client_example.py`.

```python
from integration.backend_client_example import XcelGenAIClient

# Initialize client
client = XcelGenAIClient(
    base_url="http://127.0.0.1:8000",
    api_key="your-secure-internal-team-key"  # Optional
)

# 1. Health Probe
health = client.check_health()
print(f"Status: {health['status']}, Documents: {health['total_documents']}")

# 2. Upload Document
upload_res = client.upload_document("./data/samples/students.csv")
print(f"Uploaded {upload_res['file_name']}, ID: {upload_res['document_id']}")

# 3. Query Knowledge Core
response = client.query(
    query="Which students scored above 90 in DBMS?",
    top_k=5,
    scope="hybrid"
)
print("Answer:", response["answer"])
print("Citations:", response["sources"])
print("Request ID:", response["request_id"])

# 4. Fetch Execution Trace
trace = client.get_query_trace(response["request_id"])
print("Latency:", trace["total_latency_ms"], "ms")
```

---

## 7. Running the Test Suite

Execute all 28 automated tests:

```bash
source .venv/bin/activate
pytest tests/ -v
```

Run retrieval evaluation benchmark (Hit@5 and MRR):

```bash
pytest tests/test_eval.py -s
```
*(Current results: **Hit@5 = 100.00%**, **MRR = 1.0000**)*

---

## 8. Summary of API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service status, active LLM, vector store stats |
| `POST` | `/api/v1/documents/upload` | Standardized multipart upload for PDF and CSV |
| `GET` | `/api/v1/documents` | List all indexed documents with page/row metadata |
| `DELETE`| `/api/v1/documents/{document_id}` | Purge document and remove vector embeddings |
| `POST` | `/api/v1/query` | Standardized multi-modal hybrid retrieval & LLM generation |
| `GET` | `/api/v1/query/{request_id}/trace` | Diagnostic candidate scores, prompt context, and token usage |
| `POST` | `/upload/pdf`, `/upload/csv` | Legacy upload endpoints (backwards compatible) |
| `POST` | `/query` | Legacy query endpoint (backwards compatible) |
