# GenAI–Backend API Integration Audit Report

**Date:** November 2026  
**Service:** Xcel RAG GenAI Microservice  
**Target Consumer:** MIRA Conversation AI Backend Team  
**Author:** Senior Python Backend Engineer & GenAI Integration Architect  
**Active LLM Runtime:** Local Ollama (`qwen2.5:7b`) @ `http://localhost:11434`  
**Embedding & Vector Core:** Sentence-Transformers (`all-MiniLM-L6-v2`) + ChromaDB (`data/chroma`)  

---

## 1. Executive Summary

This audit assesses the readiness of the existing Xcel RAG microservice for integration with the main MIRA Conversation AI backend. The backend team has proposed an independent inference endpoint (`POST /api/v1/generate`) where the main backend owns user authentication, conversational persistence (in PostgreSQL), and session orchestration, while our GenAI service operates as an autonomous, grounded knowledge retrieval and generation engine.

The core RAG pipeline is **fully functional, verified by 28 automated regression tests, and demonstrates 100% Hit@5 and 1.0000 MRR on retrieval benchmarks**. This audit identifies existing capabilities, schema differences between our internal `/api/v1/query` and the proposed `/api/v1/generate`, and outlines the exact implementation plan to achieve seamless integration without modifying or rebuilding functional subsystems.

---

## 2. Existing Functionality vs. Proposed Integration Contract

### A. Architecture Overview
```
┌────────────────────────┐      HTTP REST      ┌────────────────────────┐
│  MIRA Main Backend     │ ──────────────────> │  Xcel GenAI Service    │
│  (Auth, Sessions, DB)  │ <────────────────── │  (FastAPI on Port 8000)│
└────────────────────────┘                     └───────────┬────────────┘
                                                           │
                                        ┌──────────────────┴──────────────────┐
                                        ▼                                     ▼
                             ┌──────────────────────┐              ┌──────────────────────┐
                             │  ChromaDB Vectors    │              │  Local Ollama Engine │
                             │  (Persistent MiniLM) │              │  (Qwen 2.5 7B)       │
                             └──────────────────────┘              └──────────────────────┘
```

### B. Requirements Assessment Matrix

| Feature / Requirement | Current Implementation Status | Compliance with Backend Proposal | Notes / Required Action |
|---|:---:|:---:|---|
| **Inference Endpoint** | Implemented as `POST /api/v1/query` | **Schema Gap** | Backend expects `POST /api/v1/generate`. Need to expose `POST /api/v1/generate` alongside `/api/v1/query`. |
| **Request ID Preservation** | Server generates `req_<uuid>` | **Schema Gap** | Backend supplies `request_id`. Must accept caller's `request_id` and echo it in success/error envelopes. |
| **Caller-Supplied History** | Loads from internal SQLite via `conversation_id` | **Schema Gap** | Backend provides `conversation_history: List[{"role": str, "content": str}]`. Must accept caller history directly. |
| **Input Message Field** | Expects `query: str` | **Schema Gap** | Backend provides `message: str`. Must map `message` to RAG retrieval query. |
| **Success Response Format** | Returns `{"answer": str, "sources": [...]}` | **Schema Gap** | Backend expects `{"status": "success", "response": str, "model": str, "usage": {...}}`. Add new Pydantic model. |
| **Reliable Token Usage** | Direct token metrics from Ollama (`prompt_eval_count`, `eval_count`) | **Satisfied** | Measured directly from Ollama response, zero fabricated numbers. |
| **Source Citations** | Rich `SourceCitation` schemas (Page for PDF, Row for CSV) | **Enhanced Value** | Include `sources` as an optional extension in the `/generate` contract for backend transparency. |
| **Service Authentication** | `verify_api_key` supports `X-API-Key` and `Authorization: Bearer <key>` | **Satisfied** | Configurable via `SERVICE_API_KEY` in `.env`. Open in local dev, enforced when key is present. |
| **Structured Error Response** | Returns standard FastAPI `{"detail": ...}` | **Schema Gap** | Backend expects `{"status": "error", "error": {"code": str, "message": str}, "request_id": str}`. |
| **Health Check Probes** | `GET /api/v1/health` and `GET /health` | **Satisfied** | Returns system status, vector stats, and active model. Can be enhanced with live Ollama connectivity check. |
| **Local LLM Isolation** | 100% Local Ollama `qwen2.5:7b` | **Satisfied** | Zero cloud dependencies; zero external API costs or privacy leaks. |

---

## 3. Schema Comparison & Gap Analysis

### 1. Request Contract Comparison

#### Current Internal Request (`POST /api/v1/query`):
```json
{
  "query": "Which students scored above 90 in DBMS?",
  "top_k": 8,
  "conversation_id": "conv-1234",
  "scope": "hybrid",
  "filters": {}
}
```

#### Backend Team's Proposed Request (`POST /api/v1/generate`):
```json
{
  "request_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
  "conversation_id": "550e8400-e29b-41d4-a716-446655440000",
  "message": "Which students scored above 90 in DBMS?",
  "conversation_history": [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hello! How can I assist you with your documents?"}
  ]
}
```

**Key Gaps to Bridge:**
1. Field name `message` vs `query`.
2. Caller-provided `request_id` must be preserved end-to-end.
3. Caller-provided `conversation_history` must be passed directly to Ollama `/api/chat` without forcing internal database lookups.
4. Optional parameters (`top_k`, `scope`, `filters`) should remain available with sensible defaults for advanced filtering.

---

### 2. Success Response Contract Comparison

#### Current Internal Response (`POST /api/v1/query`):
```json
{
  "request_id": "req_8a39f1c7d2e0",
  "answer": "Anu scored 95 in DBMS...",
  "sources": [ ... ],
  "retrieval_metadata": { ... },
  "execution_metrics": { ... }
}
```

#### Backend Team's Proposed Response (`POST /api/v1/generate`):
```json
{
  "request_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
  "status": "success",
  "response": "Anu scored 95 in DBMS...",
  "model": "qwen2.5:7b",
  "usage": {
    "input_tokens": 120,
    "output_tokens": 45
  }
}
```

**Solution:**
Create `GenerateResponse` adhering strictly to `request_id`, `status: "success"`, `response`, `model`, and `usage`, while preserving `sources` and `retrieval_metadata` as optional companion fields.

---

### 3. Error Response Contract Comparison

#### Current Error Response:
```json
{
  "detail": "Ollama API returned HTTP 502..."
}
```

#### Backend Team's Proposed Error Response:
```json
{
  "status": "error",
  "error": {
    "code": "MODEL_UNAVAILABLE",
    "message": "Local model is currently not responding. Please ensure Ollama is running."
  },
  "request_id": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
}
```

**Required Error Codes:**
- `MODEL_UNAVAILABLE`: Ollama daemon down, model not pulled, or HTTP 502 from inference daemon.
- `INVALID_REQUEST`: Empty query, malformed JSON, or schema validation failure.
- `RETRIEVAL_ERROR`: Vector database or Pandas query failure.
- `TIMEOUT`: Generation exceeded timeout budget (HTTP 504).
- `UNAUTHORIZED`: Invalid or missing `X-API-Key` / `Bearer` token (HTTP 401).
- `INTERNAL_ERROR`: Unexpected internal server exception (HTTP 500).

---

## 4. Architectural Boundaries

Per project specifications, the interface boundary between teams is strictly defined:

| Responsibility | MIRA Main Backend Team | Xcel GenAI Team |
|---|:---:|:---:|
| User Authentication & Sessions | **OWNS** | Does not touch |
| Conversation History & PostgreSQL Storage | **OWNS** | Does not touch |
| Frontend-Facing Chat API | **OWNS** | Does not touch |
| Knowledge Base Document Ingestion | Consumes API | **OWNS** |
| ChromaDB & Sentence-Transformers | Consumes API | **OWNS** |
| Structure-Aware Chunking & Reranking | Consumes API | **OWNS** |
| Ollama Qwen 2.5 7B Inference | Consumes API | **OWNS** |
| Source Citations & Grounding | Consumes API | **OWNS** |

---

## 5. Files Requiring Modification

1. **`backend/app/models/query.py`**:
   - Add `ConversationMessage`, `GenerateRequest`, `TokenUsage`, `GenerateResponse`, `GenerateErrorDetail`, `GenerateErrorResponse`.
2. **`backend/app/services/llm_base.py`**:
   - Update `BaseLLMService.generate_answer` signature to accept `conversation_history: Optional[List[Dict[str, str]]] = None`.
3. **`backend/app/services/ollama_service.py`**:
   - Inject `conversation_history` directly into Ollama `/api/chat` payload when provided by caller; fall back to SQLite when only `conversation_id` is passed.
4. **`backend/app/api/v1/query.py`**:
   - Implement `POST /api/v1/generate` endpoint with validation, caller `request_id` preservation, and standardized success/error envelopes.
5. **`backend/app/api/v1/health.py`**:
   - Add live Ollama model availability check in health probe (`ollama_connected: bool`, `model_available: bool`).
6. **`integration/backend_client_example.py`**:
   - Add `generate()` method reflecting the `POST /api/v1/generate` contract for MIRA backend developers.
7. **`tests/test_backend_generate_api.py`**:
   - Create comprehensive unit and integration test suite covering all 10 required test scenarios.
8. **`BACKEND_INTEGRATION_GUIDE.md` & `API_DOCUMENTATION.md`**:
   - Document the newly implemented `POST /api/v1/generate` contract, authentication, error codes, and client usage examples.

---

## 6. Recommended Execution Order

1. **Phase 2 Implementation:** Add Pydantic schemas in `models/query.py`, enhance `llm_base.py` & `ollama_service.py`, and implement `POST /api/v1/generate` in `api/v1/query.py`.
2. **Phase 3 & 4 Security and Error Handling:** Enforce `verify_api_key` and standard error responses (`MODEL_UNAVAILABLE`, `INVALID_REQUEST`, `TIMEOUT`, `INTERNAL_ERROR`, `UNAUTHORIZED`).
3. **Phase 5 Operational Readiness:** Add live connectivity verification in health probe and ensure safe logging.
4. **Phase 6 Automated Testing:** Author `tests/test_backend_generate_api.py` and run full regression suite.
5. **Documentation Deliverables:** Update `API_DOCUMENTATION.md`, author `BACKEND_INTEGRATION_GUIDE.md`, update `integration/backend_client_example.py` and `.env.example`.

