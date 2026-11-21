# MIRA Backend Team — GenAI Service Integration Guide

This guide describes how the main **MIRA Conversation AI Backend** integrates with the independent **Xcel RAG GenAI Microservice**.

---

## 1. Architecture & Service Boundaries

```
┌──────────────────────────────────────┐          HTTP REST          ┌─────────────────────────────────────────┐
│     Main MIRA Backend Application    │  ─────────────────────────> │       Xcel RAG GenAI Microservice       │
│                                      │                             │              (FastAPI :8000)            │
│  • Manages users, accounts, & auth   │  <───────────────────────── │  • Grounded RAG retrieval               │
│  • Manages conversations in Postgres │    POST /api/v1/generate    │  • ChromaDB vector embeddings           │
│  • Provides full dialogue history    │                             │  • Local Ollama Qwen 2.5 7B inference   │
│  • Emits unique request_id / UUID    │                             │  • Preserves caller request_id          │
└──────────────────────────────────────┘                             └─────────────────────────────────────────┘
```

### Clean Service Responsibilities
| Responsibility | Owned By | Notes |
| :--- | :--- | :--- |
| User Authentication & Sessions | **MIRA Backend** | Handled upstream in MIRA's PostgreSQL/Redis. |
| Multi-turn Conversation State | **MIRA Backend** | Passes `conversation_history` as an array of turns. |
| Correlation ID Tracking | **MIRA Backend** | Supplies `request_id` (UUID); microservice echoes it back. |
| RAG Retrieval & Context Matching | **GenAI Microservice** | Dense vector search across indexed PDFs & CSVs in ChromaDB. |
| Answer Generation & Grounding | **GenAI Microservice** | Local Ollama engine (`qwen2.5:7b` @ `http://localhost:11434`). |
| Source Citations & Token Usage | **GenAI Microservice** | Exact page/row citations and prompt/eval token metrics. |

---

## 2. Service Coordinates & Environment

- **Base URL:** `http://localhost:8000` (or configured internal service DNS e.g. `http://genai-service:8000`)
- **Primary Endpoint:** `POST /api/v1/generate`
- **Health Check Endpoint:** `GET /api/v1/health`
- **Protocol:** HTTP/1.1 or HTTP/2, JSON payloads (`Content-Type: application/json`)

---

## 3. Authentication & Security

Internal service-to-service communication is secured via a shared service token configured by `SERVICE_API_KEY`.

When `SERVICE_API_KEY` is configured in the microservice's `.env`, the MIRA backend MUST include the API key in every request using **either** of these headers:

1. `X-API-Key: <SERVICE_API_KEY>`
2. `Authorization: Bearer <SERVICE_API_KEY>`

*If `SERVICE_API_KEY` is empty (development default), requests proceed without authentication.*

### Authentication Failure (HTTP 401)
```json
{
  "status": "error",
  "error": {
    "code": "UNAUTHORIZED",
    "message": "Unauthorized: Invalid or missing API key."
  },
  "request_id": "12345678-1234-5678-1234-567812345678"
}
```

---

## 4. API Reference: `POST /api/v1/generate`

The primary inference endpoint for the MIRA backend.

### Request Body Schema

| Field | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `message` | string | **Yes** | — | The user's query or instruction. Must be non-empty (1–8000 chars). |
| `request_id` | string | No | Auto UUID | Caller's distributed trace UUID. Preserved in response. |
| `conversation_id` | string | No | `null` | Caller's conversation session ID. |
| `conversation_history` | array[object] | No | `[]` | Prior dialogue turns: `[{"role": "user"\|"assistant", "content": "..."}]`. |
| `scope` | string | No | `"hybrid"` | Knowledge search domain: `"hybrid"`, `"pdf"`, or `"csv"`. |
| `top_k` | integer | No | `5` | Number of context passages to retrieve (1–20). |
| `temperature` | float | No | `0.2` | Sampling randomness (0.0 to 1.0). Lower is more factual. |
| `user_id` | string | No | `null` | Upstream user identifier for audit logs. |
| `session_id` | string | No | `null` | Upstream session identifier for audit logs. |

#### Request Example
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
      "content": "High-throughput relational schemas require reducing redundancy while minimizing costly multi-table joins."
    }
  ],
  "scope": "hybrid",
  "top_k": 5,
  "temperature": 0.2
}
```

---

### Success Response Schema (HTTP 200)

```json
{
  "request_id": "a3f124bc-918d-4e2a-a92c-5df61284beef",
  "status": "success",
  "response": "Database normalization is the process of organizing data in a relational database to reduce data redundancy and eliminate undesirable characteristics like insertion, update, and deletion anomalies.\n\n### Benefits of 2NF (Second Normal Form)\n- Eliminates partial dependencies: All non-key attributes are fully functionally dependent on the entire primary key.\n- Avoids duplicate records when composite primary keys are used.\n\n### Benefits of 3NF (Third Normal Form)\n- Eliminates transitive dependencies: Non-key attributes cannot depend on other non-key attributes.\n- Ensures data consistency and significantly simplifies updates.",
  "model": "qwen2.5:7b",
  "usage": {
    "input_tokens": 580,
    "output_tokens": 165
  },
  "conversation_id": "c7890123-4567-89ab-cdef-0123456789ab",
  "sources": [
    {
      "file_name": "dbms.pdf",
      "document_id": "doc_e4c831fa2b",
      "chunk_id": "chunk_0012",
      "page": 4,
      "row": null,
      "snippet": "Second Normal Form (2NF) addresses partial functional dependencies...",
      "score": 0.8842,
      "source_type": "pdf"
    },
    {
      "file_name": "dbms.pdf",
      "document_id": "doc_e4c831fa2b",
      "chunk_id": "chunk_0015",
      "page": 5,
      "row": null,
      "snippet": "Third Normal Form (3NF) states that no non-prime attribute should be transitively dependent...",
      "score": 0.8619,
      "source_type": "pdf"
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

---

## 5. Standardized Error Handling

All error responses from `/api/v1/generate` adhere to a uniform JSON error contract:

```json
{
  "status": "error",
  "error": {
    "code": "ERROR_CODE",
    "message": "Human-readable description of what failed."
  },
  "request_id": "caller-provided-or-generated-uuid"
}
```

### Error Codes Reference Table

| Error Code | HTTP Status | Trigger Condition | Recommended MIRA Backend Action |
| :--- | :--- | :--- | :--- |
| `MODEL_UNAVAILABLE` | `502 Bad Gateway` / `503 Service Unavailable` | Ollama daemon is down or `qwen2.5:7b` is not pulled/ready. | Return degraded response or prompt user that LLM is warming up. Retry with exponential backoff. |
| `INVALID_REQUEST` | `400 Bad Request` / `422 Unprocessable` | Malformed JSON, missing `message`, empty string, or invalid parameter ranges. | Fix payload structure before re-sending. Do not retry automatically. |
| `RETRIEVAL_ERROR` | `500 Internal Server Error` | ChromaDB vector search failure or embedding model crash. | Log error with `request_id` and retry once. |
| `TIMEOUT` | `504 Gateway Timeout` | Ollama generation or vector search exceeded timeout (default: 60s). | Retry with smaller `top_k` or inform user that request took too long. |
| `UNAUTHORIZED` | `401 Unauthorized` | Missing or incorrect `X-API-Key` or `Bearer` token. | Check MIRA backend `.env` configuration for `SERVICE_API_KEY`. |
| `INTERNAL_ERROR` | `500 Internal Server Error` | Unexpected unhandled exception in microservice pipeline. | Check microservice logs at `backend.log`. |

---

## 6. Health & Readiness Probe: `GET /api/v1/health`

Use this endpoint in orchestrators (Kubernetes liveness/readiness probes, Docker Compose health checks) or MIRA backend startup validation.

**Endpoint:** `GET /api/v1/health` (No authentication required)

### Health Check Response
```json
{
  "status": "healthy",
  "service": "xcel-rag",
  "version": "2.0.0",
  "llm_provider": "ollama",
  "configured_model": "qwen2.5:7b",
  "ollama_connected": true,
  "model_available": true,
  "embedding_model": "all-MiniLM-L6-v2",
  "auth_enabled": true,
  "vector_store": {
    "type": "chromadb",
    "stats": {
      "pdf_documents": 24,
      "csv_records": 105,
      "csv_schemas": 2
    }
  },
  "total_documents": 3
}
```

*Note: If Ollama is unreachable, `status` returns `"degraded"`, `ollama_connected` will be `false`, and `model_available` will be `false`.*

---

## 7. Integration Code Examples

### A. Python Client Example (using `httpx`)

```python
import httpx
import uuid

GENAI_BASE_URL = "http://localhost:8000"
SERVICE_API_KEY = "your-service-api-key"

def query_genai(user_message: str, history: list, conversation_id: str) -> dict:
    request_id = str(uuid.uuid4())
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "X-API-Key": SERVICE_API_KEY,
    }
    payload = {
        "request_id": request_id,
        "conversation_id": conversation_id,
        "message": user_message,
        "conversation_history": history,
        "scope": "hybrid",
        "top_k": 5,
        "temperature": 0.2
    }

    with httpx.Client(timeout=60.0) as client:
        response = client.post(f"{GENAI_BASE_URL}/api/v1/generate", json=payload, headers=headers)
        data = response.json()

        if response.status_code == 200 and data.get("status") == "success":
            return {
                "answer": data["answer"],
                "citations": data["sources"],
                "latency_ms": data["execution_metrics"]["latency_ms"],
                "tokens": data["execution_metrics"]["tokens_usage"],
            }
        else:
            error_info = data.get("error", {})
            code = error_info.get("code", "UNKNOWN")
            msg = error_info.get("message", response.text)
            raise RuntimeError(f"GenAI microservice error [{code}]: {msg}")
```

### B. cURL Example

```bash
curl -X POST "http://localhost:8000/api/v1/generate" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-service-api-key" \
  -d '{
    "request_id": "00000000-0000-0000-0000-000000000001",
    "conversation_id": "11111111-1111-1111-1111-111111111111",
    "message": "Summarize the primary keys in the database schema.",
    "conversation_history": [],
    "scope": "hybrid",
    "top_k": 3,
    "temperature": 0.2
  }'
```

### C. Node.js / TypeScript Example

```typescript
import { v4 as uuidv4 } from "uuid";

interface GenerateResponse {
  status: "success" | "error";
  request_id: string;
  answer?: string;
  sources?: Array<{ file_name: string; page?: number; score: number }>;
  error?: { code: string; message: string };
}

async function callGenAI(message: string, history: Array<{ role: string; content: string }>): Promise<string> {
  const res = await fetch("http://localhost:8000/api/v1/generate", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": process.env.GENAI_SERVICE_API_KEY || "",
    },
    body: JSON.stringify({
      request_id: uuidv4(),
      message,
      conversation_history: history,
      scope: "hybrid",
      top_k: 5,
    }),
  });

  const data: GenerateResponse = await res.json();
  if (res.ok && data.status === "success") {
    return data.answer!;
  }
  throw new Error(`GenAI failed with [${data.error?.code}]: ${data.error?.message}`);
}
```

---

## 8. Local Setup & Verification for Backend Developers

To run the GenAI microservice alongside the MIRA backend locally:

```bash
# 1. Start Ollama and verify model
ollama run qwen2.5:7b

# 2. In repository root, activate virtual environment
source .venv/bin/activate

# 3. Configure environment
cp .env.example .env
# Set SERVICE_API_KEY if testing authenticated mode

# 4. Start the FastAPI microservice
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# 5. Verify readiness
curl -s http://localhost:8000/api/v1/health | jq
```
