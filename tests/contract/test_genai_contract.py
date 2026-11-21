import os
import sys
import unittest.mock as mock
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath("backend"))

from app.main import app
from app.core.config import settings
from app.models.query import GenerateRequest, GenerateResponse, RetrievedChunk, SourceCitation

client = TestClient(app)

# ==============================================================================
# 1. Service Authentication Tests (X-Service-Auth)
# ==============================================================================

def test_auth_valid_service_key():
    """Verify that requests with a valid X-Service-Auth header are accepted."""
    original_key = settings.genai_service_key
    try:
        settings.genai_service_key = "maira_super_secret_key_123"
        payload = {
            "prompt": "What is normal form?",
            "request_id": "req_auth_test_1"
        }
        headers = {
            "X-Service-Auth": "maira_super_secret_key_123",
            "X-Request-ID": "req_auth_test_1"
        }
        with mock.patch("app.api.v1.generate.retrieval_service.retrieve") as mock_ret, \
             mock.patch("app.api.v1.generate.get_llm_service") as mock_llm_factory:
            mock_ret.return_value = ([], "Context text", [], {})
            mock_llm = mock.MagicMock()
            mock_llm.generate_answer.return_value = {
                "answer": "Normal forms reduce redundancy.",
                "model_used": "qwen2.5:7b",
                "usage": {"input_tokens": 15, "output_tokens": 8}
            }
            mock_llm_factory.return_value = mock_llm

            response = client.post("/api/v1/generate", json=payload, headers=headers)
            assert response.status_code == 200
            data = response.json()
            assert data["correlation_id"] == "req_auth_test_1"
            assert data["content"] == "Normal forms reduce redundancy."
    finally:
        settings.genai_service_key = original_key

def test_auth_missing_service_key():
    """Verify that missing authentication returns HTTP 401 when service key is configured."""
    original_key = settings.genai_service_key
    try:
        settings.genai_service_key = "maira_super_secret_key_123"
        payload = {
            "prompt": "What is normal form?",
            "request_id": "req_auth_test_2"
        }
        response = client.post("/api/v1/generate", json=payload)
        assert response.status_code == 401
    finally:
        settings.genai_service_key = original_key

def test_auth_invalid_service_key():
    """Verify that an invalid X-Service-Auth header returns HTTP 401."""
    original_key = settings.genai_service_key
    try:
        settings.genai_service_key = "maira_super_secret_key_123"
        payload = {
            "prompt": "What is normal form?",
            "request_id": "req_auth_test_3"
        }
        headers = {"X-Service-Auth": "wrong_invalid_secret"}
        response = client.post("/api/v1/generate", json=payload, headers=headers)
        assert response.status_code == 401
    finally:
        settings.genai_service_key = original_key


# ==============================================================================
# 2. Request Validation Tests (Payload & Parameters)
# ==============================================================================

def test_request_validation_valid_maira_request():
    """Verify that a complete, valid MAIRA Phase 1 payload is accepted and validated."""
    payload = {
        "prompt": "Explain database normalization.",
        "conversation_history": [
            {"role": "user", "content": "What is a relation?"},
            {"role": "assistant", "content": "A relation is a table in relational database theory."}
        ],
        "request_id": "req_valid_123",
        "parameters": {
            "temperature": 0.5,
            "max_tokens": 512,
            "top_p": 0.9
        }
    }
    with mock.patch("app.api.v1.generate.retrieval_service.retrieve") as mock_ret, \
         mock.patch("app.api.v1.generate.get_llm_service") as mock_llm_factory:
        mock_ret.return_value = ([], "Context text", [], {})
        mock_llm = mock.MagicMock()
        mock_llm.generate_answer.return_value = {
            "answer": "Normalization organizes database tables.",
            "model_used": "qwen2.5:7b",
            "usage": {"input_tokens": 40, "output_tokens": 12}
        }
        mock_llm_factory.return_value = mock_llm

        response = client.post("/api/v1/generate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["content"] == "Normalization organizes database tables."
        assert data["correlation_id"] == "req_valid_123"
        assert data["model_version"] == "qwen2.5:7b"
        assert data["token_count"] == 12

def test_request_validation_missing_prompt():
    """Verify that omitting the prompt field returns HTTP 422."""
    payload = {
        "request_id": "req_no_prompt",
        "conversation_history": []
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 422

def test_request_validation_empty_prompt():
    """Verify that an empty or whitespace-only prompt returns HTTP 422."""
    payload = {
        "prompt": "   ",
        "request_id": "req_empty_prompt"
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 422

def test_request_validation_invalid_conversation_role():
    """Verify that unauthorized conversation roles (e.g. 'system', 'admin') return HTTP 422."""
    payload = {
        "prompt": "Explain database normalization.",
        "request_id": "req_bad_role",
        "conversation_history": [
            {"role": "system", "content": "You are a database bot."}
        ]
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 422

def test_request_validation_invalid_temperature():
    """Verify that out-of-range temperature returns HTTP 422."""
    payload = {
        "prompt": "Explain database normalization.",
        "request_id": "req_bad_temp",
        "parameters": {"temperature": 3.5}  # Allowed: 0.0 - 2.0
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 422

def test_request_validation_invalid_max_tokens():
    """Verify that out-of-range max_tokens returns HTTP 422."""
    payload = {
        "prompt": "Explain database normalization.",
        "request_id": "req_bad_tokens",
        "parameters": {"max_tokens": 0}  # Allowed: >= 1
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 422

def test_request_validation_invalid_top_p():
    """Verify that out-of-range top_p returns HTTP 422."""
    payload = {
        "prompt": "Explain database normalization.",
        "request_id": "req_bad_top_p",
        "parameters": {"top_p": 1.5}  # Allowed: 0.0 - 1.0
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 422

def test_request_validation_empty_request_id():
    """Verify that an empty request_id returns HTTP 422."""
    payload = {
        "prompt": "Explain database normalization.",
        "request_id": "   "
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 422

def test_request_validation_header_payload_id_mismatch():
    """Verify that conflicting X-Request-ID and request_id values return HTTP 400."""
    payload = {
        "prompt": "Explain database normalization.",
        "request_id": "req_payload_123"
    }
    headers = {
        "X-Request-ID": "req_header_456"
    }
    response = client.post("/api/v1/generate", json=payload, headers=headers)
    assert response.status_code == 400
    data = response.json()
    assert "Conflicting request IDs" in data["error"]["message"]


# ==============================================================================
# 3. Exact MAIRA Response Contract Tests
# ==============================================================================

def test_response_contract_fields_and_types():
    """Verify all four required response fields and their types."""
    req_id = "req_contract_verify_999"
    payload = {
        "prompt": "What is relational algebra?",
        "request_id": req_id
    }
    with mock.patch("app.api.v1.generate.retrieval_service.retrieve") as mock_ret, \
         mock.patch("app.api.v1.generate.get_llm_service") as mock_llm_factory:
        mock_ret.return_value = ([], "Context text", [], {})
        mock_llm = mock.MagicMock()
        mock_llm.generate_answer.return_value = {
            "answer": "Relational algebra is a procedural query language.",
            "model_used": "qwen2.5:7b",
            "usage": {"input_tokens": 20, "output_tokens": 42}
        }
        mock_llm_factory.return_value = mock_llm

        response = client.post("/api/v1/generate", json=payload)
        assert response.status_code == 200
        data = response.json()

        # Strict checks on the 4 required MAIRA fields
        assert "content" in data
        assert isinstance(data["content"], str)
        assert data["content"] == "Relational algebra is a procedural query language."

        assert "model_version" in data
        assert isinstance(data["model_version"], str)
        assert data["model_version"] == "qwen2.5:7b"

        assert "token_count" in data
        assert isinstance(data["token_count"], int)
        assert data["token_count"] == 42

        assert "correlation_id" in data
        assert isinstance(data["correlation_id"], str)
        assert data["correlation_id"] == req_id


# ==============================================================================
# 4. Failure & Resilience Handling Tests
# ==============================================================================

def test_failure_handling_ollama_unavailable_returns_502():
    """Verify that Ollama connection failure returns HTTP 502 with structured error."""
    import httpx
    payload = {
        "prompt": "Test ollama down",
        "request_id": "req_down_502"
    }
    with mock.patch("app.api.v1.generate.retrieval_service.retrieve") as mock_ret, \
         mock.patch("app.services.ollama_service.httpx.Client.post") as mock_post:
        mock_ret.return_value = ([], "Context", [], {})
        mock_post.side_effect = httpx.ConnectError("Connection refused by Ollama daemon")

        response = client.post("/api/v1/generate", json=payload)
        assert response.status_code == 502
        data = response.json()
        assert data["status"] == "error"
        assert data["error"]["code"] == "MODEL_UNAVAILABLE"

def test_failure_handling_model_timeout_returns_504():
    """Verify that inference timeout returns HTTP 504."""
    import httpx
    payload = {
        "prompt": "Test timeout query",
        "request_id": "req_timeout_504"
    }
    with mock.patch("app.api.v1.generate.retrieval_service.retrieve") as mock_ret, \
         mock.patch("app.services.ollama_service.httpx.Client.post") as mock_post:
        mock_ret.return_value = ([], "Context", [], {})
        mock_post.side_effect = httpx.TimeoutException("Ollama generation timed out")

        response = client.post("/api/v1/generate", json=payload)
        assert response.status_code == 504
        data = response.json()
        assert data["status"] == "error"
        assert data["error"]["code"] == "TIMEOUT"

def test_failure_handling_retrieval_error_returns_500():
    """Verify that internal retrieval failure returns HTTP 500 without leaking stack trace."""
    payload = {
        "prompt": "Test retrieval crash",
        "request_id": "req_retrieval_crash"
    }
    with mock.patch("app.api.v1.generate.retrieval_service.retrieve") as mock_ret:
        mock_ret.side_effect = RuntimeError("ChromaDB index corrupted or missing")

        response = client.post("/api/v1/generate", json=payload)
        assert response.status_code == 500
        data = response.json()
        assert data["status"] == "error"
        assert data["error"]["code"] == "RETRIEVAL_ERROR"
        assert "ChromaDB index corrupted" not in data["error"]["message"]


# ==============================================================================
# 5. RAG Pipeline Integration & Parameter Mapping Tests
# ==============================================================================

def test_rag_integration_conversation_history_and_params_reach_service():
    """Verify that supplied conversation history and generation parameters reach Ollama service."""
    payload = {
        "prompt": "Explain BCNF in detail.",
        "request_id": "req_rag_check_1",
        "conversation_history": [
            {"role": "user", "content": "What is 3NF?"},
            {"role": "assistant", "content": "3NF removes transitive dependencies."}
        ],
        "parameters": {
            "temperature": 0.3,
            "max_tokens": 400,
            "top_p": 0.85
        }
    }
    with mock.patch("app.api.v1.generate.retrieval_service.retrieve") as mock_ret, \
         mock.patch("app.api.v1.generate.get_llm_service") as mock_llm_factory:
        mock_ret.return_value = ([], "Fake BCNF context", [
            SourceCitation(source_type="pdf", file_name="dbms.pdf", page=4)
        ], {})
        mock_llm = mock.MagicMock()
        mock_llm.generate_answer.return_value = {
            "answer": "BCNF is a stricter form of 3NF.",
            "model_used": "qwen2.5:7b",
            "usage": {"input_tokens": 120, "output_tokens": 55}
        }
        mock_llm_factory.return_value = mock_llm

        response = client.post("/api/v1/generate", json=payload)
        assert response.status_code == 200

        # Assert correct arguments passed to generate_answer
        mock_llm.generate_answer.assert_called_once()
        call_kwargs = mock_llm.generate_answer.call_args[1]
        assert call_kwargs["query"] == "Explain BCNF in detail."
        assert call_kwargs["context"] == "Fake BCNF context"
        assert call_kwargs["conversation_history"] == [
            {"role": "user", "content": "What is 3NF?"},
            {"role": "assistant", "content": "3NF removes transitive dependencies."}
        ]
        assert call_kwargs["parameters"] == {
            "temperature": 0.3,
            "max_tokens": 400,
            "top_p": 0.85
        }

def test_rag_end_to_end_actual_pipeline_integration():
    """
    Integration test verifying that POST /api/v1/generate calls the real retrieval pipeline
    and ChromaDB vector store without mocking the retrieval service.
    """
    payload = {
        "prompt": "What is database normalization according to the notes?",
        "request_id": "req_actual_rag_int_1"
    }
    with mock.patch("app.api.v1.generate.get_llm_service") as mock_llm_factory:
        mock_llm = mock.MagicMock()
        mock_llm.generate_answer.return_value = {
            "answer": "Database normalization is the process of decomposing relations.",
            "model_used": "qwen2.5:7b",
            "usage": {"input_tokens": 250, "output_tokens": 30}
        }
        mock_llm_factory.return_value = mock_llm

        response = client.post("/api/v1/generate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["correlation_id"] == "req_actual_rag_int_1"
        assert data["content"] == "Database normalization is the process of decomposing relations."

        # Verify real retrieval was performed and context was passed to LLM
        call_kwargs = mock_llm.generate_answer.call_args[1]
        assert "context" in call_kwargs
        assert len(call_kwargs["context"]) > 0
        assert "Normalization" in call_kwargs["context"] or "SOURCE" in call_kwargs["context"]
