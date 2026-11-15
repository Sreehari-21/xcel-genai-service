import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
import httpx

from app.main import app
from app.core.config import settings

client = TestClient(app)

# ------------------------------------------------------------------------------
# 1. Successful Generation
# ------------------------------------------------------------------------------
def test_generate_success_grounded_answer():
    payload = {
        "request_id": "test-gen-001",
        "conversation_id": "conv-test-001",
        "message": "What is normalization in database systems?",
        "conversation_history": [
            {"role": "user", "content": "Hello, I am asking database questions."},
            {"role": "assistant", "content": "Sure, I am ready to help you with database concepts."}
        ]
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["request_id"] == "test-gen-001"
    assert len(data["response"]) > 0
    assert "qwen2.5:7b" in data["model"]
    assert "input_tokens" in data["usage"]
    assert "output_tokens" in data["usage"]
    assert data["usage"]["input_tokens"] > 0
    # Citations and metadata
    assert "sources" in data
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) > 0

# ------------------------------------------------------------------------------
# 2. Invalid Request Payload
# ------------------------------------------------------------------------------
def test_generate_invalid_request_payload():
    # Empty message
    res_empty_msg = client.post(
        "/api/v1/generate",
        json={"request_id": "req-invalid-1", "message": "   "}
    )
    assert res_empty_msg.status_code in [400, 422]
    data = res_empty_msg.json()
    assert data["status"] == "error"
    assert data["error"]["code"] == "INVALID_REQUEST"
    assert data["request_id"] == "req-invalid-1"

    # Missing message field entirely
    res_no_msg = client.post(
        "/api/v1/generate",
        json={"request_id": "req-invalid-2"}
    )
    assert res_no_msg.status_code in [400, 422]
    data_no_msg = res_no_msg.json()
    assert data_no_msg["status"] == "error"
    assert data_no_msg["error"]["code"] == "INVALID_REQUEST"

# ------------------------------------------------------------------------------
# 3. Missing or Invalid Authentication
# ------------------------------------------------------------------------------
def test_generate_authentication_enforcement():
    orig_key = settings.service_api_key
    try:
        settings.service_api_key = "mira-secret-token-777"

        # Missing authentication -> 401
        res_unauth = client.post(
            "/api/v1/generate",
            json={"request_id": "req-auth-1", "message": "What is 1NF?"}
        )
        assert res_unauth.status_code == 401
        data = res_unauth.json()
        assert data["status"] == "error"
        assert data["error"]["code"] == "UNAUTHORIZED"
        assert "Unauthorized" in data["error"]["message"]

        # Invalid key -> 401
        res_bad_key = client.post(
            "/api/v1/generate",
            json={"request_id": "req-auth-2", "message": "What is 1NF?"},
            headers={"X-API-Key": "wrong-token"}
        )
        assert res_bad_key.status_code == 401
        assert res_bad_key.json()["error"]["code"] == "UNAUTHORIZED"

        # Valid X-API-Key -> 200
        res_auth_header = client.post(
            "/api/v1/generate",
            json={"request_id": "req-auth-3", "message": "What is 1NF?"},
            headers={"X-API-Key": "mira-secret-token-777"}
        )
        assert res_auth_header.status_code == 200
        assert res_auth_header.json()["status"] == "success"

        # Valid Authorization: Bearer -> 200
        res_bearer = client.post(
            "/api/v1/generate",
            json={"request_id": "req-auth-4", "message": "What is 1NF?"},
            headers={"Authorization": "Bearer mira-secret-token-777"}
        )
        assert res_bearer.status_code == 200
        assert res_bearer.json()["status"] == "success"

    finally:
        settings.service_api_key = orig_key

# ------------------------------------------------------------------------------
# 4. Model Unavailable (Mocked)
# ------------------------------------------------------------------------------
def test_generate_model_unavailable_error():
    with patch("httpx.Client.post") as mock_post:
        mock_post.side_effect = httpx.ConnectError("Connection refused to Ollama daemon")

        response = client.post(
            "/api/v1/generate",
            json={"request_id": "req-err-502", "message": "What is normalization?"}
        )
        assert response.status_code == 502
        data = response.json()
        assert data["status"] == "error"
        assert data["error"]["code"] == "MODEL_UNAVAILABLE"
        assert "unavailable" in data["error"]["message"].lower()
        assert data["request_id"] == "req-err-502"

# ------------------------------------------------------------------------------
# 5. Empty or Irrelevant Retrieval Results
# ------------------------------------------------------------------------------
def test_generate_empty_or_irrelevant_retrieval():
    payload = {
        "request_id": "req-empty-retrieval",
        "message": "xyz987quantumsuperconductorfluxnonexistenttopic",
        "top_k": 3
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["request_id"] == "req-empty-retrieval"
    assert "response" in data
    # Model should gracefully handle sparse context without failing
    assert len(data["response"]) > 0

# ------------------------------------------------------------------------------
# 6. Conversation History Handling
# ------------------------------------------------------------------------------
def test_generate_conversation_history_handling():
    history = [
        {"role": "user", "content": "What is the DBMS syllabus?"},
        {"role": "assistant", "content": "The syllabus covers Normalization, Relational Algebra, and SQL."},
        {"role": "user", "content": "Can you elaborate on the first topic?"}
    ]
    payload = {
        "request_id": "req-history-test",
        "conversation_id": "conv-history-1",
        "message": "Give me details on 1NF and 2NF.",
        "conversation_history": history
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["request_id"] == "req-history-test"
    assert data["conversation_id"] == "conv-history-1"

# ------------------------------------------------------------------------------
# 7. Request ID Preservation
# ------------------------------------------------------------------------------
def test_generate_request_id_preservation():
    caller_uuid = "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
    payload = {
        "request_id": caller_uuid,
        "message": "Who scored 95 in DBMS?"
    }
    response = client.post("/api/v1/generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["request_id"] == caller_uuid
    assert data["status"] == "success"

# ------------------------------------------------------------------------------
# 8. Timeout Error Handling (Mocked)
# ------------------------------------------------------------------------------
def test_generate_timeout_error_handling():
    with patch("httpx.Client.post") as mock_post:
        mock_post.side_effect = httpx.TimeoutException("Inference request exceeded 60s")

        response = client.post(
            "/api/v1/generate",
            json={"request_id": "req-timeout-504", "message": "What is normalization?"}
        )
        assert response.status_code == 504
        data = response.json()
        assert data["status"] == "error"
        assert data["error"]["code"] == "TIMEOUT"
        assert "timed out" in data["error"]["message"].lower()
        assert data["request_id"] == "req-timeout-504"

# ------------------------------------------------------------------------------
# 9. Health Check with Ollama Connectivity Status
# ------------------------------------------------------------------------------
def test_v1_health_endpoint_with_ollama_status():
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["service"] == "xcel-rag"
    assert "ollama_connected" in data
    assert "model_available" in data
    assert isinstance(data["ollama_connected"], bool)
    assert data["configured_model"] == "qwen2.5:7b"

# ------------------------------------------------------------------------------
# 10. Existing API Regression Tests
# ------------------------------------------------------------------------------
def test_existing_endpoints_remain_functional():
    # Root health
    r_health = client.get("/health")
    assert r_health.status_code == 200

    # Documents listing
    r_docs = client.get("/api/v1/documents")
    assert r_docs.status_code == 200

    # Internal RAG query endpoint
    r_query = client.post(
        "/api/v1/query",
        json={"query": "What is normalization?", "top_k": 3}
    )
    assert r_query.status_code == 200
    q_data = r_query.json()
    assert "answer" in q_data
    assert "sources" in q_data

