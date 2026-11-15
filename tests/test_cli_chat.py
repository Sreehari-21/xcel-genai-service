import os
import sys
import uuid
import pytest
from unittest.mock import patch, MagicMock

# Ensure backend and scripts are in path
sys.path.insert(0, os.path.abspath("backend"))
sys.path.insert(0, os.path.abspath("scripts"))

from scripts.cli_chat import XcelTerminalChat

@pytest.fixture
def cli():
    return XcelTerminalChat(
        base_url="http://localhost:8000",
        api_key="test-api-key",
        scope="hybrid",
        top_k=4,
        timeout=10.0
    )

def test_cli_initialization(cli):
    assert cli.base_url == "http://localhost:8000"
    assert cli.api_key == "test-api-key"
    assert cli.scope == "hybrid"
    assert cli.top_k == 4
    assert cli.conversation_id.startswith("conv_")
    assert len(cli.conversation_history) == 0

    headers = cli.get_headers()
    assert headers["Content-Type"] == "application/json"
    assert headers["X-API-Key"] == "test-api-key"

def test_cli_health_check_online(cli):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "status": "healthy",
        "service": "xcel-rag",
        "version": "2.0.0",
        "ollama_connected": True
    }
    with patch("httpx.Client.get", return_value=mock_resp):
        res = cli.check_health()
        assert res is not None
        assert res["status"] == "healthy"
        assert res["ollama_connected"] is True

def test_cli_health_check_offline(cli):
    import httpx
    with patch("httpx.Client.get", side_effect=httpx.ConnectError("Connection refused")):
        res = cli.check_health()
        assert res is None

def test_cli_send_message_success_and_history(cli, capsys):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "request_id": "req_12345",
        "status": "success",
        "response": "Database normalization is the process of structuring relational tables.",
        "model": "qwen2.5:7b",
        "usage": {"input_tokens": 120, "output_tokens": 25},
        "sources": [
            {
                "source_type": "pdf",
                "file_name": "dbms.pdf",
                "page": 1,
                "score": 0.95,
                "snippet": "Normalization eliminates anomalies..."
            }
        ],
        "retrieval_metadata": {"latency_ms": 150.0}
    }

    with patch("httpx.Client.post", return_value=mock_resp) as mock_post:
        cli.send_message("Explain normalization")

        # Verify request sent
        assert mock_post.called
        call_args = mock_post.call_args
        payload = call_args.kwargs["json"]
        assert payload["message"] == "Explain normalization"
        assert payload["conversation_id"] == cli.conversation_id
        assert payload["scope"] == "hybrid"

    # Verify history recorded
    assert len(cli.conversation_history) == 2
    assert cli.conversation_history[0] == {"role": "user", "content": "Explain normalization"}
    assert cli.conversation_history[1] == {
        "role": "assistant",
        "content": "Database normalization is the process of structuring relational tables."
    }

    # Verify output rendered
    captured = capsys.readouterr().out
    assert "Assistant (qwen2.5:7b)" in captured
    assert "Database normalization" in captured
    assert "dbms.pdf" in captured
    assert "Page 1" in captured

def test_cli_conversation_turns_sent_to_backend(cli):
    cli.conversation_history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi, how can I help you?"}
    ]

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "status": "success",
        "response": "I see you said hello earlier.",
        "model": "qwen2.5:7b"
    }

    with patch("httpx.Client.post", return_value=mock_resp) as mock_post:
        cli.send_message("What did I say earlier?")
        payload = mock_post.call_args.kwargs["json"]
        assert len(payload["conversation_history"]) == 2
        assert payload["conversation_history"][0]["content"] == "Hello"

def test_cli_clear_command(cli, capsys):
    cli.conversation_history = [{"role": "user", "content": "q1"}]
    old_conv_id = cli.conversation_id
    cli.clear_history()

    assert len(cli.conversation_history) == 0
    assert cli.conversation_id != old_conv_id
    captured = capsys.readouterr().out
    assert "Conversation history cleared" in captured

def test_cli_handle_http_errors(cli, capsys):
    mock_resp_401 = MagicMock()
    mock_resp_401.status_code = 401
    mock_resp_401.json.return_value = {
        "error": {"code": "UNAUTHORIZED", "message": "Missing or invalid API key"}
    }
    with patch("httpx.Client.post", return_value=mock_resp_401):
        cli.send_message("Who are you?")

    captured = capsys.readouterr().out
    assert "Server Error [401 - UNAUTHORIZED]" in captured
    assert "Missing or invalid API key" in captured

def test_cli_handle_connection_refused(cli, capsys):
    import httpx
    with patch("httpx.Client.post", side_effect=httpx.ConnectError("Connection refused")):
        cli.send_message("Ping?")

    captured = capsys.readouterr().out
    assert "Connection Error: Unable to reach" in captured
    assert "Please verify that the FastAPI backend is running" in captured
