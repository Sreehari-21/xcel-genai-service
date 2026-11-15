"""
Xcel RAG GenAI Microservice — Backend Integration Client Example
================================================================
This module illustrates how another backend service (e.g. FastAPI, Django, Flask, or Node)
can integrate with the independent Xcel RAG GenAI microservice via standard HTTP REST calls.

Architecture:
Frontend --> Main Backend App --> XcelGenAIClient --> Xcel RAG Microservice (:8000)
"""

import os
import sys
import time
from typing import Optional, Dict, Any, List
from contextlib import contextmanager
import httpx

class GenAIClientError(Exception):
    """Base exception for GenAI client operations."""
    pass

class GenAIAuthenticationError(GenAIClientError):
    """Raised when authentication fails (HTTP 401)."""
    pass

class GenAITimeoutError(GenAIClientError):
    """Raised when an API request exceeds the configured timeout."""
    pass

class GenAIAPIError(GenAIClientError):
    """Raised when the GenAI service returns a 4xx or 5xx HTTP error."""
    def __init__(self, status_code: int, message: str, details: Optional[Any] = None):
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message
        self.details = details

class XcelGenAIClient:
    """
    HTTP Client for consuming the Xcel RAG GenAI Microservice.
    Provides methods for health checking, document management, hybrid queries,
    and developer diagnostics.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: Optional[str] = None,
        timeout: float = 45.0,
        http_client: Optional[httpx.Client] = None
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._http_client = http_client

    @contextmanager
    def _client_session(self, timeout: float):
        if self._http_client:
            yield self._http_client
        else:
            with httpx.Client(timeout=timeout) as client:
                yield client

    def _get_headers(self) -> Dict[str, str]:
        headers = {
            "Accept": "application/json",
            "User-Agent": "MainBackendApp/1.0"
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def check_health(self) -> Dict[str, Any]:
        """
        Check liveness and inspect vector store and LLM provider statistics.
        GET /api/v1/health
        """
        url = f"{self.base_url}/api/v1/health"
        try:
            with self._client_session(timeout=10.0) as client:
                res = client.get(url, headers=self._get_headers())
                if res.status_code == 200:
                    return res.json()
                raise GenAIAPIError(res.status_code, res.text)
        except httpx.ConnectError as e:
            raise GenAIClientError(f"Cannot connect to GenAI service at {self.base_url}: {e}")
        except httpx.TimeoutException:
            raise GenAITimeoutError(f"Health check timed out after 10.0 seconds")

    def upload_document(self, file_path: str) -> Dict[str, Any]:
        """
        Upload and index a PDF or CSV document.
        POST /api/v1/documents/upload
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Local file not found: {file_path}")

        file_name = os.path.basename(file_path)
        ext = file_name.split(".")[-1].lower()
        mime_type = "application/pdf" if ext == "pdf" else "text/csv"

        url = f"{self.base_url}/api/v1/documents/upload"
        try:
            with open(file_path, "rb") as f:
                files = {"file": (file_name, f, mime_type)}
                with self._client_session(timeout=self.timeout) as client:
                    res = client.post(url, files=files, headers=self._get_headers())

                    if res.status_code == 200:
                        return res.json()
                    elif res.status_code == 401:
                        raise GenAIAuthenticationError("Authentication failed: invalid or missing API key.")
                    else:
                        error_detail = res.json().get("detail", res.text) if res.headers.get("content-type") == "application/json" else res.text
                        raise GenAIAPIError(res.status_code, error_detail)

        except httpx.TimeoutException:
            raise GenAITimeoutError(f"Document upload timed out after {self.timeout}s")
        except httpx.ConnectError as e:
            raise GenAIClientError(f"Connection failed: {e}")

    def list_documents(self) -> List[Dict[str, Any]]:
        """
        List all indexed documents with page/row and chunk counts.
        GET /api/v1/documents
        """
        url = f"{self.base_url}/api/v1/documents"
        try:
            with self._client_session(timeout=15.0) as client:
                res = client.get(url, headers=self._get_headers())
                if res.status_code == 200:
                    return res.json().get("documents", [])
                elif res.status_code == 401:
                    raise GenAIAuthenticationError("Authentication failed.")
                raise GenAIAPIError(res.status_code, res.text)
        except httpx.TimeoutException:
            raise GenAITimeoutError("Listing documents timed out")

    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document and purge all associated vector embeddings.
        DELETE /api/v1/documents/{document_id}
        """
        url = f"{self.base_url}/api/v1/documents/{document_id}"
        try:
            with self._client_session(timeout=15.0) as client:
                res = client.delete(url, headers=self._get_headers())
                if res.status_code == 200:
                    return True
                elif res.status_code == 404:
                    return False
                elif res.status_code == 401:
                    raise GenAIAuthenticationError("Authentication failed.")
                raise GenAIAPIError(res.status_code, res.text)
        except httpx.TimeoutException:
            raise GenAITimeoutError("Delete operation timed out")

    def generate(
        self,
        message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        conversation_id: Optional[str] = None,
        request_id: Optional[str] = None,
        scope: str = "hybrid",
        top_k: int = 5,
        temperature: float = 0.2,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute grounded RAG generation via POST /api/v1/generate.
        Designed specifically for integration with the main MIRA conversation backend.

        Args:
            message: User's natural language question/instruction.
            conversation_history: List of preceding dialogue turns [{'role': 'user'|'assistant', 'content': '...'}].
            conversation_id: Optional conversation UUID.
            request_id: Client-provided UUID to preserve end-to-end distributed trace.
            scope: Retrieval domain ('hybrid', 'pdf', 'csv').
            top_k: Number of context passages to retrieve.
            temperature: LLM sampling temperature (0.0 to 1.0).
            user_id: Optional upstream user UUID.
            session_id: Optional upstream session UUID.

        Returns:
            Dict containing status, request_id, answer, sources, retrieval_metadata, and execution_metrics.
        """
        import uuid
        url = f"{self.base_url}/api/v1/generate"
        payload: Dict[str, Any] = {
            "request_id": request_id or str(uuid.uuid4()),
            "message": message,
            "conversation_history": conversation_history or [],
            "scope": scope,
            "top_k": top_k,
            "temperature": temperature,
        }
        if conversation_id:
            payload["conversation_id"] = conversation_id
        if user_id:
            payload["user_id"] = user_id
        if session_id:
            payload["session_id"] = session_id

        try:
            with self._client_session(timeout=self.timeout) as client:
                res = client.post(url, json=payload, headers=self._get_headers())

                if res.status_code == 200:
                    data = res.json()
                    if data.get("status") == "error":
                        err = data.get("error", {})
                        raise GenAIAPIError(
                            200,
                            f"[{err.get('code', 'UNKNOWN')}] {err.get('message', 'Generation failed')}",
                            details=err
                        )
                    return data
                elif res.status_code == 401:
                    raise GenAIAuthenticationError("Authentication failed: invalid or missing API key.")
                else:
                    try:
                        err_json = res.json()
                        err_detail = err_json.get("error", {}).get("message") or err_json.get("detail", res.text)
                    except Exception:
                        err_detail = res.text
                    raise GenAIAPIError(res.status_code, err_detail)

        except httpx.TimeoutException:
            raise GenAITimeoutError(f"Inference request timed out after {self.timeout}s")
        except httpx.ConnectError as e:
            raise GenAIClientError(f"Connection failed: {e}")

    def query(
        self,
        query: str,
        top_k: int = 5,
        scope: str = "hybrid",
        conversation_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Submit a natural language question across indexed PDF & CSV datasets.
        POST /api/v1/query
        """
        url = f"{self.base_url}/api/v1/query"
        payload = {
            "query": query,
            "top_k": top_k,
            "scope": scope,
            "conversation_id": conversation_id
        }

        try:
            with self._client_session(timeout=self.timeout) as client:
                res = client.post(url, json=payload, headers=self._get_headers())

                if res.status_code == 200:
                    return res.json()
                elif res.status_code == 401:
                    raise GenAIAuthenticationError("Authentication failed.")
                else:
                    err_msg = res.json().get("detail", res.text) if res.headers.get("content-type") == "application/json" else res.text
                    raise GenAIAPIError(res.status_code, err_msg)

        except httpx.TimeoutException:
            raise GenAITimeoutError(f"Query execution timed out after {self.timeout}s")
        except httpx.ConnectError as e:
            raise GenAIClientError(f"Connection failed: {e}")

    def get_query_trace(self, request_id: str) -> Dict[str, Any]:
        """
        Retrieve developer pipeline diagnostics for a given request_id.
        GET /api/v1/query/{request_id}/trace
        """
        url = f"{self.base_url}/api/v1/query/{request_id}/trace"
        try:
            with self._client_session(timeout=15.0) as client:
                res = client.get(url, headers=self._get_headers())
                if res.status_code == 200:
                    return res.json()
                elif res.status_code == 404:
                    raise GenAIAPIError(404, f"Trace for request {request_id} not found.")
                elif res.status_code == 401:
                    raise GenAIAuthenticationError("Authentication failed.")
                raise GenAIAPIError(res.status_code, res.text)
        except httpx.TimeoutException:
            raise GenAITimeoutError("Trace retrieval timed out")


def demonstrate_integration():
    """Example workflow demonstrating how another backend team interacts with Xcel RAG."""
    client = XcelGenAIClient(base_url="http://127.0.0.1:8000", api_key=os.getenv("SERVICE_API_KEY"))

    print("=" * 60)
    print("Xcel RAG Microservice Integration Demonstration")
    print("=" * 60)

    # 1. Health Probe (including Ollama status)
    try:
        health = client.check_health()
        print(f"[✓] Microservice Status: {health.get('status')}")
        print(f"    Version: {health.get('version')}")
        print(f"    Active LLM: {health.get('llm_provider')} ({health.get('configured_model')})")
        print(f"    Ollama Connected: {health.get('ollama_connected')} | Model Available: {health.get('model_available')}")
        print(f"    Total Documents Indexed: {health.get('total_documents')}")
    except GenAIClientError as e:
        print(f"[!] Health check failed: {e}")
        return

    # 2. Main Backend Contract: POST /api/v1/generate
    print("\n" + "-" * 60)
    print("Testing MIRA Backend Contract: POST /api/v1/generate")
    print("-" * 60)
    gen_query = "What is database normalization and what are the benefits of 2NF and 3NF?"
    history = [
        {"role": "user", "content": "I am designing a relational database schema for high-throughput orders."},
        {"role": "assistant", "content": "Designing for high throughput requires proper normalization to eliminate redundancy while balancing join complexity."}
    ]
    caller_uuid = "12345678-1234-5678-1234-567812345678"

    try:
        gen_res = client.generate(
            message=gen_query,
            conversation_history=history,
            request_id=caller_uuid,
            scope="hybrid",
            top_k=3,
            temperature=0.2
        )
        print(f"[✓] Generate Success:")
        print(f"    Preserved Caller Request ID: {gen_res.get('request_id')}")
        print(f"    Status: {gen_res.get('status')}")
        print(f"\nGenerated Answer:\n{gen_res.get('answer')}\n")
        print("Citations (Grounded Sources):")
        for src in gen_res.get("sources", []):
            page_or_row = f"Page {src['page']}" if src.get("page") else f"Row {src.get('row')}"
            print(f"  - [{src['source_type'].upper()}] {src['file_name']} ({page_or_row}) — Score: {src.get('score')}")
        metrics = gen_res.get("execution_metrics", {})
        print(f"\nMetrics: Latency = {metrics.get('latency_ms')} ms, Tokens = {metrics.get('tokens_usage')}")
    except GenAIClientError as e:
        print(f"[!] Generate API failed: {e}")

    # 3. Document Upload Example
    sample_pdf = "./data/samples/dbms.pdf"
    if os.path.exists(sample_pdf):
        try:
            print(f"\n[+] Uploading sample document: {sample_pdf}...")
            upload_res = client.upload_document(sample_pdf)
            print(f"[✓] Document Uploaded: {upload_res['file_name']} (ID: {upload_res['document_id']})")
            print(f"    Chunks Indexed: {upload_res['chunk_count']}, Pages: {upload_res.get('page_count')}")
        except GenAIClientError as e:
            print(f"[!] Upload error: {e}")

    # 4. Legacy Query Execution Example (POST /api/v1/query)
    test_query = "What is database normalization and what are the benefits of 2NF and 3NF?"
    print(f"\n[+] Executing Legacy UI Query: '{test_query}'...")
    try:
        response = client.query(query=test_query, top_k=5, scope="hybrid")
        request_id = response["request_id"]
        print(f"[✓] Query Success (Request ID: {request_id})")
        print(f"\nGenerated Answer:\n{response['answer']}\n")

        print("Citations:")
        for src in response.get("sources", []):
            page_or_row = f"Page {src['page']}" if src.get("page") else f"Row {src.get('row')}"
            print(f"  - [{src['source_type'].upper()}] {src['file_name']} ({page_or_row}) — Match: {src.get('score')}")

        print(f"\nMetrics:")
        print(f"  Latency: {response.get('execution_metrics', {}).get('total_latency_ms')} ms")
        print(f"  Tokens: {response.get('execution_metrics', {}).get('tokens_usage')}")

        # 5. Diagnostics Trace Retrieval
        print(f"\n[+] Fetching Developer Diagnostic Trace for {request_id}...")
        trace_data = client.get_query_trace(request_id)
        print(f"[✓] Trace Retrieved:")
        print(f"    Query Type Classified: {trace_data.get('trace', {}).get('analysis', {}).get('query_type')}")
        print(f"    Candidates Retrieved: {len(trace_data.get('trace', {}).get('retrieved_candidates', []))}")

    except GenAIClientError as e:
        print(f"[!] Query failed: {e}")

if __name__ == "__main__":
    demonstrate_integration()
