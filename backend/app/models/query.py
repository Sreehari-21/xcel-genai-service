import uuid
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

class QueryRequest(BaseModel):
    query: str
    top_k: int = 8
    conversation_id: Optional[str] = None
    scope: Optional[str] = Field(default="hybrid", description="Retrieval scope: 'hybrid', 'pdf', or 'csv'")
    filters: Optional[Dict[str, Any]] = Field(default_factory=dict)

class SourceCitation(BaseModel):
    source_type: str  # 'pdf', 'csv', 'csv_schema'
    file_name: str
    document_id: Optional[str] = None
    page: Optional[int] = None
    row: Optional[int] = None
    chunk_id: Optional[str] = None
    snippet: Optional[str] = None
    score: Optional[float] = None

class RetrievedChunk(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any]
    score: float
    rank: int

class QueryResponse(BaseModel):
    request_id: str = Field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    answer: str
    sources: List[SourceCitation]
    retrieval_metadata: Dict[str, Any] = Field(default_factory=dict)
    execution_metrics: Dict[str, Any] = Field(default_factory=dict)
    conversation_id: Optional[str] = None
    
    # Backwards compatibility fields for frontend & legacy consumers
    retrieved_chunks: Optional[List[RetrievedChunk]] = None
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    pipeline_trace: Optional[Dict[str, Any]] = None

class QueryTraceResponse(BaseModel):
    request_id: str
    query: str
    scope: Optional[str] = None
    created_at: str
    total_latency_ms: float
    llm_provider: str
    llm_model: str
    tokens_usage: Dict[str, int] = Field(default_factory=dict)
    trace: Dict[str, Any]

# ------------------------------------------------------------------------------
# MIRA Conversation AI Backend Integration Models (POST /api/v1/generate)
# ------------------------------------------------------------------------------

class ConversationMessage(BaseModel):
    role: str = Field(..., description="Message role: 'user', 'assistant', or 'system'")
    content: str = Field(..., description="Text content of the message")

class GenerateRequest(BaseModel):
    request_id: Optional[str] = Field(
        default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}",
        description="Caller-provided unique request identifier"
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Caller-provided conversation/session tracking ID"
    )
    message: str = Field(
        ...,
        min_length=1,
        description="User's latest message or inquiry"
    )
    conversation_history: Optional[List[ConversationMessage]] = Field(
        default_factory=list,
        description="Optional list of earlier conversation turns"
    )
    top_k: Optional[int] = Field(
        default=8,
        ge=1,
        le=50,
        description="Maximum number of context chunks to retrieve"
    )
    scope: Optional[str] = Field(
        default="hybrid",
        description="Retrieval scope: 'hybrid', 'pdf', or 'csv'"
    )
    filters: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Optional metadata filters (e.g. {'document_name': 'dbms.pdf'})"
    )

class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, description="Number of tokens in prompt/context")
    output_tokens: int = Field(default=0, description="Number of tokens in generated answer")

class GenerateResponse(BaseModel):
    request_id: str = Field(..., description="Echoes caller's request_id")
    status: str = Field(default="success", description="Generation status ('success')")
    response: str = Field(..., description="Grounded answer text synthesized from context")
    model: str = Field(..., description="Active LLM identifier (e.g. 'qwen2.5:7b')")
    usage: TokenUsage = Field(default_factory=TokenUsage, description="Accurate measured token counts")
    
    # Grounding transparency metadata for MIRA backend consumers
    sources: Optional[List[SourceCitation]] = Field(
        default=None,
        description="Source citations (document name, page, row, snippet, score)"
    )
    retrieval_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Retrieval metrics and candidate counts"
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Echoes conversation_id if provided"
    )
    answer: Optional[str] = Field(
        default=None,
        description="Alias for response for client backwards compatibility"
    )

class GenerateErrorDetail(BaseModel):
    code: str = Field(..., description="Error code: MODEL_UNAVAILABLE, INVALID_REQUEST, RETRIEVAL_ERROR, TIMEOUT, UNAUTHORIZED, INTERNAL_ERROR")
    message: str = Field(..., description="Safe, non-sensitive description of the error")

class GenerateErrorResponse(BaseModel):
    status: str = Field(default="error", description="Error status ('error')")
    error: GenerateErrorDetail = Field(..., description="Detailed error information")
    request_id: Optional[str] = Field(default=None, description="Request identifier if known")

