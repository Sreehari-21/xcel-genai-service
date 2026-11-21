import uuid
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator, model_validator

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
# MAIRA Conversation AI Backend Integration Models (POST /api/v1/generate)
# ------------------------------------------------------------------------------

class GenerationParameters(BaseModel):
    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Sampling temperature controlling randomness (0.0 to 2.0)"
    )
    max_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=4096,
        description="Maximum generated tokens (1 to 4096)"
    )
    top_p: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Nucleus sampling probability (0.0 to 1.0)"
    )

class ConversationMessage(BaseModel):
    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., description="Text content of the message")

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        v_clean = str(v).strip().lower()
        if v_clean not in ["user", "assistant"]:
            raise ValueError(f"Invalid role '{v}'. MAIRA specification allows only 'user' and 'assistant'.")
        return v_clean

    @field_validator("content")
    @classmethod
    def validate_content(cls, v: str) -> str:
        if not v or not str(v).strip():
            raise ValueError("Message 'content' cannot be empty or whitespace.")
        return str(v).strip()

class GenerateRequest(BaseModel):
    prompt: Optional[str] = Field(
        default=None,
        max_length=10000,
        description="User query or prompt (Primary MAIRA contract field)"
    )
    message: Optional[str] = Field(
        default=None,
        max_length=10000,
        description="Backward-compatible alias for prompt"
    )
    request_id: str = Field(
        default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}",
        min_length=1,
        description="Unique caller request identifier (e.g. req_<uuid>)"
    )
    conversation_history: Optional[List[ConversationMessage]] = Field(
        default_factory=list,
        max_length=50,
        description="Optional list of earlier conversation turns"
    )
    parameters: Optional[GenerationParameters] = Field(
        default=None,
        description="Optional generation parameters (temperature, max_tokens, top_p)"
    )
    conversation_id: Optional[str] = Field(
        default=None,
        description="Optional conversation/session tracking ID"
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

    @model_validator(mode="before")
    @classmethod
    def check_prompt_and_message(cls, data: Any) -> Any:
        if isinstance(data, dict):
            prompt = data.get("prompt")
            message = data.get("message")
            if not prompt and not message:
                raise ValueError("Either 'prompt' or 'message' is required and must not be empty.")

            if prompt is not None and not str(prompt).strip():
                raise ValueError("'prompt' cannot be empty or whitespace.")
            if message is not None and not str(message).strip():
                raise ValueError("'message' cannot be empty or whitespace.")

            # Normalize so both fields are populated
            if prompt and not message:
                data["message"] = str(prompt).strip()
            elif message and not prompt:
                data["prompt"] = str(message).strip()

            req_id = data.get("request_id")
            if req_id is not None and not str(req_id).strip():
                raise ValueError("'request_id' cannot be empty or whitespace.")
        return data

class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, description="Number of tokens in prompt/context")
    output_tokens: int = Field(default=0, description="Number of tokens in generated answer")

class GenerateResponse(BaseModel):
    # MAIRA Required Fields
    content: str = Field(..., description="Synthesized answer grounded in retrieved context")
    model_version: str = Field(..., description="Active LLM model identifier (e.g. 'qwen2.5:7b')")
    token_count: int = Field(default=0, description="Measured output token count")
    correlation_id: str = Field(..., description="Exact incoming request ID")

    # Backward Compatibility Fields for Existing Consumers
    request_id: Optional[str] = Field(default=None, description="Echoes caller's request_id")
    status: str = Field(default="success", description="Generation status ('success')")
    response: Optional[str] = Field(default=None, description="Alias for content")
    answer: Optional[str] = Field(default=None, description="Alias for content")
    model: Optional[str] = Field(default=None, description="Alias for model_version")
    usage: TokenUsage = Field(default_factory=TokenUsage, description="Accurate measured token counts")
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

class GenerateErrorDetail(BaseModel):
    code: str = Field(..., description="Error code: MODEL_UNAVAILABLE, INVALID_REQUEST, RETRIEVAL_ERROR, TIMEOUT, UNAUTHORIZED, INTERNAL_ERROR")
    message: str = Field(..., description="Safe, non-sensitive description of the error")

class GenerateErrorResponse(BaseModel):
    status: str = Field(default="error", description="Error status ('error')")
    error: GenerateErrorDetail = Field(..., description="Detailed error information")
    request_id: Optional[str] = Field(default=None, description="Request identifier if known")
