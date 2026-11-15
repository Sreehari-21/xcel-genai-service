import time
import uuid
from typing import Dict, Any, List
from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.responses import JSONResponse
import httpx

from app.core.config import settings
from app.core.logging import log_event
from app.core.auth import verify_api_key
from app.models.query import (
    GenerateRequest,
    GenerateResponse,
    GenerateErrorResponse,
    GenerateErrorDetail,
    TokenUsage
)
from app.services.retrieval_service import retrieval_service
from app.services.llm_factory import get_llm_service
from app.services.trace_service import trace_service

router = APIRouter(prefix="/api/v1/generate", tags=["Inference (v1)"])

@router.post(
    "",
    response_model=GenerateResponse,
    responses={
        400: {"model": GenerateErrorResponse, "description": "Invalid Request Payload"},
        401: {"model": GenerateErrorResponse, "description": "Unauthorized / Missing API Key"},
        500: {"model": GenerateErrorResponse, "description": "Internal or Knowledge Retrieval Error"},
        502: {"model": GenerateErrorResponse, "description": "Local Model Unavailable"},
        504: {"model": GenerateErrorResponse, "description": "Model Generation Timeout"}
    },
    dependencies=[Depends(verify_api_key)]
)
async def generate(req: GenerateRequest, request: Request):
    """
    Independent GenAI Inference API for MIRA Conversation AI Backend.
    Accepts latest user message and optional conversation history, retrieves
    grounded multi-modal context (PDF + CSV), and generates answers via local Ollama.
    """
    start_time = time.time()
    req_id = req.request_id or f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = req_id

    # Validation: Message cannot be empty or whitespace only
    if not req.message or not req.message.strip():
        raise HTTPException(
            status_code=400,
            detail={
                "code": "INVALID_REQUEST",
                "message": "The 'message' field cannot be empty or whitespace.",
                "request_id": req_id
            }
        )

    log_event("QUERY", f"[{req_id}] Inference generate request: '{req.message}' (conversation_id={req.conversation_id})")

    # Scope and filter resolution
    filters = dict(req.filters or {})
    scope = (req.scope or "hybrid").lower().strip()
    if scope == "pdf":
        filters["source_type"] = "pdf"
    elif scope in ["csv", "csv_records"]:
        filters["source_type"] = "csv"

    # Step 1: Grounded multi-stage retrieval
    try:
        retrieved_chunks, formatted_context, citations, pipeline_trace = retrieval_service.retrieve(
            query=req.message,
            top_k=req.top_k,
            filters=filters
        )
    except Exception as e:
        log_event("ERROR", f"[{req_id}] Retrieval failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "code": "RETRIEVAL_ERROR",
                "message": "An error occurred while retrieving relevant context from the knowledge base.",
                "request_id": req_id
            }
        )

    # Convert conversation history to list of dicts for LLM prompt builder
    history_dicts = []
    if req.conversation_history:
        for turn in req.conversation_history:
            history_dicts.append({"role": turn.role, "content": turn.content})

    # Step 2: Local Ollama generation
    active_llm = get_llm_service()
    try:
        llm_result = active_llm.generate_answer(
            query=req.message,
            context=formatted_context,
            conversation_id=req.conversation_id,
            conversation_history=history_dicts if history_dicts else None
        )
    except HTTPException as he:
        # Translate Ollama 502/504 errors to standardized MIRA contract
        if he.status_code == 502:
            raise HTTPException(
                status_code=502,
                detail={
                    "code": "MODEL_UNAVAILABLE",
                    "message": "Local Ollama service or model (qwen2.5:7b) is unavailable. Please ensure Ollama is running (`ollama serve`).",
                    "request_id": req_id
                }
            )
        elif he.status_code == 504:
            raise HTTPException(
                status_code=504,
                detail={
                    "code": "TIMEOUT",
                    "message": "Generation request to the local model timed out.",
                    "request_id": req_id
                }
            )
        else:
            code = "INTERNAL_ERROR"
            msg = str(he.detail)
            if isinstance(he.detail, dict):
                code = he.detail.get("code", code)
                msg = he.detail.get("message", msg)
            raise HTTPException(
                status_code=he.status_code,
                detail={"code": code, "message": msg, "request_id": req_id}
            )
    except Exception as e:
        log_event("ERROR", f"[{req_id}] LLM generation unexpected exception: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={
                "code": "INTERNAL_ERROR",
                "message": "An unexpected error occurred during answer synthesis.",
                "request_id": req_id
            }
        )

    elapsed_ms = round((time.time() - start_time) * 1000, 2)
    llm_model = llm_result.get("model_used", settings.ollama_model)
    raw_usage = llm_result.get("usage", {})
    input_tokens = int(raw_usage.get("input_tokens", 0))
    output_tokens = int(raw_usage.get("output_tokens", 0))

    # Persist execution trace for developer observability
    pipeline_trace["request_id"] = req_id
    pipeline_trace["llm_provider"] = settings.llm_provider
    pipeline_trace["llm_model"] = llm_model
    pipeline_trace["tokens_usage"] = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    pipeline_trace["total_latency_ms"] = elapsed_ms

    trace_service.save_trace(
        request_id=req_id,
        query=req.message,
        scope=scope,
        trace_dict=pipeline_trace,
        latency_ms=elapsed_ms,
        llm_provider=settings.llm_provider,
        llm_model=llm_model,
        input_tokens=input_tokens,
        output_tokens=output_tokens
    )

    retrieval_meta = {
        "retrieval_count": len(retrieved_chunks),
        "scope": scope,
        "query_type": pipeline_trace.get("analysis", {}).get("query_type", "general"),
        "pdf_candidates": pipeline_trace.get("pdf_candidates_count", 0),
        "csv_candidates": pipeline_trace.get("csv_candidates_count", 0),
        "structured_candidates": pipeline_trace.get("structured_candidates_count", 0),
        "latency_ms": elapsed_ms
    }

    answer_text = llm_result.get("answer", "")
    return GenerateResponse(
        request_id=req_id,
        status="success",
        response=answer_text,
        answer=answer_text,
        model=llm_model,
        usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        sources=citations,
        retrieval_metadata=retrieval_meta,
        conversation_id=req.conversation_id
    )
