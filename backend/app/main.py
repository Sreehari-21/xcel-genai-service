import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError, HTTPException

from app.core.config import settings
from app.core.logging import log_event
from app.api.upload import router as legacy_upload_router
from app.api.query import router as legacy_query_router
from app.api.documents import router as legacy_documents_router

from app.api.v1.documents import router as v1_documents_router
from app.api.v1.query import router as v1_query_router
from app.api.v1.health import router as v1_health_router
from app.api.v1.generate import router as v1_generate_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    log_event("GENERAL", f"Xcel RAG GenAI Microservice v{settings.service_version} starting up")
    log_event("GENERAL", f"Configured Embedding Model: {settings.embedding_model}")
    from app.services.ollama_service import ollama_service
    is_loaded = ollama_service.verify_model_loaded()
    log_event("OLLAMA", f"Active LLM: Ollama ({ollama_service.model}) at {ollama_service.base_url} [Verified Loaded: {is_loaded}]")
    log_event("GENERAL", f"Vector Store directory: {settings.chroma_dir}")
    log_event("GENERAL", f"Service Auth Enabled: {bool(settings.service_api_key)}")

    # Start automatic background watcher & startup document sync (disabled during pytest runner)
    import sys
    if "pytest" not in sys.modules:
        from app.services.watcher_service import document_watcher
        document_watcher.start_watching()

    yield

    # Clean shutdown of watcher service
    if "pytest" not in sys.modules:
        from app.services.watcher_service import document_watcher
        document_watcher.stop_watching()

app = FastAPI(
    title="Xcel RAG Service — Multi-Modal Knowledge Engine (PDF + CSV)",
    description="Production-ready GenAI microservice supporting PDF and CSV ingestion, structure-aware chunking, hybrid semantic & relational retrieval, and local LLM generation via Ollama (Qwen 2.5 7B).",
    version=settings.service_version,
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exception Handlers
@app.exception_handler(HTTPException)
async def custom_http_exception_handler(request: Request, exc: HTTPException):
    log_event("WARN", f"HTTP {exc.status_code} on {request.method} {request.url.path}: {exc.detail}")
    if request.url.path.startswith("/api/v1/generate"):
        code = "INTERNAL_ERROR"
        message = str(exc.detail)
        req_id = getattr(request.state, "request_id", None)

        if isinstance(exc.detail, dict):
            code = exc.detail.get("code", code)
            message = exc.detail.get("message", message)
            req_id = exc.detail.get("request_id", req_id)
        else:
            if exc.status_code == 401:
                code = "UNAUTHORIZED"
            elif exc.status_code in [400, 422]:
                code = "INVALID_REQUEST"
            elif exc.status_code == 502:
                code = "MODEL_UNAVAILABLE"
            elif exc.status_code == 504:
                code = "TIMEOUT"

        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": "error",
                "error": {
                    "code": code,
                    "message": message
                },
                "request_id": req_id
            }
        )

    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail}
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    log_event("WARN", f"Validation error on {request.method} {request.url.path}: {exc.errors()}")
    if request.url.path.startswith("/api/v1/generate"):
        req_id = getattr(request.state, "request_id", None)
        if not req_id:
            req_id = request.headers.get("x-request-id")
        if not req_id:
            try:
                body = await request.json()
                if isinstance(body, dict):
                    req_id = body.get("request_id")
            except Exception:
                pass

        err_msgs = []
        for err in exc.errors():
            loc = " -> ".join(str(l) for l in err.get("loc", []))
            err_msgs.append(f"{loc}: {err.get('msg', 'Invalid value')}")
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "error": {
                    "code": "INVALID_REQUEST",
                    "message": f"Request validation failed: {'; '.join(err_msgs)}"
                },
                "request_id": req_id
            }
        )

    return JSONResponse(
        status_code=422,
        content={"detail": "Request validation failed", "errors": exc.errors()}
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log_event("ERROR", f"Unhandled exception on {request.method} {request.url.path}: {str(exc)}")
    if request.url.path.startswith("/api/v1/generate"):
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "An internal server error occurred while processing the request."
                },
                "request_id": req_id
            }
        )

    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred while processing the request."}
    )

# Include v1 Standardized Endpoints
app.include_router(v1_health_router)
app.include_router(v1_documents_router)
app.include_router(v1_query_router)
app.include_router(v1_generate_router)

# Include Legacy Endpoints for Frontend & Backwards Compatibility
app.include_router(legacy_upload_router)
app.include_router(legacy_query_router)
app.include_router(legacy_documents_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
