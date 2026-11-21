import hashlib
import os
import re
import hashlib
from typing import Optional
from fastapi import HTTPException
from app.core.config import settings
from app.core.logging import log_event
from app.models.document import DocumentMetadata
from app.services.pdf_service import pdf_parser
from app.services.chunking_service import chunking_service
from app.services.csv_service import csv_service
from app.services.embedding_service import embedding_service
from app.services.vector_store import vector_store, ChromaVectorStore
from app.services.document_service import document_service
from app.services.structured_data_retriever import structured_retriever


def sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent directory traversal and special character attacks."""
    basename = os.path.basename(filename)
    clean = re.sub(r'[^a-zA-Z0-9_\.-]', '_', basename)
    return clean or "unnamed_file"


class IngestionService:
    """
    Unified service for ingesting, parsing, chunking, and indexing PDF and CSV documents.
    Enforces content-hash deduplication, per-document concurrency locking, and atomic rollback on error.
    """

    def __init__(self):
        self._locks_guard = threading.Lock()
        self._hash_locks: Dict[str, threading.Lock] = {}

    def _get_hash_lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            if key not in self._hash_locks:
                self._hash_locks[key] = threading.Lock()
            return self._hash_locks[key]

    @staticmethod
    def compute_content_hash(file_bytes: bytes) -> str:
        return hashlib.sha256(file_bytes).hexdigest()

    @staticmethod
    def _is_document_storage_intact(doc: DocumentMetadata) -> bool:
        if not vector_store.document_exists(doc.document_id):
            return False
        if doc.file_type == "csv":
            processed_csv_path = os.path.join(settings.processed_dir, f"{doc.document_id}.csv")
            if not os.path.exists(processed_csv_path):
                return False
        return True

    def process_file(
        self,
        file_bytes: bytes,
        file_name: str,
        document_id: Optional[str] = None,
        file_path: Optional[str] = None,
        file_hash: Optional[str] = None,
        force: bool = False
    ) -> DocumentMetadata:
        clean_name = sanitize_filename(file_name)
        ext = clean_name.split(".")[-1].lower() if "." in clean_name else ""

        if ext not in ["pdf", "csv"]:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format '.{ext}'. Only .pdf and .csv files are supported."
            )

        file_size = len(file_bytes)
        max_bytes = settings.max_file_size_mb * 1024 * 1024
        if file_size > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"File exceeds maximum allowed size of {settings.max_file_size_mb}MB."
            )

        # 1. Reliable Duplicate Detection by Content Hash
        computed_hash = file_hash or hashlib.sha256(file_bytes).hexdigest()
        if not force:
            existing = document_service.get_by_hash(computed_hash)
            if existing and existing.processing_status == "completed":
                log_event("UPLOAD", f"Document '{clean_name}' already indexed as {existing.document_id} (hash={computed_hash[:8]}). Skipping duplicate.")
                if clean_name and existing.file_name != clean_name:
                    return existing.model_copy(update={"file_name": clean_name})
                return existing

        if not document_id:
            prefix = "doc" if ext == "pdf" else "csv"
            document_id = f"{prefix}_{uuid.uuid4().hex[:10]}"

        # If an existing file path on disk was provided, use it directly to avoid duplicate copies
        if not file_path or not os.path.exists(file_path):
            file_path = os.path.join(settings.upload_dir, f"{document_id}_{clean_name}")
            with open(file_path, "wb") as f:
                f.write(file_bytes)
            log_event("UPLOAD", f"Saved {ext.upper()} {clean_name} ({file_size} bytes) to {file_path}")

        # Register initial document record
        doc_record = DocumentMetadata(
            document_id=document_id,
            file_name=clean_name,
            file_type=ext,
            file_size=file_size,
            processing_status="processing",
            file_hash=computed_hash
        )
        document_service.register_document(doc_record)

        try:
            if ext == "pdf":
                extracted = pdf_parser.parse(file_path, document_id, clean_name)
                chunks = chunking_service.chunk_pdf(extracted)
                if not chunks:
                    raise ValueError("No text chunks could be created from this PDF.")

                chunk_texts = [c.text for c in chunks]
                embeddings = embedding_service.embed_documents(chunk_texts)
                for chunk, emb in zip(chunks, embeddings):
                    chunk.embedding = emb

                vector_store.add_chunks(ChromaVectorStore.COLLECTION_PDF, chunks)
                updated_doc = document_service.update_document(
                    document_id,
                    processing_status="completed",
                    chunk_count=len(chunks),
                    page_count=extracted.total_pages
                )
                log_event("UPLOAD", f"PDF {clean_name} indexed: {len(chunks)} chunks, {extracted.total_pages} pages")
                return updated_doc

            else:  # CSV
                processed_csv = csv_service.parse_csv(file_path, document_id, clean_name)
                
                # Embed dataset schema
                schema_emb = embedding_service.embed_text(processed_csv.schema_chunk.text)
                processed_csv.schema_chunk.embedding = schema_emb
                vector_store.add_chunks(ChromaVectorStore.COLLECTION_CSV_SCHEMAS, [processed_csv.schema_chunk])

                # Embed rows
                record_texts = [r.text for r in processed_csv.record_chunks]
                record_embeddings = embedding_service.embed_documents(record_texts)
                for record, emb in zip(processed_csv.record_chunks, record_embeddings):
                    record.embedding = emb

                vector_store.add_chunks(ChromaVectorStore.COLLECTION_CSV_RECORDS, processed_csv.record_chunks)
                updated_doc = document_service.update_document(
                    document_id,
                    processing_status="failed",
                    error_message=err
                )
                raise HTTPException(status_code=422, detail=f"Failed to process {ext.upper()}: {err}")


ingestion_service = IngestionService()
