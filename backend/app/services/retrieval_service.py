import re
from typing import List, Dict, Any, Optional, Tuple
from app.core.config import settings
from app.core.logging import log_event
from app.models.query import RetrievedChunk, SourceCitation
from app.services.embedding_service import embedding_service
from app.services.vector_store import vector_store, ChromaVectorStore
from app.services.reranking_service import reranking_service
from app.services.structured_data_retriever import structured_retriever
from app.services.document_service import document_service

class QueryAnalysis:
    def __init__(
        self,
        query: str,
        query_type: str,
        has_numerical_filter: bool,
        detected_keywords: List[str],
        target_document: Optional[str] = None
    ):
        self.query = query
        self.query_type = query_type  # 'general', 'pdf_only', 'csv_only', 'mixed', 'numerical'
        self.has_numerical_filter = has_numerical_filter
        self.detected_keywords = detected_keywords
        self.target_document = target_document

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "query_type": self.query_type,
            "has_numerical_filter": self.has_numerical_filter,
            "detected_keywords": self.detected_keywords,
            "target_document": self.target_document
        }

class UnifiedRetrievalService:
    def analyze_query(self, query: str, filters: Optional[Dict[str, Any]] = None) -> QueryAnalysis:
        q_lower = query.lower()
        
        # Check explicit filter first
        target_doc = filters.get("document_name") or filters.get("file_name") if filters else None
        if not target_doc:
            # Check if query references a specific registered document or course code (e.g., BCS403, BCS301, students.csv)
            registered = document_service.list_documents()
            for doc in registered:
                fname_lower = doc.file_name.lower()
                clean_base = fname_lower.replace(".pdf", "").replace(".csv", "").replace("_structured_notes", "")
                if fname_lower in q_lower or (len(clean_base) >= 5 and clean_base in q_lower):
                    target_doc = doc.file_name
                    break
            if not target_doc:
                # Detect course codes like BCS403, BCS301, BBOC407, BUHK408
                code_match = re.search(r'\b([a-zA-Z]{3,4}\d{3}[a-zA-Z]?)\b', query)
                if code_match:
                    code = code_match.group(1).lower()
                    # Check for module number as well (e.g. module 2)
                    mod_match = re.search(r'\bmodule\s*[-_]?\s*(\d+)\b', q_lower)
                    mod_num = mod_match.group(1) if mod_match else None
                    for doc in registered:
                        d_lower = doc.file_name.lower()
                        if code in d_lower:
                            if mod_num and f"module-{mod_num}" in d_lower or f"module_{mod_num}" in d_lower:
                                target_doc = doc.file_name
                                break
                            elif not target_doc:
                                target_doc = doc.file_name

        if filters and "source_type" in filters:
            st = filters["source_type"].lower()
            if st == "pdf":
                return QueryAnalysis(query, "pdf_only", False, ["source_filter:pdf"], target_doc)
            elif st in ["csv", "csv_records"]:
                return QueryAnalysis(query, "csv_only", False, ["source_filter:csv"], target_doc)

        # Check for numerical / relational operations
        num_match = bool(re.search(r'(?:above|below|greater|less|>|<|==|=|scored|marks|grade|salary|count)\s*\d+', q_lower))
        
        pdf_signals = [
            "document", "pdf", "chapter", "section", "page", "paragraph", "author",
            "definition", "concept", "theory", "explain", "describe", "meaning",
            "normalization", "normal form", "1nf", "2nf", "3nf", "bcnf", "anomalies", "acid"
        ]
        csv_signals = [
            "dataset", "csv", "table", "row", "record", "column", "who scored",
            "highest", "lowest", "average", "total", "list of students", "students",
            "marks", "grade", "spreadsheet", "dataframe"
        ]

        pdf_hits = [w for w in pdf_signals if w in q_lower]
        csv_hits = [w for w in csv_signals if w in q_lower]

        if num_match:
            q_type = "numerical"
        elif target_doc and target_doc.endswith(".csv"):
            q_type = "csv_only"
        elif target_doc and target_doc.endswith(".pdf"):
            q_type = "pdf_only"
        elif pdf_hits and csv_hits:
            q_type = "mixed"
        elif "both" in q_lower or ("pdf" in q_lower and "csv" in q_lower):
            q_type = "mixed"
        elif pdf_hits and not csv_hits:
            q_type = "pdf_only"
        elif csv_hits and not pdf_hits:
            q_type = "csv_only"
        else:
            q_type = "mixed"  # default to unified hybrid retrieval across all sources

        return QueryAnalysis(
            query=query,
            query_type=q_type,
            has_numerical_filter=num_match,
            detected_keywords=pdf_hits + csv_hits,
            target_document=target_doc
        )

    def retrieve(
        self,
        query: str,
        top_k: int = settings.top_k,
        filters: Optional[Dict[str, Any]] = None
    ) -> Tuple[List[RetrievedChunk], str, List[SourceCitation], Dict[str, Any]]:
        """
        Unified multi-stage retrieval across PDF, CSV records, and CSV schemas.
        Returns:
            (top_chunks, formatted_context, citations, pipeline_trace)
        """
        log_event("QUERY", f"Processing query: '{query}' with top_k={top_k}, filters={filters}")
        
        # Stage 1: Query Analysis
        analysis = self.analyze_query(query, filters)
        log_event("QUERY", f"Query analysis result: {analysis.query_type}")

        # Generate query embedding
        query_embedding = embedding_service.embed_query(query)

        candidates: List[RetrievedChunk] = []
        pipeline_trace: Dict[str, Any] = {
            "query": query,
            "analysis": analysis.to_dict(),
            "pdf_candidates_count": 0,
            "csv_candidates_count": 0,
            "schema_candidates_count": 0,
            "structured_candidates_count": 0,
            "retrieved_candidates": []
        }

        # Stage 2: Vector retrieval per source type
        # Build clean metadata filters for ChromaDB collections (preserving document_id, document_name, page_number, etc.)
        base_meta_filters: Dict[str, Any] = {}
        if filters:
            for k, v in filters.items():
                if k == "source_type" or v is None:
                    continue
                if k == "file_name":
                    base_meta_filters["document_name"] = v
                else:
                    base_meta_filters[k] = v

        # 1. PDF retrieval (if not csv_only)
        if analysis.query_type != "csv_only":
            fetch_pdf_k = max(top_k * 4, 15)
            pdf_filters = {"document_name": filters.get("document_name")} if filters and "document_name" in filters else None
            if not pdf_filters and analysis.target_document and analysis.target_document.endswith(".pdf"):
                pdf_filters = {"document_name": analysis.target_document}

            pdf_chunks = vector_store.query(
                collection_name=ChromaVectorStore.COLLECTION_PDF,
                query_embedding=query_embedding,
                top_k=fetch_pdf_k,
                filters=pdf_filters
            )
            pipeline_trace["pdf_candidates_count"] = len(pdf_chunks)
            candidates.extend(pdf_chunks)

        # 2. CSV Vector retrieval (if not pdf_only)
        if analysis.query_type != "pdf_only":
            fetch_csv_k = max(top_k * 4, 15)
            csv_filters = {"document_name": filters.get("file_name")} if filters and "file_name" in filters else None
            if not csv_filters and analysis.target_document and analysis.target_document.endswith(".csv"):
                csv_filters = {"document_name": analysis.target_document}

            csv_chunks = vector_store.query(
                collection_name=ChromaVectorStore.COLLECTION_CSV_RECORDS,
                query_embedding=query_embedding,
                top_k=fetch_csv_k,
                filters=csv_filters
            )
            pipeline_trace["csv_candidates_count"] = len(csv_chunks)
            candidates.extend(csv_chunks)

            # 3. CSV Schemas retrieval (crucial for structural schema questions)
            schema_filter_keys = {k: v for k, v in base_meta_filters.items() if k in ("document_id", "document_name")}
            schema_chunks = vector_store.query(
                collection_name=ChromaVectorStore.COLLECTION_CSV_SCHEMAS,
                query_embedding=query_embedding,
                top_k=2,
                filters=schema_filter_keys or None
            )
            pipeline_trace["schema_candidates_count"] = len(schema_chunks)
            candidates.extend(schema_chunks)

            # 4. Structured Pandas Retrieval (only run when numerical/relational operator or tabular inquiry is present)
            structured_signals = ["who scored", "highest", "lowest", "average", "total", "marks", "salary", "students", "rows", "columns", "table", "dataset"]
            q_lower = query.lower()
            needs_structured = analysis.has_numerical_filter or any(sig in q_lower for sig in structured_signals)

            structured_matches = []
            if needs_structured:
                registered_docs = document_service.list_documents()
                csv_docs = [d for d in registered_docs if d.file_type == "csv"]
                # If target doc is known, limit search to that document to save latency
                if analysis.target_document:
                    csv_docs = [d for d in csv_docs if d.file_name == analysis.target_document]

                for d in csv_docs:
                    matches = structured_retriever.retrieve(
                        query=query,
                        document_id=d.document_id,
                        file_name=d.file_name,
                        top_k=top_k
                    )
                    structured_matches.extend(matches)

            pipeline_trace["structured_candidates_count"] = len(structured_matches)
            # Prepend structured matches so deduplication keeps higher-confidence structured results
            candidates = structured_matches + candidates

        # Deduplicate candidates by chunk id, preserving the highest score / structured metadata
        deduped_candidates_dict: Dict[str, RetrievedChunk] = {}
        for c in candidates:
            if c.id not in deduped_candidates_dict:
                deduped_candidates_dict[c.id] = c
            else:
                existing = deduped_candidates_dict[c.id]
                # Prefer structured match or higher base score
                if c.metadata.get("retrieval_method") == "structured_pandas" or c.score > existing.score:
                    deduped_candidates_dict[c.id] = c
        deduped_candidates = list(deduped_candidates_dict.values())

        # Stage 3: Reranking
        all_reranked = reranking_service.rerank(query, deduped_candidates, top_k=len(deduped_candidates))

        # For mixed / hybrid queries requiring multiple modalities, ensure balanced source representation
        if analysis.query_type == "mixed" and top_k > 2:
            # Only allocate quota to modalities that have genuine relevance (score >= 0.15)
            pdf_reranked = [c for c in all_reranked if c.metadata.get("source_type") == "pdf" and c.score >= 0.15]
            csv_reranked = [c for c in all_reranked if c.metadata.get("source_type") in ["csv", "csv_schema"] and c.score >= 0.15]

            if pdf_reranked and csv_reranked:
                balanced: List[RetrievedChunk] = []
                seen = set()
                # Reserve minimum slots for both modalities (PDF theory + CSV data)
                modal_quota = max(1, min(2, top_k // 2))
                for c in pdf_reranked[:modal_quota] + csv_reranked[:modal_quota]:
                    if c.id not in seen:
                        seen.add(c.id)
                        balanced.append(c)
                # Fill remaining slots with the highest scored candidates regardless of source
                for c in all_reranked:
                    if len(balanced) >= top_k:
                        break
                    if c.id not in seen:
                        seen.add(c.id)
                        balanced.append(c)
                top_reranked = balanced[:top_k]
            else:
                top_reranked = all_reranked[:top_k]
        else:
            top_reranked = all_reranked[:top_k]

        # Populate debug trace
        pipeline_trace["retrieved_candidates"] = [
            {
                "id": c.id,
                "score": c.score,
                "source_type": c.metadata.get("source_type", "unknown"),
                "document": c.metadata.get("document_name", "unknown"),
                "page": c.metadata.get("page_number"),
                "row": c.metadata.get("row_number"),
                "snippet": c.text[:120] + "..." if len(c.text) > 120 else c.text
            }
            for c in top_reranked
        ]

        # Stage 4: Context Construction & Citations
        context_parts = []
        citations: List[SourceCitation] = []
        seen_citations = set()

        for idx, chunk in enumerate(top_reranked, start=1):
            source_type = chunk.metadata.get("source_type", "document")
            doc_name = chunk.metadata.get("document_name", "unknown")
            doc_id = chunk.metadata.get("document_id", "")
            page_num = chunk.metadata.get("page_number")
            row_num = chunk.metadata.get("row_number")
            section = chunk.metadata.get("section")

            # Build context header according to spec
            if source_type == "pdf":
                header = f"SOURCE {idx}\nType: PDF\nDocument: {doc_name}\nPage: {page_num or 'N/A'}"
                if section:
                    header += f"\nSection: {section}"
            elif source_type == "csv":
                header = f"SOURCE {idx}\nType: CSV\nFile: {doc_name}\nRow: {row_num or 'N/A'}"
            elif source_type == "csv_schema":
                header = f"SOURCE {idx}\nType: CSV Dataset Schema\nFile: {doc_name}"
            else:
                header = f"SOURCE {idx}\nType: Document\nName: {doc_name}"

            context_parts.append(f"{header}\n\nContent:\n{chunk.text}\n")

            # Citation creation
            cit_key = f"{source_type}_{doc_name}_{page_num}_{row_num}"
            if cit_key not in seen_citations:
                seen_citations.add(cit_key)
                citations.append(
                    SourceCitation(
                        source_type=source_type,
                        file_name=doc_name,
                        document_id=doc_id,
                        page=page_num,
                        row=row_num,
                        chunk_id=chunk.id,
                        snippet=chunk.text[:150],
                        score=chunk.score
                    )
                )

        formatted_context = "\n---\n".join(context_parts)
        pipeline_trace["final_context_char_count"] = len(formatted_context)
        pipeline_trace["citations_count"] = len(citations)

        log_event(
            "RETRIEVAL",
            f"Retrieval complete: {len(top_reranked)} chunks formatted into context ({len(formatted_context)} chars)"
        )

        return top_reranked, formatted_context, citations, pipeline_trace

retrieval_service = UnifiedRetrievalService()
