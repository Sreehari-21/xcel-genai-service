from abc import ABC, abstractmethod
from collections import OrderedDict
import os
import re
import threading
import time
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
from app.core.config import settings
from app.core.logging import log_event
from app.models.query import RetrievedChunk


class BaseStructuredDataRetriever(ABC):
    @abstractmethod
    def retrieve(
        self,
        query: str,
        document_id: str,
        file_name: str,
        top_k: int = 5
    ) -> List[RetrievedChunk]:
        pass


class PandasStructuredDataRetriever(BaseStructuredDataRetriever):
    """
    Thread-safe, cached structured data retriever supporting multi-condition
    numerical, relational, range, categorical, and aggregate query evaluation.
    """
    def __init__(self):
        self._df_cache: Dict[str, pd.DataFrame] = {}

    def retrieve(
        self,
        query: str,
        document_id: str,
        file_name: str,
        top_k: int = 5
    ) -> List[RetrievedChunk]:
        df = self._df_cache.get(document_id)
        if df is None:
            csv_path = os.path.join(settings.processed_dir, f"{document_id}.csv")
            if not os.path.exists(csv_path):
                return []
            try:
                df = pd.read_csv(csv_path)
                self._df_cache[document_id] = df
            except Exception as e:
                log_event("ERROR", f"Failed to load processed CSV {csv_path}: {str(e)}")
                return []

        df, numeric_cols, non_numeric_cols = loaded
        if df.empty:
            return []

        filtered_df = self._apply_heuristics(df, numeric_cols, non_numeric_cols, query, file_name)
        if filtered_df is None or filtered_df.empty:
            with self._lock:
                self._total_queries += 1
                self._total_query_ms += (time.perf_counter() - start) * 1000
            return []

        results: List[RetrievedChunk] = []
        query_lower = query.lower()

        # If aggregate request detected, compute and prepend summary statistics
        has_aggregate = bool(self.AGGREGATE_PATTERN.search(query_lower))
        if has_aggregate and numeric_cols:
            agg_lines = [
                f"File: {file_name} | Computed Statistics for Query",
                f"Total Matching Records: {len(filtered_df)}"
            ]
            for c in numeric_cols[:4]:
                col_name = c.replace("_", " ").title()
                mean_val = round(float(filtered_df[c].mean()), 2)
                min_val = round(float(filtered_df[c].min()), 2)
                max_val = round(float(filtered_df[c].max()), 2)
                sum_val = round(float(filtered_df[c].sum()), 2)
                agg_lines.append(
                    f"{col_name} — Average: {mean_val}, Min: {min_val}, Max: {max_val}, Total Sum: {sum_val}"
                )

            agg_text = "\n".join(agg_lines)
            results.append(
                RetrievedChunk(
                    id=f"{document_id}_computed_aggregates",
                    text=agg_text,
                    metadata={
                        "source_type": "csv",
                        "document_id": document_id,
                        "document_name": file_name,
                        "chunk_id": f"{document_id}_computed_aggregates",
                        "row_number": 1,
                        "retrieval_method": "structured_pandas"
                    },
                    score=0.99,
                    rank=1
                )
            )

        row_limit = max(1, top_k - len(results)) if top_k > 1 and results else top_k
        subset = filtered_df.head(row_limit)

        for idx, row in subset.iterrows():
            row_num = int(idx) + 1
            row_lines = [f"File: {file_name} | Row {row_num}"]
            for col in df.columns:
                val = row[col]
                display_val = "N/A" if pd.isna(val) else str(val)
                row_lines.append(f"{col.replace('_', ' ').title()}: {display_val}")

            text = "\n".join(row_lines)
            chunk_id = f"{document_id}_row_{row_num}"
            results.append(
                RetrievedChunk(
                    id=chunk_id,
                    text=text,
                    metadata={
                        "source_type": "csv",
                        "document_id": document_id,
                        "document_name": file_name,
                        "chunk_id": chunk_id,
                        "row_number": row_num,
                        "retrieval_method": "structured_pandas"
                    },
                    score=0.98,
                    rank=len(results) + 1
                )
            )

        elapsed_ms = (time.perf_counter() - start) * 1000
        with self._lock:
            self._total_queries += 1
            self._total_query_ms += elapsed_ms

        log_event(
            "RETRIEVAL",
            f"StructuredDataRetriever matched {len(results)} chunks for query '{query}' in {file_name}"
        )
        return results

    @classmethod
    def _resolve_target_column(
        cls,
        query_lower: str,
        match_start: int,
        numeric_cols: List[str]
    ) -> Optional[str]:
        if not numeric_cols:
            return None

        # 1. Prefer numeric column mentioned in the local preceding context window
        prefix = query_lower[max(0, match_start - 40) : match_start]
        best_col = None
        best_pos = -1
        for col in numeric_cols:
            for variant in (col.lower(), col.lower().replace("_", " ")):
                pos = prefix.rfind(variant)
                if pos > best_pos:
                    best_pos = pos
                    best_col = col
        if best_col:
            return best_col

        # 2. Check anywhere in query
        for col in numeric_cols:
            if col.lower() in query_lower or col.lower().replace("_", " ") in query_lower:
                return col

        # 3. Preferred metric columns fallback
        for preferred in cls.PREFERRED_NUMERIC_COLS:
            if preferred in numeric_cols:
                return preferred
        return numeric_cols[0]

    @staticmethod
    def _overlaps(span: Tuple[int, int], used_spans: List[Tuple[int, int]]) -> bool:
        s, e = span
        return any(not (e <= us or s >= ue) for us, ue in used_spans)

    def _apply_heuristics(
        self,
        df: pd.DataFrame,
        numeric_cols: List[str],
        non_numeric_cols: List[str],
        query: str,
        file_name: str
    ) -> Optional[pd.DataFrame]:
        query_lower = query.lower()
        mask = pd.Series(True, index=df.index)
        conditions_found = False
        used_spans: List[Tuple[int, int]] = []

        # 1. Range condition: "between X and Y"
        for match in re.finditer(r'\bbetween\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)\b', query_lower):
            span = match.span()
            if self._overlaps(span, used_spans):
                continue
            used_spans.append(span)
            low = float(match.group(1))
            high = float(match.group(2))
            if low > high:
                low, high = high, low
            target_col = self._resolve_target_column(query_lower, span[0], numeric_cols)
            if target_col:
                mask = mask & (df[target_col] >= low) & (df[target_col] <= high)
                conditions_found = True

        # 2. Ordered relational patterns (longest/composite operators first to prevent >= matching =)
        num_patterns = [
            (r'(?:>=|greater than or equal to|more than or equal to|at least|minimum of|no less than)\s*(\d+(?:\.\d+)?)', '>='),
            (r'(?:<=|less than or equal to|at most|no more than)\s*(\d+(?:\.\d+)?)', '<='),
            (r'(?:!=|<>|not equal to)\s*(\d+(?:\.\d+)?)', '!='),
            (r'(?:>|above|greater than|more than|over|exceeding)\s*(\d+(?:\.\d+)?)', '>'),
            (r'(?:<|below|less than|under)\s*(\d+(?:\.\d+)?)', '<'),
            (r'(?:==|(?<![<>!=])=(?!=)|equal to|equals|scored|score of|scoring|got|marks of)\s*(\d+(?:\.\d+)?)', '=='),
        ]

        for pattern, op in num_patterns:
            for match in re.finditer(pattern, query_lower):
                span = match.span()
                if self._overlaps(span, used_spans):
                    continue
                used_spans.append(span)
                threshold = float(match.group(1))
                # Try to find relevant numeric column mentioned in query, else check all numeric columns
                target_col = None
                for col in numeric_cols:
                    if col in query_lower or col.replace('_', ' ') in query_lower:
                        target_col = col
                        break
                if not target_col and numeric_cols:
                    # Common names: marks, score, salary, price, age, count
                    for preferred in ["marks", "score", "grade", "total", "amount", "price", "salary", "count"]:
                        if preferred in numeric_cols:
                            target_col = preferred
                            break

                if target_col:
                    if op == '>=':
                        mask = mask & (df[target_col] >= threshold)
                    elif op == '<=':
                        mask = mask & (df[target_col] <= threshold)
                    elif op == '!=':
                        mask = mask & (df[target_col] != threshold)
                    elif op == '>':
                        mask = mask & (df[target_col] > threshold)
                    elif op == '<':
                        mask = mask & (df[target_col] < threshold)
                    elif op == '==':
                        mask = mask & (df[target_col] == threshold)
                    conditions_found = True

        # 2. Check categorical value matching (e.g. subject == "DBMS", name == "Anu")
        skip_cols = {"content", "topic", "subtopic", "document_name", "columns", "content_type"}
        generic_tokens = {
            "module 1", "module 2", "module 3", "module 4", "module 5",
            "module-1", "module-2", "module-3", "module-4", "module-5",
            "heading", "paragraph", "list", "example", "equation", "algorithm",
            "pdf", "csv", "the", "and", "for", "with", "from", "that", "this"
        }

        for col in df.columns:
            if col in skip_cols or pd.api.types.is_numeric_dtype(df[col]):
                continue

            # Only check categorical columns with reasonable unique count
            uniques = df[col].dropna().astype(str).unique()
            if len(uniques) > 200:
                continue

            for val in uniques:
                val_str = str(val).strip()
                if len(val_str) >= 2 and val_str.lower() not in generic_tokens:
                    pattern = r'\b' + re.escape(val_str.lower()) + r'\b'
                    if re.search(pattern, query_lower):
                        mask = mask & (df[col].astype(str).str.lower() == val_str.lower())
                        conditions_found = True

        if conditions_found:
            filtered = df[mask]
            # Prefer substantive content over bare headings if content_type column is present
            if "content_type" in filtered.columns:
                substantive = filtered[filtered["content_type"].astype(str).str.lower() != "heading"]
                if not substantive.empty:
                    filtered = substantive

            # If multiple rows match, sort by numeric column if available (descending)
            if numeric_cols and not filtered.empty:
                sort_col = numeric_cols[0]
                for preferred in ("marks", "score", "total"):
                    if preferred in numeric_cols:
                        sort_col = preferred
                        break
                is_ascending = bool(re.search(r'\b(lowest|minimum|min|least|bottom|worst)\b', query_lower))
                filtered = filtered.sort_values(by=sort_col, ascending=is_ascending)
            return filtered

        return None

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            lookups = self._cache_hits + self._cache_misses
            hit_rate = round(self._cache_hits / lookups, 4) if lookups > 0 else 0.0
            avg_ms = round(self._total_query_ms / self._total_queries, 3) if self._total_queries > 0 else 0.0
            return {
                "cached_tables_count": len(self._df_cache),
                "max_cached_tables": self.max_cached_tables,
                "cached_document_ids": list(self._df_cache.keys()),
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "cache_hit_rate": hit_rate,
                "total_queries": self._total_queries,
                "avg_query_ms": avg_ms,
            }


structured_retriever = PandasStructuredDataRetriever()
