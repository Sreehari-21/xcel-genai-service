import os
import re
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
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
    Structured data retriever supporting condition parsing and dataframe filtering.
    Enables accurate retrieval for numerical and categorical queries (e.g., 'marks > 90', 'DBMS').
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

        if df.empty:
            return []

        filtered_df = self._apply_heuristics(df, query)
        if filtered_df is None or filtered_df.empty:
            return []

        # Convert top results to RetrievedChunk
        results: List[RetrievedChunk] = []

        # If aggregate request detected, calculate and prepend summary statistics
        query_lower = query.lower()
        if re.search(r'\b(average|mean|total|count|sum|highest|lowest|min|max|statistics)\b', query_lower):
            numeric_cols = [c for c in filtered_df.columns if pd.api.types.is_numeric_dtype(filtered_df[c])]
            if numeric_cols:
                agg_lines = [
                    f"File: {file_name} | Computed Statistics for Query",
                    f"Total Matching Records: {len(filtered_df)}"
                ]
                for c in numeric_cols[:4]:
                    col_name = c.replace('_', ' ').title()
                    mean_val = round(float(filtered_df[c].mean()), 2)
                    min_val = round(float(filtered_df[c].min()), 2)
                    max_val = round(float(filtered_df[c].max()), 2)
                    sum_val = round(float(filtered_df[c].sum()), 2)
                    agg_lines.append(f"{col_name} — Average: {mean_val}, Min: {min_val}, Max: {max_val}, Total Sum: {sum_val}")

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

        subset = filtered_df.head(top_k)

        for rank, (idx, row) in enumerate(subset.iterrows(), start=1):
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
                    score=0.98,  # High confidence for explicit structured filter match
                    rank=rank
                )
            )

        log_event(
            "RETRIEVAL",
            f"StructuredDataRetriever matched {len(results)} rows for query '{query}' in {file_name}"
        )
        return results

    def _apply_heuristics(self, df: pd.DataFrame, query: str) -> Optional[pd.DataFrame]:
        query_lower = query.lower()
        mask = pd.Series(True, index=df.index)
        conditions_found = False

        # 1. Check numerical conditions (e.g. > 90, above 90, greater than 90, < 50, below 50)
        num_patterns = [
            (r'(?:above|greater than|more than|>|>=)\s*(\d+(?:\.\d+)?)', '>'),
            (r'(?:below|less than|<|<=)\s*(\d+(?:\.\d+)?)', '<'),
            (r'(?:equal to|==|=|scored|score of|scoring|got|marks of)\s*(\d+(?:\.\d+)?)', '==')
        ]

        # Identify numeric columns in dataframe
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

        for pattern, op in num_patterns:
            match = re.search(pattern, query_lower)
            if match:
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
                    if op == '>':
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
                for preferred in ["marks", "score", "total"]:
                    if preferred in numeric_cols:
                        sort_col = preferred
                        break
                is_ascending = bool(re.search(r'\b(lowest|minimum|min|least|bottom|worst)\b', query_lower))
                filtered = filtered.sort_values(by=sort_col, ascending=is_ascending)
            return filtered

        return None

structured_retriever = PandasStructuredDataRetriever()
