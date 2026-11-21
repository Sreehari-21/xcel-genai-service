import os
import time
import hashlib
import threading
from typing import Dict, Any, List, Optional
from pathlib import Path

from app.core.config import settings
from app.core.logging import log_event
from app.services.document_service import document_service
from app.services.ingestion_service import ingestion_service

class DocumentWatcherService:
    """
    Lightweight filesystem watcher and synchronization service.
    Automatically detects, checks stability, and ingests PDF and CSV documents
    placed directly into settings.upload_dir without blocking the FastAPI server.
    """

    def __init__(
        self,
        upload_dir: str = settings.upload_dir,
        poll_interval: float = 2.0,
        stability_wait: float = 0.5
    ):
        self.upload_dir = upload_dir
        self.poll_interval = poll_interval
        self.stability_wait = stability_wait
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sync_lock = threading.Lock()
        self._known_file_mtimes: Dict[str, float] = {}

    def compute_file_hash(self, file_path: str) -> Optional[str]:
        """Compute SHA-256 checksum of a file in 64KB blocks."""
        try:
            sha256 = hashlib.sha256()
            with open(file_path, "rb") as f:
                while chunk := f.read(65536):
                    sha256.update(chunk)
            return sha256.hexdigest()
        except Exception as e:
            log_event("ERROR", f"Could not compute hash for {file_path}: {e}")
            return None

    def is_file_stable(self, file_path: str, max_checks: int = 1) -> bool:
        """
        Verify that a file is completely written and not currently being copied.
        Checks that the file exists, has non-zero size, and size does not change.
        """
        if not os.path.exists(file_path):
            return False

        try:
            initial_size = os.path.getsize(file_path)
            if initial_size == 0:
                return False

            for _ in range(max_checks):
                time.sleep(self.stability_wait)
                current_size = os.path.getsize(file_path)
                if current_size != initial_size:
                    return False
                initial_size = current_size

            return initial_size > 0
        except OSError:
            return False

    def sync_directory(self) -> Dict[str, Any]:
        """
        Scan upload_dir, check for unindexed or modified documents,
        and ingest them using ingestion_service.process_file().
        Handles each file independently so one failure does not abort the batch.
        """
        with self._sync_lock:
            stats = {
                "detected": 0,
                "processed": 0,
                "skipped": 0,
                "failed": 0,
                "processed_files": [],
                "failed_files": []
            }

            if not os.path.exists(self.upload_dir):
                Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
                return stats

            try:
                raw_entries = sorted(os.listdir(self.upload_dir))
            except Exception as e:
                log_event("ERROR", f"Failed to list upload directory '{self.upload_dir}': {e}")
                return stats

            # Filter valid candidate files
            candidates = []
            for entry in raw_entries:
                if entry.startswith(".") or entry.endswith(".tmp"):
                    continue
                ext = entry.split(".")[-1].lower() if "." in entry else ""
                if ext in ["pdf", "csv"]:
                    candidates.append(entry)

            stats["detected"] = len(candidates)
            if stats["detected"] > 0:
                log_event("WATCHER", f"Scan initiated: {stats['detected']} candidate file(s) found in {self.upload_dir}")

            for file_name in candidates:
                file_path = os.path.join(self.upload_dir, file_name)
                try:
                    current_mtime = os.path.getmtime(file_path)
                except OSError:
                    continue

                # Fast path: unchanged file already evaluated and known
                if file_name in self._known_file_mtimes and self._known_file_mtimes[file_name] == current_mtime:
                    stats["skipped"] += 1
                    continue

                # 1. Check file write stability for new/modified file
                if not self.is_file_stable(file_path):
                    log_event("WARN", f"File '{file_name}' is currently unstable or incomplete; deferring ingestion.")
                    continue

                # 2. Compute SHA-256 content hash
                file_hash = self.compute_file_hash(file_path)
                if not file_hash:
                    stats["failed"] += 1
                    stats["failed_files"].append((file_name, "Unable to read file hash"))
                    continue

                # 3. Check duplicate prevention
                if document_service.is_hash_indexed(file_hash):
                    existing = document_service.get_by_hash(file_hash)
                    existing_id = existing.document_id if existing else "unknown"
                    log_event("WATCHER", f"Skipping '{file_name}': already indexed as {existing_id} (hash={file_hash[:8]})")
                    stats["skipped"] += 1
                    self._known_file_mtimes[file_name] = current_mtime
                    continue

                # 4. Ingest unindexed document
                log_event("WATCHER", f"Processing new document: {file_name} ({os.path.getsize(file_path)} bytes)")
                try:
                    with open(file_path, "rb") as f:
                        file_bytes = f.read()

                    doc = ingestion_service.process_file(
                        file_bytes=file_bytes,
                        file_name=file_name,
                        file_path=file_path,
                        file_hash=file_hash
                    )

                    stats["processed"] += 1
                    stats["processed_files"].append(file_name)
                    self._known_file_mtimes[file_name] = os.path.getmtime(file_path)
                    log_event("WATCHER", f"Successfully indexed: {file_name} -> {doc.document_id} ({doc.chunk_count} chunks)")

                except Exception as e:
                    err_msg = str(e)
                    log_event("ERROR", f"Failed to ingest document '{file_name}': {err_msg}")
                    stats["failed"] += 1
                    stats["failed_files"].append((file_name, err_msg))
                    # Individual failure handled independently; loop proceeds

            if stats["processed"] > 0 or stats["failed"] > 0:
                log_event(
                    "WATCHER",
                    f"Sync cycle complete: {stats['processed']} processed, {stats['skipped']} skipped, {stats['failed']} failed"
                )

            return stats

    def _worker_loop(self):
        """Background thread executing initial sync followed by periodic polling."""
        log_event("WATCHER", f"Document watcher background thread started (polling every {self.poll_interval}s)")
        
        # Initial startup sync
        try:
            self.sync_directory()
        except Exception as e:
            log_event("ERROR", f"Error during initial startup sync: {e}")

        # Polling loop
        while not self._stop_event.is_set():
            try:
                self._stop_event.wait(self.poll_interval)
                if self._stop_event.is_set():
                    break
                self.sync_directory()
            except Exception as e:
                log_event("ERROR", f"Error in document watcher loop: {e}")

        log_event("WATCHER", "Document watcher background thread stopped")

    def start_watching(self):
        """Start watcher background daemon thread if not already running."""
        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="DocumentWatcherThread",
            daemon=True
        )
        self._thread.start()

    def stop_watching(self, timeout: float = 3.0):
        """Signal background thread to stop and wait for completion."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def sync_now(self) -> Dict[str, Any]:
        """Trigger an immediate synchronous synchronization pass."""
        return self.sync_directory()

# Singleton instance
document_watcher = DocumentWatcherService()

