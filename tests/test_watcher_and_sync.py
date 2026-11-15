import os
import time
import tempfile
import shutil
import pytest
from unittest.mock import patch

from app.models.document import DocumentMetadata
from app.services.watcher_service import DocumentWatcherService
from app.services.document_service import DocumentRegistryService
from app.services.ingestion_service import IngestionService
from app.services.vector_store import vector_store

@pytest.fixture
def temp_watcher_env():
    """Create isolated temporary upload and registry directories for testing."""
    temp_dir = tempfile.mkdtemp(prefix="xcel_watcher_test_")
    upload_dir = os.path.join(temp_dir, "uploads")
    processed_dir = os.path.join(temp_dir, "processed")
    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    
    registry_file = os.path.join(processed_dir, "test_registry.json")
    test_doc_service = DocumentRegistryService(registry_file=registry_file)
    
    watcher = DocumentWatcherService(
        upload_dir=upload_dir,
        poll_interval=0.2,
        stability_wait=0.1
    )
    
    yield {
        "temp_dir": temp_dir,
        "upload_dir": upload_dir,
        "processed_dir": processed_dir,
        "doc_service": test_doc_service,
        "watcher": watcher
    }
    
    watcher.stop_watching()
    shutil.rmtree(temp_dir, ignore_errors=True)

# ------------------------------------------------------------------------------
# 1. New File Detection
# ------------------------------------------------------------------------------
def test_new_file_detection(temp_watcher_env):
    upload_dir = temp_watcher_env["upload_dir"]
    watcher = temp_watcher_env["watcher"]
    doc_service = temp_watcher_env["doc_service"]
    
    # Create sample CSV file directly in upload directory
    csv_path = os.path.join(upload_dir, "test_course_notes.csv")
    with open(csv_path, "w") as f:
        f.write("course_id,course_name,credits\nCS101,Intro to CS,4\nCS102,Data Structures,4\n")
    
    # Patch global document_service with isolated instance for this test
    with patch("app.services.watcher_service.document_service", doc_service), \
         patch("app.services.ingestion_service.document_service", doc_service):
        stats = watcher.sync_now()
    
    assert stats["detected"] == 1
    assert stats["processed"] == 1
    assert stats["skipped"] == 0
    assert stats["failed"] == 0
    assert "test_course_notes.csv" in stats["processed_files"]

# ------------------------------------------------------------------------------
# 2. Duplicate Prevention
# ------------------------------------------------------------------------------
def test_duplicate_prevention(temp_watcher_env):
    upload_dir = temp_watcher_env["upload_dir"]
    watcher = temp_watcher_env["watcher"]
    doc_service = temp_watcher_env["doc_service"]
    
    csv_path = os.path.join(upload_dir, "test_course_notes.csv")
    with open(csv_path, "w") as f:
        f.write("course_id,course_name,credits\nCS101,Intro to CS,4\nCS102,Data Structures,4\n")
    
    with patch("app.services.watcher_service.document_service", doc_service), \
         patch("app.services.ingestion_service.document_service", doc_service):
        # First sync: should process
        first_stats = watcher.sync_now()
        assert first_stats["processed"] == 1
        
        # Second sync: exact same file content, should skip as duplicate
        second_stats = watcher.sync_now()
        assert second_stats["detected"] == 1
        assert second_stats["processed"] == 0
        assert second_stats["skipped"] == 1
        assert second_stats["failed"] == 0

# ------------------------------------------------------------------------------
# 3. Restart Behavior (ChromaDB Persistence & No Re-indexing)
# ------------------------------------------------------------------------------
def test_restart_behavior(temp_watcher_env):
    upload_dir = temp_watcher_env["upload_dir"]
    processed_dir = temp_watcher_env["processed_dir"]
    registry_file = os.path.join(processed_dir, "test_registry.json")
    
    csv_path = os.path.join(upload_dir, "restart_test.csv")
    with open(csv_path, "w") as f:
        f.write("id,value\n1,Alpha\n2,Beta\n")
        
    doc_service_1 = DocumentRegistryService(registry_file=registry_file)
    watcher_1 = DocumentWatcherService(upload_dir=upload_dir, poll_interval=0.2, stability_wait=0.1)
    
    with patch("app.services.watcher_service.document_service", doc_service_1), \
         patch("app.services.ingestion_service.document_service", doc_service_1):
        first_stats = watcher_1.sync_now()
        assert first_stats["processed"] == 1
        
    # Simulate application restart: instantiate a fresh DocumentRegistryService reading the persisted registry_file
    doc_service_restarted = DocumentRegistryService(registry_file=registry_file)
    watcher_restarted = DocumentWatcherService(upload_dir=upload_dir, poll_interval=0.2, stability_wait=0.1)
    
    with patch("app.services.watcher_service.document_service", doc_service_restarted), \
         patch("app.services.ingestion_service.document_service", doc_service_restarted):
        restart_stats = watcher_restarted.sync_now()
        # Should recognize the file is already completed by its SHA-256 hash and skip it
        assert restart_stats["detected"] == 1
        assert restart_stats["processed"] == 0
        assert restart_stats["skipped"] == 1
        assert restart_stats["failed"] == 0

# ------------------------------------------------------------------------------
# 4. Failed-File Recovery
# ------------------------------------------------------------------------------
def test_failed_file_recovery(temp_watcher_env):
    upload_dir = temp_watcher_env["upload_dir"]
    watcher = temp_watcher_env["watcher"]
    doc_service = temp_watcher_env["doc_service"]
    
    # Create one valid CSV and one corrupted/empty file
    valid_csv = os.path.join(upload_dir, "valid_data.csv")
    with open(valid_csv, "w") as f:
        f.write("code,description\nA1,First Item\nB2,Second Item\n")
        
    invalid_file = os.path.join(upload_dir, "corrupted_file.csv")
    with open(invalid_file, "w") as f:
        f.write("")  # Empty CSV should raise validation error
        
    with patch("app.services.watcher_service.document_service", doc_service), \
         patch("app.services.ingestion_service.document_service", doc_service):
        stats = watcher.sync_now()
        
        # Valid file should succeed, invalid file should be logged as failed, loop should NOT crash
        assert stats["detected"] >= 1
        assert stats["processed"] >= 1
        assert "valid_data.csv" in stats["processed_files"]
