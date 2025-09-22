from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import List, Dict, Any
import os
import time
from datetime import datetime
from app.models import ProcessingResult, Config
from app.config import current_config
from app.upload import uploaded_files_db
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStore
from app.services.ai_service import AIService

router = APIRouter()

# Global instances
vector_store = None
document_processor = None

def get_vector_store():
    global vector_store
    if vector_store is None:
        vector_store = VectorStore(current_config.vector_db)
    return vector_store

def get_document_processor():
    global document_processor
    if document_processor is None:
        document_processor = DocumentProcessor(current_config)
    return document_processor

@router.post("/process", response_model=List[ProcessingResult])
async def process_uploaded_files(background_tasks: BackgroundTasks):
    """Process all uploaded files"""
    upload_dir = "uploaded_files"
    
    if not os.path.exists(upload_dir):
        raise HTTPException(status_code=404, detail="No uploaded files directory found")
    
    files = [f for f in os.listdir(upload_dir) if f.endswith(('.pdf', '.csv'))]
    
    if not files:
        raise HTTPException(status_code=404, detail="No files to process")
    
    results = []
    processor = get_document_processor()
    vector_db = get_vector_store()
    
    for filename in files:
        # Skip already processed files
        if filename in uploaded_files_db and uploaded_files_db[filename].processing_status == "processed":
            continue
        
        # Update status to processing
        if filename in uploaded_files_db:
            uploaded_files_db[filename].processing_status = "processing"
        
        background_tasks.add_task(process_single_file, filename, processor, vector_db)
        
        # Add to results with processing status
        results.append(ProcessingResult(
            filename=filename,
            success=True,
            chunks_created=0,
            embeddings_created=0,
            processing_time=0.0,
            error_message=None
        ))
    
    return results

async def process_single_file(filename: str, processor: DocumentProcessor, vector_db: VectorStore):
    """Process a single file in background"""
    start_time = time.time()
    file_path = os.path.join("uploaded_files", filename)
    
    try:
        # Extract text
        if filename.endswith('.pdf'):
            text = processor.extract_text_from_pdf(file_path)
        elif filename.endswith('.csv'):
            text = processor.extract_text_from_csv(file_path)
        else:
            raise Exception(f"Unsupported file type: {filename}")
        
        # Create chunks
        chunks = processor.chunk_text(text)
        
        # Create embeddings
        embedded_chunks = processor.create_embeddings(chunks)
        
        # Store in vector database
        vector_db.add_documents(embedded_chunks, filename)
        
        # Update file info
        if filename in uploaded_files_db:
            uploaded_files_db[filename].processing_status = "processed"
            uploaded_files_db[filename].chunks_count = len(chunks)
        
        processing_time = time.time() - start_time
        
        print(f"Successfully processed {filename}: {len(chunks)} chunks, {len(embedded_chunks)} embeddings in {processing_time:.2f}s")
        
    except Exception as e:
        error_msg = f"Error processing {filename}: {str(e)}"
        print(error_msg)
        
        if filename in uploaded_files_db:
            uploaded_files_db[filename].processing_status = "failed"
            uploaded_files_db[filename].error_message = str(e)

@router.get("/status")
async def get_processing_status():
    """Get overall processing status"""
    total_files = len(uploaded_files_db)
    processed_files = sum(1 for f in uploaded_files_db.values() if f.processing_status == "processed")
    processing_files = sum(1 for f in uploaded_files_db.values() if f.processing_status == "processing")
    failed_files = sum(1 for f in uploaded_files_db.values() if f.processing_status == "failed")
    
    return {
        "total_files": total_files,
        "processed_files": processed_files,
        "processing_files": processing_files,
        "failed_files": failed_files,
        "pending_files": total_files - processed_files - processing_files - failed_files
    }

@router.post("/reprocess/{filename}")
async def reprocess_file(filename: str, background_tasks: BackgroundTasks):
    """Reprocess a specific file"""
    if filename not in uploaded_files_db:
        raise HTTPException(status_code=404, detail="File not found")
    
    file_path = os.path.join("uploaded_files", filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found on disk")
    
    # Reset status
    uploaded_files_db[filename].processing_status = "processing"
    uploaded_files_db[filename].error_message = None
    
    processor = get_document_processor()
    vector_db = get_vector_store()
    
    background_tasks.add_task(process_single_file, filename, processor, vector_db)
    
    return {"message": f"Reprocessing {filename} started"}
