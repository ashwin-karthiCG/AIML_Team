from fastapi import APIRouter
import os
import time
from datetime import datetime, timedelta
from typing import Dict, Any, List
from app.upload import uploaded_files_db
from app.processing import get_vector_store

router = APIRouter()

# Query history storage (in production, use a database)
query_history = []

@router.get("/dashboard")
async def get_dashboard_data():
    """Get comprehensive dashboard analytics"""
    
    # File processing statistics
    processing_stats = get_file_processing_stats()
    
    # Query statistics
    query_stats = get_query_stats()
    
    # Vector database statistics
    vector_stats = get_vector_stats()
    
    # System performance
    system_stats = get_system_stats()
    
    return {
        "processing_stats": processing_stats,
        "query_stats": query_stats,
        "vector_stats": vector_stats,
        "system_stats": system_stats,
        "last_updated": datetime.now().isoformat()
    }

def get_file_processing_stats() -> Dict[str, Any]:
    """Get file processing statistics"""
    total_files = len(uploaded_files_db)
    processed_files = sum(1 for f in uploaded_files_db.values() if f.processing_status == "processed")
    processing_files = sum(1 for f in uploaded_files_db.values() if f.processing_status == "processing")
    failed_files = sum(1 for f in uploaded_files_db.values() if f.processing_status == "failed")
    pending_files = total_files - processed_files - processing_files - failed_files
    
    # File type distribution
    file_types = {}
    total_size = 0
    
    for file_info in uploaded_files_db.values():
        file_type = file_info.type
        file_types[file_type] = file_types.get(file_type, 0) + 1
        total_size += file_info.size
    
    # Processing time analysis
    avg_chunks_per_file = 0
    if processed_files > 0:
        total_chunks = sum(f.chunks_count or 0 for f in uploaded_files_db.values() if f.chunks_count)
        avg_chunks_per_file = total_chunks / processed_files if processed_files > 0 else 0
    
    return {
        "total_files": total_files,
        "processed_files": processed_files,
        "processing_files": processing_files,
        "failed_files": failed_files,
        "pending_files": pending_files,
        "file_types": file_types,
        "total_size_mb": round(total_size / (1024 * 1024), 2),
        "avg_chunks_per_file": round(avg_chunks_per_file, 1)
    }

def get_query_stats() -> Dict[str, Any]:
    """Get query performance statistics"""
    total_queries = len(query_history)
    
    if total_queries == 0:
        return {
            "total_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "avg_response_time": 0,
            "queries_today": 0,
            "popular_queries": []
        }
    
    successful_queries = sum(1 for q in query_history if q.get("success", True))
    failed_queries = total_queries - successful_queries
    
    # Calculate average response time
    response_times = [q.get("response_time", 0) for q in query_history if q.get("response_time")]
    avg_response_time = sum(response_times) / len(response_times) if response_times else 0
    
    # Queries today
    today = datetime.now().date()
    queries_today = sum(1 for q in query_history 
                       if datetime.fromisoformat(q.get("timestamp", "")).date() == today)
    
    # Popular queries (most frequent)
    query_counts = {}
    for q in query_history[-50:]:  # Last 50 queries
        query_text = q.get("query", "").lower()[:50]  # First 50 chars
        query_counts[query_text] = query_counts.get(query_text, 0) + 1
    
    popular_queries = sorted(query_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    
    return {
        "total_queries": total_queries,
        "successful_queries": successful_queries,
        "failed_queries": failed_queries,
        "avg_response_time": round(avg_response_time, 3),
        "queries_today": queries_today,
        "popular_queries": [{"query": q[0], "count": q[1]} for q in popular_queries]
    }

def get_vector_stats() -> Dict[str, Any]:
    """Get vector database statistics"""
    try:
        vector_store = get_vector_store()
        stats = vector_store.get_stats()
        
        return {
            "total_vectors": stats.get("total_vectors", 0),
            "vector_dimension": stats.get("dimension", 0),
            "index_size_mb": round(stats.get("index_size_mb", 0), 2),
            "vector_db_type": vector_store.db_type.value
        }
    except:
        return {
            "total_vectors": 0,
            "vector_dimension": 0,
            "index_size_mb": 0,
            "vector_db_type": "unknown"
        }

def get_system_stats() -> Dict[str, Any]:
    """Get system performance statistics"""
    upload_dir = "uploaded_files"
    
    # Storage usage
    storage_used = 0
    if os.path.exists(upload_dir):
        for filename in os.listdir(upload_dir):
            file_path = os.path.join(upload_dir, filename)
            if os.path.isfile(file_path):
                storage_used += os.path.getsize(file_path)
    
    return {
        "storage_used_mb": round(storage_used / (1024 * 1024), 2),
        "uptime_hours": 24,  # Placeholder
        "cpu_usage": 45.2,  # Placeholder
        "memory_usage": 67.8,  # Placeholder
        "active_connections": 3  # Placeholder
    }

@router.post("/log-query")
async def log_query(query_data: Dict[str, Any]):
    """Log query for analytics"""
    query_entry = {
        "timestamp": datetime.now().isoformat(),
        "query": query_data.get("query", ""),
        "response_time": query_data.get("response_time", 0),
        "success": query_data.get("success", True),
        "tokens_used": query_data.get("tokens_used", 0),
        "sources_found": query_data.get("sources_found", 0)
    }
    
    query_history.append(query_entry)
    
    # Keep only last 1000 queries
    if len(query_history) > 1000:
        query_history.pop(0)
    
    return {"status": "logged"}

@router.get("/export")
async def export_analytics():
    """Export analytics data"""
    return {
        "files": list(uploaded_files_db.values()),
        "queries": query_history,
        "export_time": datetime.now().isoformat()
    }
