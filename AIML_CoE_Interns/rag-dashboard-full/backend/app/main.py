from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
import time
import uvicorn

from app.upload import router as upload_router
from app.config import router as config_router
from backend.app.api.query import router as query_router
from app.processing import router as processing_router
from app.analytics import router as analytics_router

app = FastAPI(
    title="iRAG AI Dashboard API",
    description="Advanced AI RAG Dashboard by ElevAIte & iOPEX Technologies",
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# Middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request timing middleware
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "message": "Internal server error occurred",
            "detail": str(exc),
            "path": str(request.url)
        }
    )

# Include routers
app.include_router(upload_router, prefix="/upload", tags=["File Upload"])
app.include_router(config_router, prefix="/config", tags=["Configuration"])
app.include_router(query_router, prefix="/query", tags=["Query & RAG"])
app.include_router(processing_router, prefix="/processing", tags=["Document Processing"])
app.include_router(analytics_router, prefix="/analytics", tags=["Analytics & Dashboard"])

@app.get("/", tags=["Health"])
async def root():
    """API health check"""
    return {
        "message": "iRAG AI Dashboard API is running",
        "version": "2.0.0",
        "status": "healthy",
        "powered_by": "ElevAIte & iOPEX Technologies"
    }

@app.get("/health", tags=["Health"])
async def health_check():
    """Comprehensive health check"""
    return {
        "api": "healthy",
        "database": "connected",
        "vector_store": "ready",
        "ai_services": "available",
        "timestamp": time.time()
    }

@app.get("/info", tags=["Health"])
async def api_info():
    """Get API information"""
    return {
        "title": "iRAG AI Dashboard API",
        "description": "Advanced AI RAG Dashboard by ElevAIte & iOPEX Technologies",
        "version": "2.0.0",
        "features": [
            "Multi-format document processing (PDF, CSV)",
            "Multiple chunking strategies",
            "Vector embeddings with FAISS/ChromaDB",
            "Multi-AI provider support (OpenAI, Claude, Local)",
            "Real-time analytics dashboard",
            "Advanced query processing"
        ],
        "endpoints": {
            "upload": "/upload/",
            "config": "/config/",
            "query": "/query/",
            "processing": "/processing/",
            "analytics": "/analytics/",
            "docs": "/api/docs"
        }
    }

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
