from fastapi import APIRouter, HTTPException
import time
from app.models import QueryRequest, QueryResponse
from app.config import current_config
from app.services.ai_service import AIService
from app.services.vector_store import VectorStore



router = APIRouter()

# Global instances
ai_service = None
vector_store = None

def get_ai_service():
    global ai_service
    if ai_service is None:
        ai_service = AIService(current_config)
    return ai_service

def get_vector_store():
    global vector_store
    if vector_store is None:
        vector_store = VectorStore(current_config.vector_db)
    return vector_store

@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query documents using RAG pipeline"""
    start_time = time.time()

    try:
        ai_svc = get_ai_service()
        vector_db = get_vector_store()

        # Create query embedding
        query_embedding = ai_svc.create_query_embedding(request.query)

        if not query_embedding:
            raise HTTPException(status_code=500, detail="Failed to create query embedding")

        # Search for similar documents
        similar_docs = vector_db.search(query_embedding, top_k=request.max_results)

        if not similar_docs:
            return QueryResponse(
                answer="I couldn't find any relevant information in the uploaded documents to answer your question.",
                sources=[],
                response_time=time.time() - start_time,
                tokens_used=0
            )

        # Generate answer using AI
        ai_response = ai_svc.generate_answer(
            query=request.query,
            context_chunks=similar_docs,
            temperature=request.temperature
        )

        # Prepare sources
        sources = []
        for doc in similar_docs:
            sources.append({
                "filename": doc.get("filename", "Unknown"),
                "text_snippet": doc.get("text", "")[:200] + "...",
                "similarity_score": doc.get("similarity_score", 0),
                "chunk_id": doc.get("id", 0)
            })

        response_time = time.time() - start_time

        return QueryResponse(
            answer=ai_response["answer"],
            sources=sources,
            response_time=response_time,
            tokens_used=ai_response.get("tokens_used", 0)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@router.get("/health")
async def query_health():
    """Check query service health"""
    try:
        ai_svc = get_ai_service()
        vector_db = get_vector_store()

        # Test embedding creation
        test_embedding = ai_svc.create_query_embedding("test")

        # Get vector store stats
        stats = vector_db.get_stats()

        return {
            "status": "healthy",
            "embedding_service": "working" if test_embedding else "error",
            "vector_store": stats,
            "ai_provider": current_config.ai_provider,
            "embedding_model": current_config.embedding_model
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")
