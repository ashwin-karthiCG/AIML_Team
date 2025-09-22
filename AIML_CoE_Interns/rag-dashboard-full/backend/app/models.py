from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum
from datetime import datetime

class AIProvider(str, Enum):
    OPENAI_GPT4 = "openai_gpt4"
    OPENAI_GPT35 = "openai_gpt35"
    CLAUDE_3 = "claude_3"
    GEMINI_2_5_FLASH = "gemini_2_5_flash"
    GEMINI_2_5_PRO = "gemini_2_5_pro"
    GEMINI_2_0_FLASH = "gemini_2_0_flash"
    HUGGINGFACE_LOCAL = "huggingface_local"

class ChunkingMethod(str, Enum):
    FIXED_SIZE = "fixed_size"
    SEMANTIC = "semantic"
    SENTENCE_BASED = "sentence_based"
    PARAGRAPH_BASED = "paragraph_based"

class EmbeddingModel(str, Enum):
    OPENAI_ADA = "openai_ada_002"
    SENTENCE_TRANSFORMERS = "sentence_transformers"
    HUGGINGFACE_BERT = "huggingface_bert"
    GEMINI_EMBEDDING = "gemini_embedding"

class VectorDB(str, Enum):
    FAISS = "faiss"
    CHROMA = "chroma"
    PINECONE = "pinecone"

class Config(BaseModel):
    # AI Configuration
    ai_provider: AIProvider = AIProvider.GEMINI_2_5_FLASH
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    
    # Chunking Configuration
    chunking_method: ChunkingMethod = ChunkingMethod.FIXED_SIZE
    chunk_size: int = Field(default=500, ge=100, le=2000)
    chunk_overlap: int = Field(default=50, ge=0, le=500)
    
    # Embedding Configuration
    embedding_model: EmbeddingModel = EmbeddingModel.SENTENCE_TRANSFORMERS
    
    # Vector DB Configuration
    vector_db: VectorDB = VectorDB.FAISS
    
    # Processing Configuration
    batch_size: int = Field(default=10, ge=1, le=100)
    
    # Gemini Specific Settings
    gemini_temperature: float = Field(default=0.7, ge=0, le=1)
    gemini_max_output_tokens: int = Field(default=1000, ge=100, le=8000)

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    max_results: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=0.7, ge=0, le=1)

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    response_time: float
    tokens_used: Optional[int] = None
    model_used: str

class FileInfo(BaseModel):
    filename: str
    size: int
    type: str
    upload_time: datetime
    processing_status: str
    chunks_count: Optional[int] = None
    error_message: Optional[str] = None

class ProcessingResult(BaseModel):
    filename: str
    success: bool
    chunks_created: int
    embeddings_created: int
    processing_time: float
    error_message: Optional[str] = None
