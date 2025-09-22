from fastapi import APIRouter
from app.models import Config

router = APIRouter()

current_config = Config()

@router.get("/")
def get_config():
    return current_config

@router.post("/")
def set_config(config: Config):
    global current_config
    current_config = config
    return {"status": "configuration updated successfully"}

@router.get("/options")
def get_config_options():
    return {
        "ai_providers": [
            {"value": "openai_gpt4", "label": "OpenAI GPT-4"},
            {"value": "openai_gpt35", "label": "OpenAI GPT-3.5"},
            {"value": "claude_3", "label": "Anthropic Claude 3"},
            {"value": "gemini_2_5_flash", "label": "Google Gemini 2.5 Flash"},
            {"value": "gemini_2_5_pro", "label": "Google Gemini 2.5 Pro"},
            {"value": "gemini_2_0_flash", "label": "Google Gemini 2.0 Flash"},
            {"value": "huggingface_local", "label": "Hugging Face (Local)"}
        ],
        "chunking_methods": [
            {"value": "fixed_size", "label": "Fixed Size Chunking"},
            {"value": "semantic", "label": "Semantic Chunking"},
            {"value": "sentence_based", "label": "Sentence-Based"},
            {"value": "paragraph_based", "label": "Paragraph-Based"}
        ],
        "embedding_models": [
            {"value": "openai_ada_002", "label": "OpenAI Ada-002"},
            {"value": "sentence_transformers", "label": "Sentence Transformers"},
            {"value": "huggingface_bert", "label": "Hugging Face BERT"},
            {"value": "gemini_embedding", "label": "Google Gemini Embedding"}
        ],
        "vector_dbs": [
            {"value": "faiss", "label": "FAISS"},
            {"value": "chroma", "label": "ChromaDB"},
            {"value": "pinecone", "label": "Pinecone"}
        ]
    }

@router.post("/test-connection")
def test_ai_connection():
    """Test connection to configured AI service"""
    from app.services.ai_service import AIService
    
    ai_service = AIService(current_config)
    result = ai_service.test_connection()
    return result
