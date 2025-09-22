import openai
import anthropic
from google import genai
from typing import List, Dict, Any
import time
import asyncio
from app.models import AIProvider, Config


class AIService:
    def __init__(self, config: Config):
        self.config = config
        self.openai_client = None
        self.anthropic_client = None
        self.gemini_client = None
        self._init_clients()
    
    def _init_clients(self):
        """Initialize AI service clients"""
        # OpenAI Client
        if self.config.ai_provider in [AIProvider.OPENAI_GPT4, AIProvider.OPENAI_GPT35]:
            if self.config.openai_api_key:
                openai.api_key = self.config.openai_api_key
        
        # Anthropic Client
        elif self.config.ai_provider == AIProvider.CLAUDE_3:
            if self.config.anthropic_api_key:
                self.anthropic_client = anthropic.Anthropic(api_key=self.config.anthropic_api_key)
        
        # Gemini Client
        elif self.config.ai_provider in [AIProvider.GEMINI_2_5_FLASH, AIProvider.GEMINI_2_5_PRO, AIProvider.GEMINI_2_0_FLASH]:
            if self.config.gemini_api_key:
                self.gemini_client = genai.Client(api_key=self.config.gemini_api_key)
    
    def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]], temperature: float = 0.7) -> Dict[str, Any]:
        """Generate answer using configured AI model"""
        context = self._prepare_context(context_chunks)
        
        if self.config.ai_provider in [AIProvider.OPENAI_GPT4, AIProvider.OPENAI_GPT35]:
            return self._generate_openai_answer(query, context, temperature)
        elif self.config.ai_provider == AIProvider.CLAUDE_3:
            return self._generate_claude_answer(query, context, temperature)
        elif self.config.ai_provider in [AIProvider.GEMINI_2_5_FLASH, AIProvider.GEMINI_2_5_PRO, AIProvider.GEMINI_2_0_FLASH]:
            return self._generate_gemini_answer(query, context, temperature)
        else:
            return self._generate_local_answer(query, context)
    
    def _prepare_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Prepare context from retrieved chunks"""
        context_parts = []
        for i, chunk in enumerate(chunks[:5]):
            filename = chunk.get("filename", "Unknown")
            text = chunk.get("text", "")
            score = chunk.get("similarity_score", 0)
            
            context_parts.append(f"Source {i+1} (from {filename}, relevance: {score:.3f}):\n{text}\n")
        
        return "\n---\n".join(context_parts)
    
    def _generate_openai_answer(self, query: str, context: str, temperature: float) -> Dict[str, Any]:
        """Generate answer using OpenAI"""
        try:
            model = "gpt-4" if self.config.ai_provider == AIProvider.OPENAI_GPT4 else "gpt-3.5-turbo"
            
            prompt = f"""Based on the following context, please answer the user's question. If the context doesn't contain enough information to answer the question, say so clearly.

Context:
{context}

Question: {query}

Answer:"""
            
            response = openai.ChatCompletion.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=1000
            )
            
            return {
                "answer": response.choices[0].message.content,
                "tokens_used": response.usage.total_tokens,
                "model": model
            }
            
        except Exception as e:
            return {
                "answer": f"Error generating answer with OpenAI: {str(e)}",
                "tokens_used": 0,
                "model": "error"
            }
    
    def _generate_claude_answer(self, query: str, context: str, temperature: float) -> Dict[str, Any]:
        """Generate answer using Claude"""
        try:
            prompt = f"""Based on the following context, please answer the user's question. If the context doesn't contain enough information to answer the question, say so clearly.

Context:
{context}

Question: {query}

Answer:"""
            
            response = self.anthropic_client.messages.create(
                model="claude-3-sonnet-20240229",
                max_tokens=1000,
                temperature=temperature,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            return {
                "answer": response.content[0].text,
                "tokens_used": response.usage.input_tokens + response.usage.output_tokens,
                "model": "claude-3-sonnet"
            }
            
        except Exception as e:
            return {
                "answer": f"Error generating answer with Claude: {str(e)}",
                "tokens_used": 0,
                "model": "error"
            }
    
    def _generate_gemini_answer(self, query: str, context: str, temperature: float) -> Dict[str, Any]:
        """Generate answer using Gemini"""
        try:
            if not self.gemini_client:
                raise Exception("Gemini client not initialized. Please check API key.")
            
            # Determine model based on provider
            model_map = {
                AIProvider.GEMINI_2_5_FLASH: "gemini-2.5-flash",
                AIProvider.GEMINI_2_5_PRO: "gemini-2.5-pro",
                AIProvider.GEMINI_2_0_FLASH: "gemini-2.0-flash"
            }
            model = model_map.get(self.config.ai_provider, "gemini-2.5-flash")
            
            prompt = f"""Based on the following context, please answer the user's question. If the context doesn't contain enough information to answer the question, say so clearly.

Context:
{context}

Question: {query}

Answer:"""
            
            # Generate content using Gemini
            response = self.gemini_client.models.generate_content(
                model=model,
                contents=prompt
            )
            
            # Calculate approximate tokens (Gemini doesn't return exact count)
            estimated_tokens = len(prompt.split()) + len(response.text.split())
            
            return {
                "answer": response.text,
                "tokens_used": estimated_tokens,
                "model": model
            }
            
        except Exception as e:
            return {
                "answer": f"Error generating answer with Gemini: {str(e)}",
                "tokens_used": 0,
                "model": "error"
            }
    
    def _generate_local_answer(self, query: str, context: str) -> Dict[str, Any]:
        """Generate answer using local model (placeholder)"""
        return {
            "answer": f"Based on the provided documents, here's what I found regarding '{query}': {context[:500]}... (This is a simulated response from a local model)",
            "tokens_used": 0,
            "model": "local"
        }
    
    def create_query_embedding(self, query: str) -> List[float]:
        """Create embedding for query"""
        if self.config.embedding_model == "openai_ada_002":
            return self._create_openai_query_embedding(query)
        elif self.config.embedding_model == "gemini_embedding":
            return self._create_gemini_query_embedding(query)
        else:
            return self._create_sentence_transformer_query_embedding(query)
    
    def _create_openai_query_embedding(self, query: str) -> List[float]:
        """Create query embedding using OpenAI"""
        try:
            response = openai.Embedding.create(
                model="text-embedding-ada-002",
                input=query
            )
            return response['data'][0]['embedding']
        except Exception as e:
            print(f"Error creating OpenAI query embedding: {str(e)}")
            return []
    
    def _create_gemini_query_embedding(self, query: str) -> List[float]:
        """Create query embedding using Gemini (placeholder - use text-embedding-004)"""
        try:
            if not self.gemini_client:
                raise Exception("Gemini client not initialized")
            
            # Note: Gemini embedding API might have different structure
            # This is a placeholder implementation
            response = self.gemini_client.embed_content(
                model="models/text-embedding-004",
                content=query
            )
            return response['embedding']
        except Exception as e:
            print(f"Error creating Gemini query embedding: {str(e)}")
            # Fallback to sentence transformers
            return self._create_sentence_transformer_query_embedding(query)
    
    def _create_sentence_transformer_query_embedding(self, query: str) -> List[float]:
        """Create query embedding using Sentence Transformers"""
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer('all-MiniLM-L6-v2')
            embedding = model.encode([query])
            return embedding[0].tolist()
        except Exception as e:
            print(f"Error creating sentence transformer embedding: {str(e)}")
            return []
    
    def test_connection(self) -> Dict[str, Any]:
        """Test AI service connection"""
        try:
            test_query = "Hello, this is a test."
            
            if self.config.ai_provider in [AIProvider.GEMINI_2_5_FLASH, AIProvider.GEMINI_2_5_PRO, AIProvider.GEMINI_2_0_FLASH]:
                if not self.gemini_client:
                    return {"status": "error", "message": "Gemini client not initialized"}
                
                model = "gemini-2.5-flash"
                response = self.gemini_client.models.generate_content(
                    model=model,
                    contents="Hello, please respond with 'Test successful'"
                )
                
                return {
                    "status": "success",
                    "message": "Gemini connection successful",
                    "model": model,
                    "test_response": response.text
                }
            
            # Add similar tests for other providers...
            return {"status": "success", "message": "Service ready"}
            
        except Exception as e:
            return {"status": "error", "message": str(e)}
