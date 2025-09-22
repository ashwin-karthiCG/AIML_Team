import os
import time
import PyPDF2
import pandas as pd
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import openai
from app.models import Config, ChunkingMethod

class DocumentProcessor:
    def __init__(self, config: Config):
        self.config = config
        self.sentence_model = None
        if config.embedding_model == "sentence_transformers":
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def extract_text_from_csv(self, file_path: str) -> str:
        """Extract text from CSV file"""
        try:
            df = pd.read_csv(file_path)
            # Convert DataFrame to a readable text format
            text = f"Dataset with {len(df)} rows and {len(df.columns)} columns:\n\n"
            text += f"Columns: {', '.join(df.columns.tolist())}\n\n"
            
            # Add sample data
            text += "Sample Data:\n"
            text += df.head(10).to_string(index=False)
            
            # Add statistical summary if numeric columns exist
            numeric_cols = df.select_dtypes(include=['number']).columns
            if len(numeric_cols) > 0:
                text += f"\n\nStatistical Summary:\n"
                text += df[numeric_cols].describe().to_string()
            
            return text
        except Exception as e:
            raise Exception(f"Error extracting text from CSV: {str(e)}")
    
    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """Split text into chunks based on configuration"""
        if self.config.chunking_method == ChunkingMethod.FIXED_SIZE:
            return self._fixed_size_chunking(text)
        elif self.config.chunking_method == ChunkingMethod.SEMANTIC:
            return self._semantic_chunking(text)
        elif self.config.chunking_method == ChunkingMethod.SENTENCE_BASED:
            return self._sentence_based_chunking(text)
        else:
            return self._paragraph_based_chunking(text)
    
    def _fixed_size_chunking(self, text: str) -> List[Dict[str, Any]]:
        """Fixed size chunking with overlap"""
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = start + self.config.chunk_size
            chunk_text = text[start:end]
            
            if chunk_text.strip():
                chunks.append({
                    "id": chunk_id,
                    "text": chunk_text.strip(),
                    "start_pos": start,
                    "end_pos": end,
                    "length": len(chunk_text.strip())
                })
                chunk_id += 1
            
            start = end - self.config.chunk_overlap
            
        return chunks
    
    def _semantic_chunking(self, text: str) -> List[Dict[str, Any]]:
        """Semantic chunking based on sentence similarity"""
        sentences = text.split('.')
        chunks = []
        current_chunk = ""
        chunk_id = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            if len(current_chunk + sentence) < self.config.chunk_size:
                current_chunk += sentence + "."
            else:
                if current_chunk.strip():
                    chunks.append({
                        "id": chunk_id,
                        "text": current_chunk.strip(),
                        "length": len(current_chunk.strip())
                    })
                    chunk_id += 1
                current_chunk = sentence + "."
        
        if current_chunk.strip():
            chunks.append({
                "id": chunk_id,
                "text": current_chunk.strip(),
                "length": len(current_chunk.strip())
            })
        
        return chunks
    
    def _sentence_based_chunking(self, text: str) -> List[Dict[str, Any]]:
        """Split by sentences"""
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        chunks = []
        
        for i, sentence in enumerate(sentences):
            if sentence:
                chunks.append({
                    "id": i,
                    "text": sentence,
                    "length": len(sentence)
                })
        
        return chunks
    
    def _paragraph_based_chunking(self, text: str) -> List[Dict[str, Any]]:
        """Split by paragraphs"""
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        chunks = []
        
        for i, paragraph in enumerate(paragraphs):
            if paragraph:
                chunks.append({
                    "id": i,
                    "text": paragraph,
                    "length": len(paragraph)
                })
        
        return chunks
    
    def create_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create embeddings for text chunks"""
        if self.config.embedding_model == "openai_ada_002":
            return self._create_openai_embeddings(chunks)
        elif self.config.embedding_model == "sentence_transformers":
            return self._create_sentence_transformer_embeddings(chunks)
        else:
            return self._create_huggingface_embeddings(chunks)
    
    def _create_openai_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create embeddings using OpenAI"""
        if not self.config.openai_api_key:
            raise Exception("OpenAI API key not provided")
        
        openai.api_key = self.config.openai_api_key
        embedded_chunks = []
        
        for chunk in chunks:
            try:
                response = openai.Embedding.create(
                    model="text-embedding-ada-002",
                    input=chunk["text"]
                )
                chunk["embedding"] = response['data'][0]['embedding']
                embedded_chunks.append(chunk)
            except Exception as e:
                print(f"Error creating embedding for chunk {chunk['id']}: {str(e)}")
        
        return embedded_chunks
    
    def _create_sentence_transformer_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create embeddings using Sentence Transformers"""
        if not self.sentence_model:
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.sentence_model.encode(texts)
        
        for i, chunk in enumerate(chunks):
            chunk["embedding"] = embeddings[i].tolist()
        
        return chunks
    
    def _create_huggingface_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create embeddings using Hugging Face models"""
        # Placeholder for Hugging Face implementation
        return self._create_sentence_transformer_embeddings(chunks)
