import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Any, Tuple
import chromadb
from app.models import VectorDB

class VectorStore:
    def __init__(self, db_type: VectorDB, collection_name: str = "documents"):
        self.db_type = db_type
        self.collection_name = collection_name
        self.index = None
        self.chunks = []
        self.dimension = None
        
        if db_type == VectorDB.FAISS:
            self._init_faiss()
        elif db_type == VectorDB.CHROMA:
            self._init_chroma()
    
    def _init_faiss(self):
        """Initialize FAISS vector store"""
        self.index_path = f"vector_store_{self.collection_name}.faiss"
        self.chunks_path = f"chunks_{self.collection_name}.pkl"
        
        if os.path.exists(self.index_path) and os.path.exists(self.chunks_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.chunks_path, 'rb') as f:
                self.chunks = pickle.load(f)
            if self.chunks:
                self.dimension = len(self.chunks[0].get("embedding", []))
    
    def _init_chroma(self):
        """Initialize ChromaDB vector store"""
        self.client = chromadb.PersistentClient(path="chroma_db")
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
        except:
            self.collection = self.client.create_collection(name=self.collection_name)
    
    def add_documents(self, chunks: List[Dict[str, Any]], filename: str):
        """Add document chunks to vector store"""
        if self.db_type == VectorDB.FAISS:
            return self._add_to_faiss(chunks, filename)
        elif self.db_type == VectorDB.CHROMA:
            return self._add_to_chroma(chunks, filename)
    
    def _add_to_faiss(self, chunks: List[Dict[str, Any]], filename: str):
        """Add chunks to FAISS index"""
        if not chunks:
            return
        
        embeddings = []
        for chunk in chunks:
            if "embedding" in chunk:
                embeddings.append(chunk["embedding"])
                chunk["filename"] = filename
                self.chunks.append(chunk)
        
        if not embeddings:
            return
        
        embeddings_array = np.array(embeddings).astype('float32')
        
        if self.index is None:
            self.dimension = embeddings_array.shape[1]
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings_array)
        self.index.add(embeddings_array)
        
        # Save index and chunks
        faiss.write_index(self.index, self.index_path)
        with open(self.chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)
    
    def _add_to_chroma(self, chunks: List[Dict[str, Any]], filename: str):
        """Add chunks to ChromaDB"""
        documents = []
        embeddings = []
        ids = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            if "embedding" in chunk:
                documents.append(chunk["text"])
                embeddings.append(chunk["embedding"])
                ids.append(f"{filename}_{chunk['id']}_{i}")
                metadatas.append({
                    "filename": filename,
                    "chunk_id": chunk["id"],
                    "length": chunk["length"]
                })
        
        if documents:
            self.collection.add(
                embeddings=embeddings,
                documents=documents,
                ids=ids,
                metadatas=metadatas
            )
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        if self.db_type == VectorDB.FAISS:
            return self._search_faiss(query_embedding, top_k)
        elif self.db_type == VectorDB.CHROMA:
            return self._search_chroma(query_embedding, top_k)
    
    def _search_faiss(self, query_embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
        """Search using FAISS"""
        if self.index is None or not self.chunks:
            return []
        
        query_vector = np.array([query_embedding]).astype('float32')
        faiss.normalize_L2(query_vector)
        
        scores, indices = self.index.search(query_vector, top_k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.chunks):
                chunk = self.chunks[idx].copy()
                chunk["similarity_score"] = float(score)
                chunk["rank"] = i + 1
                results.append(chunk)
        
        return results
    
    def _search_chroma(self, query_embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
        """Search using ChromaDB"""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        formatted_results = []
        if results['documents']:
            for i, (doc, metadata, distance) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                formatted_results.append({
                    "text": doc,
                    "filename": metadata["filename"],
                    "chunk_id": metadata["chunk_id"],
                    "length": metadata["length"],
                    "similarity_score": 1 - distance,  # Convert distance to similarity
                    "rank": i + 1
                })
        
        return formatted_results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        if self.db_type == VectorDB.FAISS:
            return {
                "total_vectors": self.index.ntotal if self.index else 0,
                "dimension": self.dimension if self.dimension else 0,
                "index_size_mb": os.path.getsize(self.index_path) / (1024 * 1024) if os.path.exists(self.index_path) else 0
            }
        elif self.db_type == VectorDB.CHROMA:
            count = self.collection.count()
            return {
                "total_vectors": count,
                "dimension": 384,  # Default for sentence-transformers
                "index_size_mb": 0  # ChromaDB handles this internally
            }
