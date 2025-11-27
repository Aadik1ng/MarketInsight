"""
Qdrant Client - Vector database integration for RAG.
Handles document storage, embedding, and semantic search.
"""

import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False
    print("Warning: qdrant-client not installed")

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    print("Warning: sentence-transformers not installed")


class QdrantVectorDB:
    """Qdrant vector database client for document storage and retrieval."""
    
    def __init__(self):
        self.url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.api_key = os.getenv("QDRANT_API_KEY")
        self.collection = os.getenv("QDRANT_COLLECTION", "financial_documents")
        
        self.client = None
        self.encoder = None
        self.enabled = QDRANT_AVAILABLE and EMBEDDINGS_AVAILABLE
        
        if self.enabled:
            try:
                self._initialize()
            except Exception as e:
                print(f"Qdrant initialization error: {e}")
                self.enabled = False
    
    def _initialize(self):
        """Initialize Qdrant client and embedding model."""
        # Connect to Qdrant
        if self.api_key:
            self.client = QdrantClient(url=self.url, api_key=self.api_key)
        else:
            self.client = QdrantClient(url=self.url)
        
        # Initialize embedding model
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Ensure collection exists
        self._ensure_collection()
    
    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        if not self.client:
            return
        
        try:
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if self.collection not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
                )
        except Exception as e:
            print(f"Collection creation error: {e}")
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding vector for text.
        
        Args:
            text: Text to embed
        
        Returns:
            384-dimensional embedding vector
        """
        if not self.encoder:
            return []
        
        return self.encoder.encode(text).tolist()
    
    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict[str, Any]]] = None) -> bool:
        """
        Add documents to Qdrant collection.
        
        Args:
            texts: List of document texts
            metadatas: List of metadata dictionaries
        
        Returns:
            Success status
        """
        if not self.enabled or not self.client:
            return False
        
        try:
            points = []
            for i, text in enumerate(texts):
                embedding = self.embed_text(text)
                metadata = metadatas[i] if metadatas and i < len(metadatas) else {}
                
                points.append(PointStruct(
                    id=i,
                    vector=embedding,
                    payload={"text": text, **metadata}
                ))
            
            self.client.upsert(collection_name=self.collection, points=points)
            return True
            
        except Exception as e:
            print(f"Document addition error: {e}")
            return False
    
    def search(self, query: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for similar documents using vector search.
        
        Args:
            query: Search query
            top_k: Number of results to return
            filters: Optional metadata filters
        
        Returns:
            List of search results with text and metadata
        """
        if not self.enabled or not self.client:
            return []
        
        try:
            query_vector = self.embed_text(query)
            
            # Build filter if provided
            search_filter = None
            if filters:
                conditions = []
                for key, value in filters.items():
                    conditions.append(FieldCondition(
                        key=key,
                        match=MatchValue(value=value)
                    ))
                if conditions:
                    search_filter = Filter(must=conditions)
            
            # Search
            results = self.client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                limit=top_k,
                query_filter=search_filter
            )
            
            # Format results
            formatted = []
            for result in results:
                formatted.append({
                    "text": result.payload.get("text", ""),
                    "score": result.score,
                    "metadata": {k: v for k, v in result.payload.items() if k != "text"}
                })
            
            return formatted
            
        except Exception as e:
            print(f"Search error: {e}")
            return []


def connect_qdrant() -> QdrantVectorDB:
    """
    Connect to Qdrant vector database.
    
    Returns:
        QdrantVectorDB instance
    """
    return QdrantVectorDB()


import json

def search_documents(query: str, top_k: int, filters_json: str) -> List[Dict[str, Any]]:
    """
    Search Qdrant vector database for relevant documents.
    
    Args:
        query: Search query
        top_k: Number of results
        filters_json: Metadata filters as JSON string (e.g., '{"company": "Microsoft"}')
    
    Returns:
        List of relevant documents with scores
    """
    db = connect_qdrant()
    if not db.enabled:
        return [{"error": "Qdrant not available"}]
    
    try:
        filters = json.loads(filters_json)
    except:
        filters = {}
        
    return db.search(query, top_k, filters)


def retrieve_context(query: str, filters_json: str) -> str:
    """
    Retrieve contextualized information from documents.
    
    Args:
        query: Information need
        filters_json: Filters as JSON string
    
    Returns:
        Concatenated relevant document excerpts
    """
    try:
        filters = json.loads(filters_json)
    except:
        filters = {}

    results = search_documents(query, top_k=3, filters_json=json.dumps(filters))
    
    if not results or "error" in results[0]:
        return "No relevant documents found in knowledge base."
    
    context_parts = []
    for i, result in enumerate(results, 1):
        context_parts.append(f"[Source {i}] {result.get('text', '')}")
    
    return "\n\n".join(context_parts)


def ingest_text(text: str, metadata_json: str) -> Dict[str, Any]:
    """
    Ingest raw text into Qdrant.
    
    Args:
        text: Text content to ingest
        metadata_json: Metadata as JSON string (e.g., '{"source": "url"}')
    
    Returns:
        Ingestion result
    """
    db = connect_qdrant()
    if not db.enabled:
        return [{"error": "Qdrant not available"}]
    
    try:
        metadata = json.loads(metadata_json)
    except:
        metadata = {}
    
    # Simple chunking
    chunk_size = 1000
    overlap = 200
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start = end - overlap
    
    # Prepare metadata
    base_metadata = metadata or {}
    metadatas = [base_metadata.copy() for _ in chunks]
    
    success = db.add_documents(chunks, metadatas)
    
    if success:
        return {
            "status": "success",
            "chunks": len(chunks),
            "metadata": base_metadata
        }
    else:
        return {"error": "Failed to add documents to Qdrant"}
