"""
ChromaDB client for vector storage and semantic search
Handles news article embeddings and entity embeddings
"""

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional
import uuid

from src.config import settings


class ChromaDBClient:
    """ChromaDB client for vector operations"""
    
    def __init__(self):
        """Initialize ChromaDB client and embedding model"""
        # Initialize ChromaDB with persistence using PersistentClient
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_directory
        )
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(settings.embedding_model)
        
        # Get or create collections
        self.news_collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_news,
            metadata={"description": "News article embeddings for semantic search and deduplication"}
        )
        
        self.entity_collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_entities,
            metadata={"description": "Entity embeddings for entity matching"}
        )
        
        print(f"✅ ChromaDB initialized: {settings.chroma_persist_directory}")
        print(f"   - News collection: {self.news_collection.count()} documents")
        print(f"   - Entity collection: {self.entity_collection.count()} documents")
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding vector for text"""
        embedding = self.embedding_model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def add_news_article(
        self,
        article_id: int,
        title: str,
        content: str,
        metadata: Dict[str, Any]
    ) -> str:
        """
        Add news article to ChromaDB
        
        Args:
            article_id: Database article ID
            title: Article title
            content: Article content
            metadata: Additional metadata (source, published_at, etc.)
        
        Returns:
            ChromaDB document ID
        """
        # Combine title and content for embedding
        text = f"{title}\n\n{content}"
        embedding = self.generate_embedding(text)
        
        # Generate unique document ID
        doc_id = f"article_{article_id}_{uuid.uuid4().hex[:8]}"
        
        # Add to collection
        self.news_collection.add(
            embeddings=[embedding],
            documents=[text],
            metadatas=[{
                "article_id": article_id,
                "title": title,
                "source": metadata.get("source", ""),
                "published_at": str(metadata.get("published_at", "")),
                **metadata
            }],
            ids=[doc_id]
        )
        
        return doc_id
    
    def find_similar_articles(
        self,
        text: str,
        top_k: int = 10,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Find similar articles using semantic search
        
        Args:
            text: Query text (title + content)
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score (0-1)
        
        Returns:
            List of similar articles with metadata and similarity scores
        """
        embedding = self.generate_embedding(text)
        
        results = self.news_collection.query(
            query_embeddings=[embedding],
            n_results=top_k
        )
        
        similar_articles = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i, doc_id in enumerate(results['ids'][0]):
                distance = results['distances'][0][i]
                # Convert distance to similarity (cosine similarity)
                similarity = 1 - distance
                
                # Filter by threshold if provided
                if similarity_threshold and similarity < similarity_threshold:
                    continue
                
                similar_articles.append({
                    'doc_id': doc_id,
                    'article_id': results['metadatas'][0][i].get('article_id'),
                    'title': results['metadatas'][0][i].get('title'),
                    'similarity': similarity,
                    'metadata': results['metadatas'][0][i]
                })
        
        return similar_articles
    
    def search_news(
        self,
        query: str,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Semantic search for news articles
        
        Args:
            query: Natural language query
            top_k: Number of results
            filters: Metadata filters (e.g., {"source": "MoneyControl"})
        
        Returns:
            List of matching articles with relevance scores
        """
        embedding = self.generate_embedding(query)
        
        # Build where clause for filtering
        where = filters if filters else None
        
        results = self.news_collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where
        )
        
        articles = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i, doc_id in enumerate(results['ids'][0]):
                distance = results['distances'][0][i]
                relevance = 1 - distance
                
                articles.append({
                    'doc_id': doc_id,
                    'article_id': results['metadatas'][0][i].get('article_id'),
                    'title': results['metadatas'][0][i].get('title'),
                    'relevance': relevance,
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i]
                })
        
        return articles
    
    def add_entity(
        self,
        entity_id: int,
        entity_name: str,
        entity_type: str,
        metadata: Dict[str, Any]
    ) -> str:
        """Add entity to ChromaDB for entity matching"""
        embedding = self.generate_embedding(entity_name)
        
        doc_id = f"entity_{entity_id}_{uuid.uuid4().hex[:8]}"
        
        self.entity_collection.add(
            embeddings=[embedding],
            documents=[entity_name],
            metadatas=[{
                "entity_id": entity_id,
                "entity_name": entity_name,
                "entity_type": entity_type,
                **metadata
            }],
            ids=[doc_id]
        )
        
        return doc_id
    
    def find_similar_entities(
        self,
        entity_name: str,
        entity_type: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Find similar entities for normalization"""
        embedding = self.generate_embedding(entity_name)
        
        where = {"entity_type": entity_type} if entity_type else None
        
        results = self.entity_collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            where=where
        )
        
        entities = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i, doc_id in enumerate(results['ids'][0]):
                distance = results['distances'][0][i]
                similarity = 1 - distance
                
                entities.append({
                    'doc_id': doc_id,
                    'entity_id': results['metadatas'][0][i].get('entity_id'),
                    'entity_name': results['metadatas'][0][i].get('entity_name'),
                    'entity_type': results['metadatas'][0][i].get('entity_type'),
                    'similarity': similarity,
                    'metadata': results['metadatas'][0][i]
                })
        
        return entities
    
    def delete_article(self, doc_id: str):
        """Delete article from ChromaDB"""
        self.news_collection.delete(ids=[doc_id])
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about collections"""
        return {
            'news_articles': self.news_collection.count(),
            'entities': self.entity_collection.count(),
            'embedding_model': settings.embedding_model,
            'persist_directory': settings.chroma_persist_directory
        }


# Global ChromaDB client instance
chroma_client = ChromaDBClient()
