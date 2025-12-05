"""
Configuration management for MarketSight
Loads environment variables and provides typed configuration objects
"""

from pydantic_settings import BaseSettings
from typing import List, Optional
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Environment
    environment: str = "development"
    
    # LLM Configuration
    openai_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    perplexity_api_key: Optional[str] = None
    primary_llm: str = "groq/llama-3.3-70b-versatile"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Database
    database_url: str = "sqlite:///./marketsight_news.db"
    
    # ChromaDB
    chroma_persist_directory: str = "./data/chromadb"
    chroma_collection_news: str = "news_articles"
    chroma_collection_entities: str = "entity_embeddings"
    
    # News Sources
    rss_poll_interval_minutes: int = 15
    max_articles_per_fetch: int = 50
    rss_timeout_seconds: int = 30
    
    # Deduplication
    similarity_threshold: float = 0.85
    min_article_length: int = 100
    
    # Entity Extraction
    spacy_model: str = "en_core_web_lg"
    ner_confidence_threshold: float = 0.7
    
    # Stock Impact
    direct_mention_confidence: float = 1.0
    sector_impact_confidence: float = 0.7
    regulatory_impact_confidence: float = 0.5
    
    # Query
    max_query_results: int = 20
    semantic_search_top_k: int = 50
    
    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: List[str] = ["http://localhost:3000", "http://localhost:8000"]
    
    # Logging
    log_level: str = "INFO"
    log_file: str = "./logs/marketsight.log"
    
    # Feature Flags
    enable_sentiment_analysis: bool = True
    enable_realtime_alerts: bool = False
    enable_supply_chain_analysis: bool = False
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()


# Ensure directories exist
def ensure_directories():
    """Create necessary directories if they don't exist"""
    Path(settings.chroma_persist_directory).mkdir(parents=True, exist_ok=True)
    Path(settings.log_file).parent.mkdir(parents=True, exist_ok=True)
    Path("./data/stock_database").mkdir(parents=True, exist_ok=True)


ensure_directories()
