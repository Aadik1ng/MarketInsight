"""
LangGraph State Definitions
Typed state objects for multi-agent workflows
"""

from typing import TypedDict, List, Dict, Any, Optional
from datetime import datetime


class NewsArticleState(TypedDict):
    """State for a single news article being processed"""
    # Raw data
    title: str
    content: str
    source: str
    source_url: str
    published_at: datetime
    author: Optional[str]
    
    # Processing metadata
    article_id: Optional[int]
    embedding_id: Optional[str]
    word_count: int
    
    # Deduplication
    is_duplicate: bool
    canonical_story_id: Optional[int]
    similar_articles: List[Dict[str, Any]]
    similarity_score: Optional[float]
    
    # Entity extraction
    entities: List[Dict[str, Any]]
    extraction_confidence: float
    
    # Stock impact
    stock_impacts: List[Dict[str, Any]]
    
    # Sentiment (bonus)
    sentiment_score: Optional[float]
    sentiment_label: Optional[str]
    
    # Processing status
    processing_stage: str  # ingested, deduplicated, entities_extracted, impact_analyzed, stored
    errors: List[str]


class NewsProcessingState(TypedDict):
    """State for batch news processing workflow"""
    # Input
    source_name: str
    articles: List[NewsArticleState]
    
    # Processing stats
    total_articles: int
    processed_articles: int
    duplicate_articles: int
    unique_stories: int
    failed_articles: int
    
    # Timing
    started_at: datetime
    completed_at: Optional[datetime]
    
    # Results
    new_article_ids: List[int]
    errors: List[Dict[str, Any]]


class QueryState(TypedDict):
    """State for query processing workflow"""
    # Input
    query_text: str
    user_id: Optional[str]
    
    # Query analysis
    query_type: str  # company, sector, regulator, thematic, stock_symbol
    extracted_entities: List[Dict[str, Any]]
    expanded_keywords: List[str]
    
    # Context expansion
    related_companies: List[str]
    related_sectors: List[str]
    related_stocks: List[str]
    
    # Retrieval
    retrieved_articles: List[Dict[str, Any]]
    relevance_scores: List[float]
    
    # Ranking
    ranked_results: List[Dict[str, Any]]
    
    # Response
    response_text: str
    response_metadata: Dict[str, Any]
    
    # Timing
    execution_time_ms: float
    
    # Errors
    errors: List[str]


class EntityExtractionState(TypedDict):
    """State for entity extraction from article"""
    # Input
    text: str
    article_id: int
    
    # Extracted entities
    companies: List[Dict[str, Any]]
    sectors: List[Dict[str, Any]]
    regulators: List[Dict[str, Any]]
    people: List[Dict[str, Any]]
    events: List[Dict[str, Any]]
    
    # All entities combined
    all_entities: List[Dict[str, Any]]
    
    # Confidence
    extraction_confidence: float
    
    # Errors
    errors: List[str]


class StockImpactState(TypedDict):
    """State for stock impact analysis"""
    # Input
    article_id: int
    title: str
    content: str
    entities: List[Dict[str, Any]]
    
    # Impact analysis
    direct_impacts: List[Dict[str, Any]]  # Direct company mentions
    sector_impacts: List[Dict[str, Any]]  # Sector-wide impacts
    regulatory_impacts: List[Dict[str, Any]]  # Regulatory impacts
    supply_chain_impacts: List[Dict[str, Any]]  # Supply chain impacts (bonus)
    
    # All impacts combined
    all_impacts: List[Dict[str, Any]]
    
    # Errors
    errors: List[str]


class DeduplicationState(TypedDict):
    """State for deduplication analysis"""
    # Input
    article: NewsArticleState
    
    # Similar articles
    similar_articles: List[Dict[str, Any]]
    
    # Deduplication decision
    is_duplicate: bool
    canonical_story_id: Optional[int]
    similarity_threshold: float
    max_similarity: float
    
    # Reasoning
    dedup_reasoning: str
    
    # Errors
    errors: List[str]
