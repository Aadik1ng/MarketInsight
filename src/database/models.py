"""
Database models for MarketSight
SQLAlchemy ORM models for news articles, entities, and stock impacts
"""

from sqlalchemy import Column, Integer, String, Text, Float, DateTime, Boolean, ForeignKey, JSON, Table
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()


# Association table for many-to-many relationship between articles and entities
article_entities = Table(
    'article_entities',
    Base.metadata,
    Column('article_id', Integer, ForeignKey('news_articles.id'), primary_key=True),
    Column('entity_id', Integer, ForeignKey('entities.id'), primary_key=True)
)


class NewsArticle(Base):
    """News article model"""
    __tablename__ = 'news_articles'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String(500), nullable=False, index=True)
    content = Column(Text, nullable=False)
    summary = Column(Text)
    source = Column(String(100), nullable=False, index=True)
    source_url = Column(String(500), unique=True, nullable=False)
    author = Column(String(200))
    published_at = Column(DateTime, nullable=False, index=True)
    fetched_at = Column(DateTime, default=datetime.utcnow)
    
    # Deduplication
    is_duplicate = Column(Boolean, default=False, index=True)
    canonical_story_id = Column(Integer, ForeignKey('unique_stories.id'), nullable=True)
    embedding_id = Column(String(100))  # ChromaDB document ID
    
    # Sentiment (bonus feature)
    sentiment_score = Column(Float, nullable=True)  # -1 to 1
    sentiment_label = Column(String(20), nullable=True)  # positive/negative/neutral
    
    # Metadata
    word_count = Column(Integer)
    language = Column(String(10), default='en')
    
    # Relationships
    canonical_story = relationship(
        "UniqueStory",
        foreign_keys=[canonical_story_id],
        back_populates="articles"
    )
    entities = relationship("Entity", secondary=article_entities, back_populates="articles")
    stock_impacts = relationship("StockImpact", back_populates="article")
    
    def __repr__(self):
        return f"<NewsArticle(id={self.id}, title='{self.title[:50]}...', source='{self.source}')>"


class UniqueStory(Base):
    """Unique story representing deduplicated news"""
    __tablename__ = 'unique_stories'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    canonical_article_id = Column(Integer, ForeignKey('news_articles.id'), nullable=False)
    title = Column(String(500), nullable=False)
    summary = Column(Text)
    first_seen_at = Column(DateTime, nullable=False)
    last_updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    duplicate_count = Column(Integer, default=0)
    source_urls = Column(JSON)  # List of all source URLs
    
    # Relationships
    articles = relationship(
        "NewsArticle",
        foreign_keys="NewsArticle.canonical_story_id",
        back_populates="canonical_story"
    )
    
    def __repr__(self):
        return f"<UniqueStory(id={self.id}, title='{self.title[:50]}...', duplicates={self.duplicate_count})>"


class Entity(Base):
    """Extracted entity (Company, Sector, Regulator, Person, Event)"""
    __tablename__ = 'entities'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(200), nullable=False, index=True)
    entity_type = Column(String(50), nullable=False, index=True)  # COMPANY, SECTOR, REGULATOR, PERSON, EVENT
    normalized_name = Column(String(200), index=True)  # Standardized name
    confidence = Column(Float, default=1.0)
    
    # Additional metadata
    extra_data = Column(JSON)  # Store additional info like ticker, sector, etc.
    
    # Relationships
    articles = relationship("NewsArticle", secondary=article_entities, back_populates="entities")
    
    def __repr__(self):
        return f"<Entity(id={self.id}, name='{self.name}', type='{self.entity_type}')>"


class StockImpact(Base):
    """Stock impact mapping for news articles"""
    __tablename__ = 'stock_impacts'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    article_id = Column(Integer, ForeignKey('news_articles.id'), nullable=False)
    stock_symbol = Column(String(20), nullable=False, index=True)
    company_name = Column(String(200), nullable=False)
    sector = Column(String(100), index=True)
    
    # Impact scoring
    confidence = Column(Float, nullable=False)  # 0.0 to 1.0
    impact_type = Column(String(50), nullable=False)  # direct, sector, regulatory, supply_chain
    
    # Sentiment impact (bonus)
    predicted_impact = Column(String(20))  # positive, negative, neutral
    impact_magnitude = Column(Float)  # 0.0 to 1.0
    
    # Relationships
    article = relationship("NewsArticle", back_populates="stock_impacts")
    
    def __repr__(self):
        return f"<StockImpact(symbol='{self.stock_symbol}', confidence={self.confidence}, type='{self.impact_type}')>"


class StockMetadata(Base):
    """Stock metadata and sector mappings"""
    __tablename__ = 'stock_metadata'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(20), unique=True, nullable=False, index=True)
    company_name = Column(String(200), nullable=False, index=True)
    sector = Column(String(100), index=True)
    industry = Column(String(100))
    exchange = Column(String(20))  # NSE, BSE
    market_cap = Column(Float)
    
    # Alternative names for matching
    aliases = Column(JSON)  # List of alternative company names
    
    # Metadata
    is_active = Column(Boolean, default=True)
    last_updated = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self):
        return f"<StockMetadata(symbol='{self.symbol}', name='{self.company_name}', sector='{self.sector}')>"


class QueryLog(Base):
    """Log of user queries for analytics"""
    __tablename__ = 'query_logs'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    query_text = Column(Text, nullable=False)
    query_type = Column(String(50))  # company, sector, regulator, thematic
    extracted_entities = Column(JSON)
    results_count = Column(Integer)
    execution_time_ms = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    def __repr__(self):
        return f"<QueryLog(id={self.id}, query='{self.query_text[:50]}...', results={self.results_count})>"
