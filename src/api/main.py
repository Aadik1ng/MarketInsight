"""
FastAPI Application for MarketSight
RESTful API for financial news intelligence system
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Query as QueryParam, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import json
import uvicorn
import fastapi_swagger_dark as fsd
import json
from src.config import settings
from src.database import init_db, get_db
from src.database.models import NewsArticle, UniqueStory, StockImpact, QueryLog, Entity
from src.workflows.news_workflows import NewsProcessingRunner, QueryRunner
from src.agents.shared.vector_store.chroma_client import chroma_client
from loguru import logger


# ============================================================================
# FastAPI App Initialization
# ============================================================================

app = FastAPI(
    title="MarketSight API",
    description="Financial News Intelligence System with Multi-Agent Processing",
    version="1.0.0",
    docs_url=None  # Disable default docs to use dark theme
)

# Install dark theme for Swagger UI
dark_theme_router = APIRouter()
fsd.install(dark_theme_router)
app.include_router(dark_theme_router)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Pydantic Models
# ============================================================================

class QueryRequest(BaseModel):
    """Query request model"""
    query: str
    user_id: Optional[str] = None


class QueryResponse(BaseModel):
    """Query response model"""
    query_text: str
    query_type: str
    results_count: int
    execution_time_ms: float
    results: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class NewsProcessingResponse(BaseModel):
    """News processing response model"""
    status: str
    total_articles: int
    processed_articles: int
    duplicate_articles: int
    unique_stories: int
    failed_articles: int


class StatsResponse(BaseModel):
    """Statistics response model"""
    total_articles: int
    unique_stories: int
    total_entities: int
    total_stock_impacts: int
    deduplication_rate: str
    vector_db_stats: Dict[str, Any]


# ============================================================================
# Background Tasks
# ============================================================================

news_processor = NewsProcessingRunner()


def process_news_background():
    """Background task to process news"""
    try:
        logger.info("📰 Starting background news processing...")
        result = news_processor.run()
        logger.info(
            f"✅ Background processing complete: "
            f"{result.get('processed_articles', 0)} articles processed"
        )
    except Exception as e:
        logger.error(f"❌ Background processing failed: {e}")


# ============================================================================
# API Endpoints
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize database on startup"""
    logger.info("🚀 Starting MarketSight API...")
    init_db()
    logger.info("✅ MarketSight API ready")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "name": "MarketSight API",
        "version": "1.0.0",
        "description": "Financial News Intelligence System",
        "endpoints": {
            "query": "/api/news/query",
            "process": "/api/news/process",
            "stats": "/api/stats",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "database": "connected",
        "vector_db": "connected"
    }


@app.post("/api/news/query", response_model=QueryResponse)
async def query_news(request: QueryRequest):
    """
    Query news articles with natural language
    
    Example queries:
    - "HDFC Bank news"
    - "Banking sector update"
    - "RBI policy changes"
    - "Interest rate impact"
    """
    try:
        query_runner = QueryRunner()
        result = query_runner.run(request.query, request.user_id)
        
        return QueryResponse(
            query_text=result['query_text'],
            query_type=result['query_type'],
            results_count=len(result['ranked_results']),
            execution_time_ms=result['execution_time_ms'],
            results=result['ranked_results'],
            metadata=result['response_metadata']
        )
    
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/news/process", response_model=NewsProcessingResponse)
async def process_news(background_tasks: BackgroundTasks):
    """
    Trigger news processing workflow
    Fetches from all RSS sources, deduplicates, extracts entities, and stores
    """
    try:
        # Run in background
        background_tasks.add_task(process_news_background)
        
        return NewsProcessingResponse(
            status="processing",
            total_articles=0,
            processed_articles=0,
            duplicate_articles=0,
            unique_stories=0,
            failed_articles=0
        )
    
    except Exception as e:
        logger.error(f"Processing trigger failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/news/company/{symbol}")
async def get_company_news(
    symbol: str,
    limit: int = QueryParam(10, ge=1, le=100)
):
    """
    Get news for specific stock symbol
    Automatically fetches and stores news if none exists
    
    Args:
        symbol: Stock symbol (e.g., HDFCBANK, TCS, INFY)
        limit: Number of results (1-100)
    """
    try:
        with get_db() as db:
            articles = db.query(NewsArticle).join(
                StockImpact
            ).filter(
                StockImpact.stock_symbol == symbol.upper()
            ).order_by(
                NewsArticle.published_at.desc()
            ).limit(limit).all()
            
            # If no articles found, fetch from Perplexity
            if len(articles) == 0:
                logger.info(f"🔍 No articles for {symbol}, fetching from Perplexity...")
                try:
                    from src.agents.shared.finance.perplexity_finance import PerplexityNewsFetcher
                    from src.agents.entity_extraction.agent import EntityExtractionAgent
                    from src.agents.stock_impact.agent import StockImpactAnalysisAgent
                    from src.agents.state import NewsArticleState
                    
                    # Load stock database to get company name
                    stock_db_path = Path(__file__).parent.parent.parent / "data" / "stock_database" / "stocks.json"
                    with open(stock_db_path, 'r') as f:
                        stock_db = json.load(f)
                    
                    company_name = stock_db.get(symbol.upper(), {}).get('name', symbol.upper())
                    
                    # Fetch news
                    fetcher = PerplexityNewsFetcher(requests_per_minute=20)
                    perplexity_articles = fetcher.fetch_company_news(symbol.upper(), company_name)
                    
                    if perplexity_articles:
                        # Initialize agents
                        entity_agent = EntityExtractionAgent()
                        impact_agent = StockImpactAnalysisAgent()
                        
                        # Store articles
                        for i, article_data in enumerate(perplexity_articles, 1):
                            # Create unique URL
                            unique_url = f"{article_data['source_url']}#api_{symbol}_{i}"
                            
                            # Check if exists
                            existing = db.query(NewsArticle).filter(
                                NewsArticle.source_url == unique_url
                            ).first()
                            
                            if existing:
                                articles.append(existing)
                                continue
                            
                            # Parse published_at
                            published_at = article_data.get('published_at')
                            if isinstance(published_at, str):
                                try:
                                    published_at = datetime.fromisoformat(published_at.replace('Z', '+00:00'))
                                except:
                                    published_at = datetime.now()
                            elif not published_at:
                                published_at = datetime.now()
                            
                            # Create article
                            article = NewsArticle(
                                title=article_data['title'],
                                content=article_data['content'],
                                source=article_data.get('source', 'Perplexity API'),
                                source_url=unique_url,
                                published_at=published_at,
                                author=article_data.get('author'),
                                word_count=len(article_data['content'].split()),
                                is_duplicate=False,
                                fetched_at=datetime.now()
                            )
                            
                            db.add(article)
                            db.flush()
                            
                            # Process with agents
                            article_state: NewsArticleState = {
                                'title': article.title,
                                'content': article.content,
                                'source': article.source,
                                'source_url': article.source_url,
                                'published_at': article.published_at,
                                'author': article.author,
                                'article_id': article.id,
                                'embedding_id': None,
                                'word_count': article.word_count,
                                'is_duplicate': False,
                                'canonical_story_id': None,
                                'similar_articles': [],
                                'similarity_score': None,
                                'entities': [],
                                'extraction_confidence': 0.0,
                                'stock_impacts': [],
                                'sentiment_score': None,
                                'sentiment_label': None,
                                'processing_stage': 'ingested',
                                'errors': []
                            }
                            
                            # Extract entities and impacts
                            extraction_result = entity_agent.extract_entities(article_state)
                            article_state['entities'] = extraction_result['all_entities']
                            
                            impact_result = impact_agent.analyze_impact(article_state)
                            article_state['stock_impacts'] = impact_result['all_impacts']
                            
                            # Store entities
                            for entity_data in article_state['entities']:
                                existing_entity = db.query(Entity).filter(
                                    Entity.name == entity_data['name'],
                                    Entity.entity_type == entity_data['type']
                                ).first()
                                
                                if not existing_entity:
                                    entity = Entity(
                                        name=entity_data['name'],
                                        entity_type=entity_data['type'],
                                        normalized_name=entity_data['name'].lower(),
                                        confidence=entity_data['confidence'],
                                        extra_data={
                                            'stock_symbol': entity_data.get('stock_symbol'),
                                            'sector': entity_data.get('sector'),
                                            'position': entity_data.get('position')
                                        }
                                    )
                                    db.add(entity)
                                    db.flush()
                                    entity_id = entity.id
                                else:
                                    entity_id = existing_entity.id
                                
                                entity_obj = db.query(Entity).get(entity_id)
                                if entity_obj not in article.entities:
                                    article.entities.append(entity_obj)
                            
                            # Store stock impacts
                            for impact_data in article_state['stock_impacts']:
                                impact = StockImpact(
                                    article_id=article.id,
                                    stock_symbol=impact_data['stock_symbol'],
                                    company_name=impact_data['company_name'],
                                    sector=impact_data.get('sector'),
                                    confidence=impact_data['confidence'],
                                    impact_type=impact_data['impact_type']
                                )
                                db.add(impact)
                            
                            articles.append(article)
                        
                        db.commit()
                        logger.info(f"✅ Stored {len(perplexity_articles)} articles for {symbol}")
                
                except Exception as e:
                    logger.error(f"Failed to fetch from Perplexity: {e}")
            
            # Build response
            results = []
            for article in articles[:limit]:
                results.append({
                    'id': article.id,
                    'title': article.title,
                    'source': article.source,
                    'published_at': article.published_at.isoformat(),
                    'url': article.source_url,
                    'is_duplicate': article.is_duplicate
                })
            
            return {
                'symbol': symbol.upper(),
                'count': len(results),
                'articles': results
            }
    
    except Exception as e:
        logger.error(f"Company news fetch failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/news/sector/{sector}")
async def get_sector_news(
    sector: str,
    limit: int = QueryParam(10, ge=1, le=100)
):
    """
    Get sector-wide news
    
    Args:
        sector: Sector name (e.g., Banking, IT, Pharma)
        limit: Number of results (1-100)
    """
    try:
        with get_db() as db:
            articles = db.query(NewsArticle).join(
                StockImpact
            ).filter(
                StockImpact.sector == sector
            ).order_by(
                NewsArticle.published_at.desc()
            ).limit(limit).all()
            
            results = []
            for article in articles:
                results.append({
                    'id': article.id,
                    'title': article.title,
                    'source': article.source,
                    'published_at': article.published_at.isoformat(),
                    'url': article.source_url
                })
            
            return {
                'sector': sector,
                'count': len(results),
                'articles': results
            }
    
    except Exception as e:
        logger.error(f"Sector news fetch failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/news/unique-stories")
async def get_unique_stories(
    days: int = QueryParam(7, ge=1, le=30),
    limit: int = QueryParam(20, ge=1, le=100)
):
    """
    Get deduplicated unique stories
    
    Args:
        days: Number of days to look back (1-30)
        limit: Number of results (1-100)
    """
    try:
        with get_db() as db:
            since = datetime.utcnow() - timedelta(days=days)
            
            stories = db.query(UniqueStory).filter(
                UniqueStory.first_seen_at >= since
            ).order_by(
                UniqueStory.first_seen_at.desc()
            ).limit(limit).all()
            
            results = []
            for story in stories:
                results.append({
                    'id': story.id,
                    'title': story.title,
                    'first_seen': story.first_seen_at.isoformat(),
                    'duplicate_count': story.duplicate_count,
                    'source_urls': story.source_urls
                })
            
            return {
                'period_days': days,
                'count': len(results),
                'stories': results
            }
    
    except Exception as e:
        logger.error(f"Unique stories fetch failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats", response_model=StatsResponse)
async def get_statistics():
    """Get system statistics"""
    try:
        with get_db() as db:
            total_articles = db.query(NewsArticle).count()
            unique_stories = db.query(UniqueStory).count()
            total_entities = db.query(NewsArticle).join(
                NewsArticle.entities
            ).count()
            total_impacts = db.query(StockImpact).count()
            
            duplicates = db.query(NewsArticle).filter(
                NewsArticle.is_duplicate == True
            ).count()
            
            dedup_rate = (duplicates / total_articles * 100) if total_articles > 0 else 0
            
            vector_stats = chroma_client.get_collection_stats()
            
            return StatsResponse(
                total_articles=total_articles,
                unique_stories=unique_stories,
                total_entities=total_entities,
                total_stock_impacts=total_impacts,
                deduplication_rate=f"{dedup_rate:.1f}%",
                vector_db_stats=vector_stats
            )
    
    except Exception as e:
        logger.error(f"Stats fetch failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/query-logs")
async def get_query_logs(limit: int = QueryParam(50, ge=1, le=200)):
    """Get recent query logs for analytics"""
    try:
        with get_db() as db:
            logs = db.query(QueryLog).order_by(
                QueryLog.created_at.desc()
            ).limit(limit).all()
            
            results = []
            for log in logs:
                results.append({
                    'id': log.id,
                    'query': log.query_text,
                    'type': log.query_type,
                    'results_count': log.results_count,
                    'execution_time_ms': log.execution_time_ms,
                    'created_at': log.created_at.isoformat()
                })
            
            return {
                'count': len(results),
                'logs': results
            }
    
    except Exception as e:
        logger.error(f"Query logs fetch failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=(settings.environment == "development"),
        log_level=settings.log_level.lower()
    )
