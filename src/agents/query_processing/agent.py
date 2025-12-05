"""
Agent 6: Query Processing Agent
Handles context-aware natural language queries with intelligent expansion
"""

from typing import List, Dict, Any, Optional
from loguru import logger
import time
import json
from pathlib import Path

from src.agents.state import QueryState
from src.agents.entity_extraction.agent import EntityExtractionAgent
from src.agents.shared.vector_store.chroma_client import chroma_client
from src.database import get_db
from src.database.models import NewsArticle, StockImpact, Entity, StockMetadata, QueryLog
from src.config import settings

# Import finance module for stock data
try:
    from src.agents.shared.finance.perplexity_finance import fetch_stock_data
    FINANCE_API_AVAILABLE = True
except ImportError:
    FINANCE_API_AVAILABLE = False
    logger.warning("Finance API not available - install perplexity module")


class QueryProcessingAgent:
    """Agent responsible for processing natural language queries"""
    
    def __init__(self):
        """Initialize query processing agent"""
        self.entity_extractor = EntityExtractionAgent()
        self.stock_database = self._load_stock_database()
        self.sector_mappings = self._load_sector_mappings()
        self.enable_stock_data = FINANCE_API_AVAILABLE
        logger.info(f"🔍 Query Processing Agent initialized (Stock Data: {self.enable_stock_data})")
    
    def _load_stock_database(self) -> Dict[str, Dict[str, Any]]:
        """Load stock database"""
        stock_db_path = Path(__file__).parent.parent.parent / "data" / "stock_database" / "stocks.json"
        
        if stock_db_path.exists():
            with open(stock_db_path, 'r') as f:
                return json.load(f)
        
        # Sample database
        return {
            "HDFCBANK": {"name": "HDFC Bank", "sector": "Banking"},
            "ICICIBANK": {"name": "ICICI Bank", "sector": "Banking"},
            "SBIN": {"name": "State Bank of India", "sector": "Banking"},
            "TCS": {"name": "Tata Consultancy Services", "sector": "IT"},
            "INFY": {"name": "Infosys", "sector": "IT"},
            "WIPRO": {"name": "Wipro", "sector": "IT"}
        }
    
    def _load_sector_mappings(self) -> Dict[str, List[str]]:
        """Load sector to stocks mappings"""
        sector_map = {}
        for symbol, data in self.stock_database.items():
            sector = data['sector']
            if sector not in sector_map:
                sector_map[sector] = []
            sector_map[sector].append(symbol)
        return sector_map
    
    def process_query(self, query_text: str, user_id: Optional[str] = None) -> QueryState:
        """
        Process natural language query
        
        Args:
            query_text: User's query
            user_id: Optional user ID for logging
        
        Returns:
            QueryState with results
        """
        start_time = time.time()
        
        # Step 1: Parse query and extract entities
        query_type, extracted_entities = self._parse_query(query_text)
        
        # Step 2: Expand context based on query type
        expanded_context = self._expand_context(query_type, extracted_entities, query_text)
        
        # Step 3: Retrieve relevant articles
        retrieved_articles = self._retrieve_articles(
            query_text,
            query_type,
            extracted_entities,
            expanded_context
        )
        
        # Step 3.5: Fallback to Perplexity if no results (for company queries only)
        if len(retrieved_articles) == 0 and query_type in ['company', 'stock_symbol']:
            logger.info(f"🔍 No results found, fetching fresh news from Perplexity...")
            fresh_articles = self._fetch_fresh_news(extracted_entities, expanded_context)
            if fresh_articles:
                retrieved_articles.extend(fresh_articles)
                logger.info(f"✅ Added {len(fresh_articles)} fresh articles from Perplexity")
        
        # Step 4: Rank results
        ranked_results = self._rank_results(retrieved_articles, query_text, extracted_entities)
        
        # Step 5: Generate response
        response_text, response_metadata = self._generate_response(
            ranked_results,
            query_type,
            extracted_entities
        )
        
        execution_time = (time.time() - start_time) * 1000
        
        # Create query state
        query_state: QueryState = {
            'query_text': query_text,
            'user_id': user_id,
            'query_type': query_type,
            'extracted_entities': extracted_entities,
            'expanded_keywords': expanded_context.get('keywords', []),
            'related_companies': expanded_context.get('companies', []),
            'related_sectors': expanded_context.get('sectors', []),
            'related_stocks': expanded_context.get('stocks', []),
            'retrieved_articles': retrieved_articles,
            'relevance_scores': [a.get('relevance', 0) for a in ranked_results],
            'ranked_results': ranked_results,
            'response_text': response_text,
            'response_metadata': response_metadata,
            'execution_time_ms': execution_time,
            'errors': []
        }
        
        # Log query
        self._log_query(query_state)
        
        logger.info(
            f"🔍 Query processed in {execution_time:.0f}ms: "
            f"{len(ranked_results)} results for '{query_text[:50]}...'"
        )
        
        return query_state
    
    def _parse_query(self, query_text: str) -> tuple[str, List[Dict[str, Any]]]:
        """
        Parse query and extract entities
        
        Returns:
            (query_type, extracted_entities)
        """
        # Extract entities from query using NER
        from src.agents.state import NewsArticleState
        
        # Create temporary article state for entity extraction
        temp_article: NewsArticleState = {
            'title': query_text,
            'content': '',
            'source': 'query',
            'source_url': '',
            'published_at': None,
            'author': None,
            'article_id': 0,
            'embedding_id': None,
            'word_count': len(query_text.split()),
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
        
        extraction_result = self.entity_extractor.extract_entities(temp_article)
        entities = extraction_result['all_entities']
        
        # Determine query type
        query_type = self._determine_query_type(query_text, entities)
        
        return query_type, entities
    
    def _determine_query_type(self, query_text: str, entities: List[Dict[str, Any]]) -> str:
        """
        Determine query type
        
        Returns:
            Query type: company, sector, regulator, stock_symbol, or thematic
        """
        query_lower = query_text.lower()
        
        # Check for stock symbols (exact or partial match)
        for symbol, data in self.stock_database.items():
            # Exact symbol match
            if symbol.lower() in query_lower.split():
                return 'stock_symbol'
            # Partial symbol match (e.g. "HDFC" matches "HDFCBANK")
            if len(query_lower) > 2 and query_lower in symbol.lower():
                return 'stock_symbol'
            # Company name match
            if data['name'].lower() in query_lower:
                return 'company'
        
        # Check entities
        for entity in entities:
            if entity['type'] in ['COMPANY', 'ORG']:
                return 'company'
            elif entity['type'] == 'SECTOR':
                return 'sector'
            elif entity['type'] == 'REGULATOR':
                return 'regulator'
        
        # Default to thematic
        return 'thematic'
    
    def _expand_context(
        self,
        query_type: str,
        entities: List[Dict[str, Any]],
        query_text: str
    ) -> Dict[str, List[str]]:
        """
        Expand query context based on type
        
        Returns:
            Dict with expanded keywords, companies, sectors, stocks
        """
        context = {
            'keywords': [query_text],
            'companies': [],
            'sectors': [],
            'stocks': []
        }
        
        query_lower = query_text.lower()
        
        # Helper to find stocks matching query
        matching_stocks = []
        for symbol, data in self.stock_database.items():
            # Check symbol prefix/containment
            if len(query_lower) > 2 and (query_lower in symbol.lower() or symbol.lower() in query_lower):
                matching_stocks.append(symbol)
            # Check company name
            elif data['name'].lower() in query_lower:
                matching_stocks.append(symbol)
        
        if query_type in ['company', 'stock_symbol']:
            # Add matched stocks
            context['stocks'].extend(matching_stocks)
            
            # Add info for matched stocks
            for symbol in matching_stocks:
                data = self.stock_database[symbol]
                if data['name'] not in context['companies']:
                    context['companies'].append(data['name'])
                if data['sector'] not in context['sectors']:
                    context['sectors'].append(data['sector'])
            
            # Add from entities
            for entity in entities:
                if entity['type'] in ['COMPANY', 'ORG']:
                    context['companies'].append(entity['name'])
                    if 'stock_symbol' in entity:
                        context['stocks'].append(entity['stock_symbol'])
                        # Add sector
                        sector = entity.get('sector')
                        if sector:
                            context['sectors'].append(sector)
        
        elif query_type == 'sector':
            # Add all companies in sector
            for entity in entities:
                if entity['type'] == 'SECTOR':
                    sector_name = entity['name']
                    context['sectors'].append(sector_name)
                    # Add all stocks in sector
                    stocks_in_sector = self.sector_mappings.get(sector_name, [])
                    context['stocks'].extend(stocks_in_sector)
                    # Add company names
                    for symbol in stocks_in_sector:
                        context['companies'].append(self.stock_database[symbol]['name'])
        
        elif query_type == 'regulator':
            # Add regulated sectors and companies
            for entity in entities:
                if entity['type'] == 'REGULATOR':
                    # Get affected sectors
                    affected_sectors = self._get_regulated_sectors(entity['name'])
                    context['sectors'].extend(affected_sectors)
                    # Add stocks from affected sectors
                    for sector in affected_sectors:
                        stocks = self.sector_mappings.get(sector, [])
                        context['stocks'].extend(stocks)
        
        # Deduplicate
        context['stocks'] = list(set(context['stocks']))
        context['companies'] = list(set(context['companies']))
        context['sectors'] = list(set(context['sectors']))
        
        return context
    
    def _get_regulated_sectors(self, regulator_name: str) -> List[str]:
        """Get sectors regulated by regulator"""
        regulator_map = {
            'RBI': ['Banking', 'Financial Services'],
            'Reserve Bank of India': ['Banking', 'Financial Services'],
            'SEBI': ['Banking', 'Financial Services', 'IT', 'Pharma', 'Energy'],
        }
        return regulator_map.get(regulator_name, [])
    
    def _retrieve_articles(
        self,
        query_text: str,
        query_type: str,
        entities: List[Dict[str, Any]],
        expanded_context: Dict[str, List[str]]
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant articles using multiple strategies
        
        Returns:
            List of articles with relevance scores
        """
        articles = []
        
        # Strategy 1: Semantic search
        semantic_results = chroma_client.search_news(
            query=query_text,
            top_k=settings.semantic_search_top_k
        )
        
        for result in semantic_results:
            articles.append({
                'article_id': result['article_id'],
                'title': result['title'],
                'relevance': result['relevance'],
                'source': 'semantic_search',
                'metadata': result['metadata']
            })
        
        # Strategy 2: Database query for specific entities
        if expanded_context['stocks']:
            with get_db() as db:
                stock_articles = db.query(NewsArticle).join(
                    StockImpact
                ).filter(
                    StockImpact.stock_symbol.in_(expanded_context['stocks'])
                ).limit(20).all()
                
                for article in stock_articles:
                    # Check if already in results
                    existing_idx = next((i for i, a in enumerate(articles) if a['article_id'] == article.id), -1)
                    
                    if existing_idx == -1:
                        articles.append({
                            'article_id': article.id,
                            'title': article.title,
                            'relevance': 0.85,  # High relevance for direct stock match
                            'source': 'stock_impact',
                            'metadata': {
                                'source': article.source,
                                'published_at': str(article.published_at)
                            }
                        })
                    else:
                        # Boost existing result
                        articles[existing_idx]['relevance'] = max(articles[existing_idx]['relevance'], 0.85)
                        articles[existing_idx]['source'] = 'stock_impact_boosted'
        
        return articles
    
    def _rank_results(
        self,
        articles: List[Dict[str, Any]],
        query_text: str,
        entities: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Rank and re-score results
        
        Returns:
            Ranked list of articles
        """
        # Boost scores based on multiple factors
        for article in articles:
            boost = 0.0
            
            # Boost if title contains query keywords
            query_words = query_text.lower().split()
            title_lower = article['title'].lower()
            matching_words = sum(1 for word in query_words if word in title_lower)
            boost += matching_words * 0.1
            
            # Boost if from stock impact database
            if 'stock_impact' in article['source']:
                boost += 0.1
            
            # Apply boost
            article['relevance'] = min(article['relevance'] + boost, 1.0)
        
        # Filter out low relevance results
        # Only filter if we have enough results, otherwise keep top few
        high_relevance = [a for a in articles if a['relevance'] > 0.0]
        
        if high_relevance:
            articles = high_relevance
        else:
            # If all scores are low/negative, keep top 3 best ones anyway
            articles = sorted(articles, key=lambda x: x['relevance'], reverse=True)[:3]
        
        # Sort by relevance
        ranked = sorted(articles, key=lambda x: x['relevance'], reverse=True)
        
        # Limit to max results
        return ranked[:settings.max_query_results]
    
    def _generate_response(
        self,
        results: List[Dict[str, Any]],
        query_type: str,
        entities: List[Dict[str, Any]]
    ) -> tuple[str, Dict[str, Any]]:
        """
        Generate response text and metadata
        
        Returns:
            (response_text, response_metadata)
        """
        response_parts = []
        
        # Add stock data if available and query is company/stock-specific
        stock_data_text = None
        if self.enable_stock_data and query_type in ['company', 'stock_symbol']:
            stock_data_text = self._fetch_stock_data_for_query(entities)
            if stock_data_text:
                response_parts.append("## 📊 Stock Data\n")
                response_parts.append(stock_data_text)
                response_parts.append("\n---\n")
        
        # Add news articles
        if not results:
            response_parts.append("## 📰 News Articles\n")
            response_parts.append("No relevant news articles found for your query.")
        else:
            response_parts.append(f"## 📰 News Articles ({len(results)} found)\n")
            
            for i, article in enumerate(results[:5], 1):
                response_parts.append(
                    f"{i}. **{article['title']}** (relevance: {article['relevance']:.2%})"
                )
            
            if len(results) > 5:
                response_parts.append(f"\n... and {len(results) - 5} more articles")
        
        response_text = "\n".join(response_parts)
        
        metadata = {
            'result_count': len(results),
            'query_type': query_type,
            'entities_found': len(entities),
            'top_relevance': results[0]['relevance'] if results else 0,
            'stock_data_included': stock_data_text is not None
        }
        
        return response_text, metadata
    
    def _fetch_stock_data_for_query(self, entities: List[Dict[str, Any]]) -> Optional[str]:
        """
        Fetch stock data for entities in query
        
        Returns:
            Formatted stock data or None
        """
        if not self.enable_stock_data:
            return None
        
        # Find stock symbols from entities
        stock_symbols = []
        for entity in entities:
            if entity.get('stock_symbol'):
                stock_symbols.append(entity['stock_symbol'])
            elif entity['type'] in ['COMPANY', 'ORG']:
                # Try to find symbol from stock database
                company_name = entity['name'].lower()
                for symbol, data in self.stock_database.items():
                    if data['name'].lower() == company_name:
                        stock_symbols.append(symbol)
                        break
        
        if not stock_symbols:
            return None
        
        # Fetch data for first symbol (primary company)
        try:
            stock_data = fetch_stock_data(stock_symbols[0])
            return stock_data
        except Exception as e:
            logger.error(f"Failed to fetch stock data: {e}")
            return None
    
    def _fetch_fresh_news(
        self,
        entities: List[Dict[str, Any]],
        expanded_context: Dict[str, List[str]]
    ) -> List[Dict[str, Any]]:
        """
        Fetch fresh news from Perplexity and store in database
        
        Args:
            entities: Extracted entities from query
            expanded_context: Expanded context with stocks
        
        Returns:
            List of articles in standard format
        """
        if not self.enable_stock_data:
            return []
        
        # Get stock symbols
        stock_symbols = expanded_context.get('stocks', [])
        if not stock_symbols:
            return []
        
        # Fetch news for first symbol only (to avoid rate limits)
        symbol = stock_symbols[0]
        company_name = self.stock_database.get(symbol, {}).get('name', symbol)
        
        try:
            from src.agents.shared.finance.perplexity_finance import PerplexityNewsFetcher
            from src.database import get_db
            from src.database.models import NewsArticle, Entity, StockImpact
            from src.agents.entity_extraction.agent import EntityExtractionAgent
            from src.agents.stock_impact.agent import StockImpactAnalysisAgent
            from src.agents.state import NewsArticleState
            from datetime import datetime
            
            logger.info(f"🔍 Fetching and storing fresh news for {symbol}...")
            
            fetcher = PerplexityNewsFetcher(requests_per_minute=20)
            perplexity_articles = fetcher.fetch_company_news(symbol, company_name)
            
            if not perplexity_articles:
                return []
            
            # Initialize agents for processing
            entity_agent = EntityExtractionAgent()
            impact_agent = StockImpactAnalysisAgent()
            
            # Store articles in database
            stored_articles = []
            
            with get_db() as db:
                for i, article_data in enumerate(perplexity_articles, 1):
                    try:
                        # Create unique URL
                        unique_url = f"{article_data['source_url']}#fresh_{symbol}_{i}"
                        
                        # Check if already exists
                        existing = db.query(NewsArticle).filter(
                            NewsArticle.source_url == unique_url
                        ).first()
                        
                        if existing:
                            # Use existing article
                            stored_articles.append({
                                'article_id': existing.id,
                                'title': existing.title,
                                'relevance': 0.95,
                                'source': existing.source,
                                'metadata': {
                                    'published_at': str(existing.published_at),
                                    'content': existing.content,
                                    'word_count': existing.word_count
                                }
                            })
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
                            source=article_data.get('source', 'Perplexity Fresh'),
                            source_url=unique_url,
                            published_at=published_at,
                            author=article_data.get('author'),
                            word_count=len(article_data['content'].split()),
                            is_duplicate=False,
                            fetched_at=datetime.now()
                        )
                        
                        db.add(article)
                        db.flush()
                        
                        # Create article state for processing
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
                        
                        # Extract entities
                        extraction_result = entity_agent.extract_entities(article_state)
                        article_state['entities'] = extraction_result['all_entities']
                        
                        # Analyze stock impacts
                        impact_result = impact_agent.analyze_impact(article_state)
                        article_state['stock_impacts'] = impact_result['all_impacts']
                        
                        # Store entities and impacts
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
                            
                            # Link article to entity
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
                        
                        # Index in ChromaDB
                        try:
                            embedding_id = chroma_client.add_article(
                                article_id=article.id,
                                title=article.title,
                                content=article.content,
                                metadata={
                                    'source': article.source,
                                    'published_at': article.published_at.isoformat(),
                                    'word_count': article.word_count
                                }
                            )
                            article.embedding_id = embedding_id
                        except Exception as e:
                            logger.warning(f"Failed to index in ChromaDB: {e}")
                        
                        # Add to results
                        stored_articles.append({
                            'article_id': article.id,
                            'title': article.title,
                            'relevance': 0.95,
                            'source': article.source,
                            'metadata': {
                                'published_at': str(article.published_at),
                                'content': article.content,
                                'word_count': article.word_count
                            }
                        })
                    
                    except Exception as e:
                        logger.error(f"Failed to store article: {e}")
                
                # Commit all changes
                db.commit()
            
            logger.info(f"✅ Stored {len(stored_articles)} fresh articles for {symbol}")
            return stored_articles
        
        except Exception as e:
            logger.error(f"Failed to fetch and store fresh news: {e}")
            return []
    
    def _log_query(self, query_state: QueryState):
        """Log query to database"""
        try:
            with get_db() as db:
                query_log = QueryLog(
                    query_text=query_state['query_text'],
                    query_type=query_state['query_type'],
                    extracted_entities=[e['name'] for e in query_state['extracted_entities']],
                    results_count=len(query_state['ranked_results']),
                    execution_time_ms=query_state['execution_time_ms']
                )
                db.add(query_log)
        except Exception as e:
            logger.error(f"Failed to log query: {e}")


# LangGraph node function
def process_query_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node for query processing
    
    Args:
        state: Query state
    
    Returns:
        Updated state with results
    """
    agent = QueryProcessingAgent()
    
    query_text = state.get('query_text', '')
    user_id = state.get('user_id')
    
    # Process query
    result = agent.process_query(query_text, user_id)
    
    # Update state
    state.update(result)
    
    logger.info(f"✅ Query processing complete")
    
    return state


if __name__ == "__main__":
    # Test the agent
    agent = QueryProcessingAgent()
    
    # Test queries
    test_queries = [
        "HDFC Bank news",
        "Banking sector update",
        "RBI policy changes",
        "Interest rate impact"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        
        result = agent.process_query(query)
        
        print(f"Query Type: {result['query_type']}")
        print(f"Entities: {[e['name'] for e in result['extracted_entities']]}")
        print(f"Results: {len(result['ranked_results'])}")
        print(f"Execution Time: {result['execution_time_ms']:.0f}ms")
        print(f"\nResponse:\n{result['response_text']}")
