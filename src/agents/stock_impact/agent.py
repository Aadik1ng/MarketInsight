"""
Agent 4: Stock Impact Analysis Agent
Maps news to impacted stocks with confidence scores
Handles direct mentions, sector impacts, and regulatory impacts
"""

from typing import List, Dict, Any, Optional
from loguru import logger
import json
from pathlib import Path

from src.agents.state import NewsArticleState, StockImpactState
from src.config import settings


class StockImpactAnalysisAgent:
    """Agent responsible for analyzing stock impacts from news"""
    
    def __init__(self):
        """Initialize stock impact analysis agent"""
        self.stock_database = self._load_stock_database()
        self.sector_mappings = self._load_sector_mappings()
        logger.info(f"📊 Stock Impact Analysis Agent initialized")
    
    def _load_stock_database(self) -> Dict[str, Dict[str, Any]]:
        """Load stock database"""
        # Same as entity extraction agent
        stock_db_path = Path(__file__).parent.parent.parent / "data" / "stock_database" / "stocks.json"
        
        if stock_db_path.exists():
            with open(stock_db_path, 'r') as f:
                return json.load(f)
        
        # Sample database
        return {
            "HDFCBANK": {
                "name": "HDFC Bank",
                "sector": "Banking",
                "exchange": "NSE"
            },
            "ICICIBANK": {
                "name": "ICICI Bank",
                "sector": "Banking",
                "exchange": "NSE"
            },
            "SBIN": {
                "name": "State Bank of India",
                "sector": "Banking",
                "exchange": "NSE"
            },
            "RELIANCE": {
                "name": "Reliance Industries",
                "sector": "Energy",
                "exchange": "NSE"
            },
            "TCS": {
                "name": "Tata Consultancy Services",
                "sector": "IT",
                "exchange": "NSE"
            },
            "INFY": {
                "name": "Infosys",
                "sector": "IT",
                "exchange": "NSE"
            },
            "WIPRO": {
                "name": "Wipro",
                "sector": "IT",
                "exchange": "NSE"
            },
            "SUNPHARMA": {
                "name": "Sun Pharma",
                "sector": "Pharma",
                "exchange": "NSE"
            },
            "DRREDDY": {
                "name": "Dr Reddy's Laboratories",
                "sector": "Pharma",
                "exchange": "NSE"
            }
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
    
    def analyze_impact(self, article: NewsArticleState) -> StockImpactState:
        """
        Analyze stock impacts from article
        
        Args:
            article: Article with extracted entities
        
        Returns:
            StockImpactState with impact analysis
        """
        direct_impacts = []
        sector_impacts = []
        regulatory_impacts = []
        supply_chain_impacts = []
        
        entities = article.get('entities', [])
        
        # 1. Direct company mentions
        company_entities = [e for e in entities if e['type'] in ['COMPANY', 'ORG']]
        for company in company_entities:
            if 'stock_symbol' in company:
                impact = {
                    'stock_symbol': company['stock_symbol'],
                    'company_name': company['name'],
                    'sector': company.get('sector', 'Unknown'),
                    'confidence': settings.direct_mention_confidence,
                    'impact_type': 'direct',
                    'reasoning': f"Direct mention in article {company['position']}"
                }
                direct_impacts.append(impact)
        
        # 2. Sector-wide impacts
        sector_entities = [e for e in entities if e['type'] == 'SECTOR']
        for sector_entity in sector_entities:
            sector_name = sector_entity['name']
            
            # Find all stocks in this sector
            stocks_in_sector = self.sector_mappings.get(sector_name, [])
            
            for symbol in stocks_in_sector:
                stock_data = self.stock_database[symbol]
                
                # Skip if already in direct impacts
                if any(imp['stock_symbol'] == symbol for imp in direct_impacts):
                    continue
                
                impact = {
                    'stock_symbol': symbol,
                    'company_name': stock_data['name'],
                    'sector': sector_name,
                    'confidence': settings.sector_impact_confidence,
                    'impact_type': 'sector',
                    'reasoning': f"Sector-wide news affecting {sector_name}"
                }
                sector_impacts.append(impact)
        
        # 3. Regulatory impacts
        regulator_entities = [e for e in entities if e['type'] == 'REGULATOR']
        for regulator in regulator_entities:
            affected_sectors = self._get_regulated_sectors(regulator['name'])
            
            for sector in affected_sectors:
                stocks_in_sector = self.sector_mappings.get(sector, [])
                
                for symbol in stocks_in_sector:
                    stock_data = self.stock_database[symbol]
                    
                    # Skip if already in direct or sector impacts
                    if any(imp['stock_symbol'] == symbol for imp in direct_impacts + sector_impacts):
                        continue
                    
                    impact = {
                        'stock_symbol': symbol,
                        'company_name': stock_data['name'],
                        'sector': sector,
                        'confidence': settings.regulatory_impact_confidence,
                        'impact_type': 'regulatory',
                        'reasoning': f"Regulatory news from {regulator['name']} affecting {sector}"
                    }
                    regulatory_impacts.append(impact)
        
        # 4. Supply chain impacts (bonus feature - simplified)
        if settings.enable_supply_chain_analysis:
            supply_chain_impacts = self._analyze_supply_chain_impacts(
                article, direct_impacts
            )
        
        # Combine all impacts
        all_impacts = direct_impacts + sector_impacts + regulatory_impacts + supply_chain_impacts
        
        # Create impact state
        impact_state: StockImpactState = {
            'article_id': article.get('article_id', 0),
            'title': article['title'],
            'content': article['content'],
            'entities': entities,
            'direct_impacts': direct_impacts,
            'sector_impacts': sector_impacts,
            'regulatory_impacts': regulatory_impacts,
            'supply_chain_impacts': supply_chain_impacts,
            'all_impacts': all_impacts,
            'errors': []
        }
        
        logger.info(
            f"📊 Impact analysis: {len(direct_impacts)} direct, "
            f"{len(sector_impacts)} sector, {len(regulatory_impacts)} regulatory"
        )
        
        return impact_state
    
    def _get_regulated_sectors(self, regulator_name: str) -> List[str]:
        """
        Get sectors regulated by a specific regulator
        
        Args:
            regulator_name: Name of regulator
        
        Returns:
            List of affected sectors
        """
        regulator_map = {
            'RBI': ['Banking', 'Financial Services'],
            'Reserve Bank of India': ['Banking', 'Financial Services'],
            'Reserve Bank': ['Banking', 'Financial Services'],
            'SEBI': ['Banking', 'Financial Services', 'IT', 'Pharma', 'Energy', 'Auto'],
            'Securities and Exchange Board of India': ['Banking', 'Financial Services', 'IT', 'Pharma', 'Energy', 'Auto'],
            'IRDAI': ['Financial Services'],
            'MCA': ['Banking', 'Financial Services', 'IT', 'Pharma', 'Energy', 'Auto']
        }
        
        return regulator_map.get(regulator_name, [])
    
    def _analyze_supply_chain_impacts(
        self,
        article: NewsArticleState,
        direct_impacts: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Analyze supply chain impacts (bonus feature)
        
        Args:
            article: Article being analyzed
            direct_impacts: Direct company impacts
        
        Returns:
            List of supply chain impacts
        """
        # Simplified supply chain mapping
        supply_chain_map = {
            'Energy': ['Auto'],  # Oil price affects auto
            'Auto': ['Steel'],   # Auto demand affects steel
            'IT': ['Telecom']    # IT services affect telecom
        }
        
        impacts = []
        
        for direct_impact in direct_impacts:
            sector = direct_impact['sector']
            
            # Find downstream sectors
            affected_sectors = supply_chain_map.get(sector, [])
            
            for affected_sector in affected_sectors:
                stocks_in_sector = self.sector_mappings.get(affected_sector, [])
                
                for symbol in stocks_in_sector:
                    stock_data = self.stock_database[symbol]
                    
                    impact = {
                        'stock_symbol': symbol,
                        'company_name': stock_data['name'],
                        'sector': affected_sector,
                        'confidence': 0.4,  # Lower confidence for supply chain
                        'impact_type': 'supply_chain',
                        'reasoning': f"Supply chain impact from {sector} to {affected_sector}"
                    }
                    impacts.append(impact)
        
        return impacts


# LangGraph node function
def analyze_stock_impact_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node for stock impact analysis
    
    Args:
        state: Current workflow state with articles and entities
    
    Returns:
        Updated state with stock impacts
    """
    agent = StockImpactAnalysisAgent()
    
    articles = state.get('articles', [])
    
    for article in articles:
        # Skip duplicates
        if article['is_duplicate']:
            continue
        
        try:
            # Analyze impacts
            impact_result = agent.analyze_impact(article)
            
            # Update article state
            article['stock_impacts'] = impact_result['all_impacts']
            article['processing_stage'] = 'impact_analyzed'
        
        except Exception as e:
            logger.error(f"Impact analysis failed for article: {e}")
            article['errors'].append(f"Impact analysis error: {str(e)}")
    
    logger.info(f"✅ Stock impact analysis complete")
    
    return state


if __name__ == "__main__":
    # Test the agent
    agent = StockImpactAnalysisAgent()
    
    # Test article with entities
    test_article: NewsArticleState = {
        'title': "RBI raises repo rate by 25bps to 6.75%, citing inflation concerns",
        'content': "The Reserve Bank of India increased the repo rate by 25 basis points to combat rising inflation. This move will impact the banking sector significantly.",
        'source': "Test",
        'source_url': "http://test.com",
        'published_at': None,
        'author': None,
        'article_id': 1,
        'embedding_id': None,
        'word_count': 50,
        'is_duplicate': False,
        'canonical_story_id': None,
        'similar_articles': [],
        'similarity_score': None,
        'entities': [
            {'name': 'RBI', 'type': 'REGULATOR', 'confidence': 0.9, 'position': 'title'},
            {'name': 'Banking', 'type': 'SECTOR', 'confidence': 0.8, 'position': 'content'}
        ],
        'extraction_confidence': 0.85,
        'stock_impacts': [],
        'sentiment_score': None,
        'sentiment_label': None,
        'processing_stage': 'entities_extracted',
        'errors': []
    }
    
    result = agent.analyze_impact(test_article)
    
    print("\n📊 Stock Impact Analysis:")
    print(f"   Direct impacts: {len(result['direct_impacts'])}")
    print(f"   Sector impacts: {len(result['sector_impacts'])}")
    for impact in result['sector_impacts'][:3]:
        print(f"      - {impact['stock_symbol']} ({impact['company_name']}) - {impact['confidence']:.2f}")
    print(f"   Regulatory impacts: {len(result['regulatory_impacts'])}")
    for impact in result['regulatory_impacts'][:3]:
        print(f"      - {impact['stock_symbol']} ({impact['company_name']}) - {impact['confidence']:.2f}")
