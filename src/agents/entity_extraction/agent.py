"""
Agent 3: Entity Extraction Agent
Extracts structured entities using spaCy NER and custom rules
Target: ≥90% entity extraction precision
"""

import spacy
from typing import List, Dict, Any, Optional, Set
from loguru import logger
import json
from pathlib import Path

from src.agents.state import NewsArticleState, EntityExtractionState
from src.config import settings


class EntityExtractionAgent:
    """Agent responsible for extracting entities from news articles"""
    
    def __init__(self):
        """Initialize entity extraction agent with spaCy model"""
        try:
            # Load spaCy model
            self.nlp = spacy.load(settings.spacy_model)
            logger.info(f"✅ Loaded spaCy model: {settings.spacy_model}")
        except OSError:
            logger.warning(f"⚠️  spaCy model {settings.spacy_model} not found. Using en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")
        
        # Load stock database for company matching
        self.stock_database = self._load_stock_database()
        
        # Add custom entity ruler for Indian companies
        self._add_custom_patterns()
        
        logger.info(f"🏷️  Entity Extraction Agent initialized")
    
    def _load_stock_database(self) -> Dict[str, Dict[str, Any]]:
        """Load stock database for company name matching"""
        # This will be populated from NSE/BSE data
        # For now, using a sample database
        stock_db_path = Path(__file__).parent.parent.parent / "data" / "stock_database" / "stocks.json"
        
        if stock_db_path.exists():
            with open(stock_db_path, 'r') as f:
                return json.load(f)
        
        # Sample database (will be replaced with real data)
        return {
            "HDFCBANK": {
                "name": "HDFC Bank",
                "aliases": ["HDFC Bank", "HDFC", "Housing Development Finance Corporation"],
                "sector": "Banking",
                "exchange": "NSE"
            },
            "RELIANCE": {
                "name": "Reliance Industries",
                "aliases": ["Reliance", "RIL", "Reliance Industries"],
                "sector": "Energy",
                "exchange": "NSE"
            },
            "TCS": {
                "name": "Tata Consultancy Services",
                "aliases": ["TCS", "Tata Consultancy", "Tata Consultancy Services"],
                "sector": "IT",
                "exchange": "NSE"
            },
            "INFY": {
                "name": "Infosys",
                "aliases": ["Infosys", "Infosys Limited"],
                "sector": "IT",
                "exchange": "NSE"
            },
            "ICICIBANK": {
                "name": "ICICI Bank",
                "aliases": ["ICICI Bank", "ICICI"],
                "sector": "Banking",
                "exchange": "NSE"
            }
        }
    
    def _add_custom_patterns(self):
        """Add custom entity patterns for Indian financial entities"""
        if "entity_ruler" not in self.nlp.pipe_names:
            ruler = self.nlp.add_pipe("entity_ruler", before="ner")
        else:
            ruler = self.nlp.get_pipe("entity_ruler")
        
        patterns = []
        
        # Add company patterns from stock database
        for symbol, data in self.stock_database.items():
            # Add company name
            patterns.append({"label": "COMPANY", "pattern": data['name']})
            # Add aliases if available (old format)
            if 'aliases' in data:
                for alias in data['aliases']:
                    patterns.append({"label": "COMPANY", "pattern": alias})
        
        # Add regulator patterns
        regulators = [
            "RBI", "Reserve Bank of India", "Reserve Bank",
            "SEBI", "Securities and Exchange Board of India",
            "MCA", "Ministry of Corporate Affairs",
            "IRDAI", "Insurance Regulatory and Development Authority"
        ]
        for regulator in regulators:
            patterns.append({"label": "REGULATOR", "pattern": regulator})
        
        # Add sector patterns
        sectors = [
            "Banking", "IT", "Information Technology", "Pharma", "Pharmaceutical",
            "Auto", "Automobile", "Energy", "FMCG", "Real Estate", "Infrastructure",
            "Telecom", "Financial Services", "Healthcare"
        ]
        for sector in sectors:
            patterns.append({"label": "SECTOR", "pattern": sector})
        
        # Add event patterns
        events = [
            "IPO", "dividend", "buyback", "merger", "acquisition",
            "stock split", "bonus issue", "rights issue", "delisting"
        ]
        for event in events:
            patterns.append({"label": "EVENT", "pattern": event})
        
        ruler.add_patterns(patterns)
        logger.info(f"📋 Added {len(patterns)} custom entity patterns")
    
    def extract_entities(self, article: NewsArticleState) -> EntityExtractionState:
        """
        Extract entities from article
        
        Args:
            article: Article to extract entities from
        
        Returns:
            EntityExtractionState with extracted entities
        """
        # Combine title and content (title has higher weight)
        text = f"{article['title']}\n\n{article['content']}"
        
        # Process with spaCy
        doc = self.nlp(text)
        
        # Extract entities by type
        companies = []
        sectors = []
        regulators = []
        people = []
        events = []
        
        seen_entities: Set[str] = set()
        
        for ent in doc.ents:
            # Skip duplicates
            entity_key = f"{ent.label_}:{ent.text.lower()}"
            if entity_key in seen_entities:
                continue
            seen_entities.add(entity_key)
            
            entity_data = {
                'name': ent.text,
                'type': ent.label_,
                'confidence': self._calculate_confidence(ent, text),
                'position': 'title' if ent.start_char < len(article['title']) else 'content'
            }
            
            # Categorize entities
            if ent.label_ == "COMPANY" or ent.label_ == "ORG":
                # Try to match with stock database
                matched_stock = self._match_company_to_stock(ent.text)
                if matched_stock:
                    entity_data['stock_symbol'] = matched_stock['symbol']
                    entity_data['sector'] = matched_stock['sector']
                companies.append(entity_data)
            
            elif ent.label_ == "SECTOR":
                sectors.append(entity_data)
            
            elif ent.label_ == "REGULATOR":
                regulators.append(entity_data)
            
            elif ent.label_ == "PERSON":
                people.append(entity_data)
            
            elif ent.label_ == "EVENT":
                events.append(entity_data)
        
        # Combine all entities
        all_entities = companies + sectors + regulators + people + events
        
        # Calculate overall extraction confidence
        extraction_confidence = (
            sum(e['confidence'] for e in all_entities) / len(all_entities)
            if all_entities else 0.0
        )
        
        # Create extraction state
        extraction_state: EntityExtractionState = {
            'text': text,
            'article_id': article.get('article_id', 0),
            'companies': companies,
            'sectors': sectors,
            'regulators': regulators,
            'people': people,
            'events': events,
            'all_entities': all_entities,
            'extraction_confidence': extraction_confidence,
            'errors': []
        }
        
        logger.info(
            f"🏷️  Extracted {len(all_entities)} entities: "
            f"{len(companies)} companies, {len(sectors)} sectors, "
            f"{len(regulators)} regulators, {len(people)} people, {len(events)} events"
        )
        
        return extraction_state
    
    def _calculate_confidence(self, entity, text: str) -> float:
        """
        Calculate confidence score for entity extraction
        
        Args:
            entity: spaCy entity
            text: Full text
        
        Returns:
            Confidence score (0-1)
        """
        confidence = 0.7  # Base confidence
        
        # Boost confidence if in title
        if entity.start_char < text.find('\n\n'):
            confidence += 0.2
        
        # Boost confidence for known entities
        if entity.label_ in ["COMPANY", "REGULATOR", "SECTOR"]:
            if self._is_known_entity(entity.text):
                confidence += 0.1
        
        return min(confidence, 1.0)
    
    def _is_known_entity(self, entity_text: str) -> bool:
        """Check if entity is in our known database"""
        entity_lower = entity_text.lower()
        
        # Check stock database
        for symbol, data in self.stock_database.items():
            # Check company name
            if entity_lower == data['name'].lower():
                return True
            # Check aliases if available (old format)
            if 'aliases' in data:
                if entity_lower in [alias.lower() for alias in data['aliases']]:
                    return True
        
        return False
    
    def _match_company_to_stock(self, company_name: str) -> Optional[Dict[str, Any]]:
        """
        Match company name to stock symbol
        
        Args:
            company_name: Company name from entity extraction
        
        Returns:
            Stock data dict or None
        """
        company_lower = company_name.lower()
        
        for symbol, data in self.stock_database.items():
            # Check company name
            if company_lower == data['name'].lower():
                return {
                    'symbol': symbol,
                    'name': data['name'],
                    'sector': data.get('sector', 'Unknown'),
                    'exchange': data.get('exchange', 'NSE')
                }
            # Check aliases if available (old format)
            if 'aliases' in data:
                for alias in data['aliases']:
                    if company_lower == alias.lower():
                        return {
                            'symbol': symbol,
                            'name': data['name'],
                            'sector': data.get('sector', 'Unknown'),
                            'exchange': data.get('exchange', 'NSE')
                        }
        
        return None


# LangGraph node function
def extract_entities_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node for entity extraction
    
    Args:
        state: Current workflow state with articles
    
    Returns:
        Updated state with extracted entities
    """
    agent = EntityExtractionAgent()
    
    articles = state.get('articles', [])
    
    for article in articles:
        # Skip duplicates
        if article['is_duplicate']:
            continue
        
        try:
            # Extract entities
            extraction_result = agent.extract_entities(article)
            
            # Update article state
            article['entities'] = extraction_result['all_entities']
            article['extraction_confidence'] = extraction_result['extraction_confidence']
            article['processing_stage'] = 'entities_extracted'
        
        except Exception as e:
            logger.error(f"Entity extraction failed for article: {e}")
            article['errors'].append(f"Entity extraction error: {str(e)}")
    
    logger.info(f"✅ Entity extraction complete")
    
    return state


if __name__ == "__main__":
    # Test the agent
    agent = EntityExtractionAgent()
    
    # Test article
    test_article: NewsArticleState = {
        'title': "HDFC Bank announces 15% dividend, board approves stock buyback",
        'content': "HDFC Bank, one of India's largest private sector banks, announced a 15% dividend for shareholders. The board also approved a stock buyback program worth Rs 5,000 crore. RBI has been monitoring the banking sector closely.",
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
        'entities': [],
        'extraction_confidence': 0.0,
        'stock_impacts': [],
        'sentiment_score': None,
        'sentiment_label': None,
        'processing_stage': 'ingested',
        'errors': []
    }
    
    result = agent.extract_entities(test_article)
    
    print("\n🏷️  Extracted Entities:")
    print(f"   Companies: {len(result['companies'])}")
    for company in result['companies']:
        print(f"      - {company['name']} (confidence: {company['confidence']:.2f})")
    print(f"   Regulators: {len(result['regulators'])}")
    for reg in result['regulators']:
        print(f"      - {reg['name']}")
    print(f"   Events: {len(result['events'])}")
    for event in result['events']:
        print(f"      - {event['name']}")
