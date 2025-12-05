#!/usr/bin/env python3
"""
MarketSight CLI
Command-line interface for financial news intelligence system
"""

import click
from loguru import logger
import sys

from src.config import settings
from src.database import init_db, drop_db
from src.workflows import process_news, query_news


@click.group()
def cli():
    """MarketSight - Financial News Intelligence System"""
    pass


@cli.command()
def init():
    """Initialize database and create tables"""
    click.echo("🔧 Initializing MarketSight database...")
    try:
        init_db()
        click.echo("✅ Database initialized successfully")
    except Exception as e:
        click.echo(f"❌ Initialization failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option('--yes', is_flag=True, help='Skip confirmation')
def reset(yes):
    """Reset database (WARNING: Deletes all data)"""
    if not yes:
        click.confirm('⚠️  This will delete ALL data. Continue?', abort=True)
    
    click.echo("🗑️  Resetting database...")
    try:
        drop_db()
        init_db()
        click.echo("✅ Database reset successfully")
    except Exception as e:
        click.echo(f"❌ Reset failed: {e}", err=True)
        sys.exit(1)


@cli.command()
def process():
    """Process news from all RSS sources"""
    click.echo("📰 Starting news processing workflow...")
    try:
        result = process_news()
        
        click.echo("\n📊 Processing Results:")
        click.echo(f"   Total Articles: {result.get('total_articles', 0)}")
        click.echo(f"   Processed: {result.get('processed_articles', 0)}")
        click.echo(f"   Duplicates: {result.get('duplicate_articles', 0)}")
        click.echo(f"   Unique Stories: {result.get('unique_stories', 0)}")
        click.echo(f"   Failed: {result.get('failed_articles', 0)}")
        click.echo("\n✅ Processing complete")
    
    except Exception as e:
        click.echo(f"❌ Processing failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('query_text')
def query(query_text):
    """
    Query news with natural language
    
    Examples:
        marketsight query "HDFC Bank news"
        marketsight query "Banking sector update"
        marketsight query "RBI policy changes"
    """
    click.echo(f"🔍 Querying: '{query_text}'")
    try:
        result = query_news(query_text)
        
        click.echo(f"\n📊 Query Results:")
        click.echo(f"   Query Type: {result.get('query_type', 'unknown')}")
        click.echo(f"   Results: {len(result.get('ranked_results', []))}")
        click.echo(f"   Execution Time: {result.get('execution_time_ms', 0):.0f}ms")
        
        click.echo(f"\n{result.get('response_text', '')}")
        
        # Show top results
        results = result.get('ranked_results', [])
        if results:
            click.echo("\n📰 Top Articles:")
            for i, article in enumerate(results[:5], 1):
                click.echo(f"\n{i}. {article['title']}")
                click.echo(f"   Relevance: {article['relevance']:.2%}")
                click.echo(f"   Source: {article['metadata'].get('source', 'Unknown')}")
    
    except Exception as e:
        click.echo(f"❌ Query failed: {e}", err=True)
        sys.exit(1)


@cli.command()
def serve():
    """Start FastAPI server"""
    click.echo(f"🚀 Starting MarketSight API server...")
    click.echo(f"   Host: {settings.api_host}")
    click.echo(f"   Port: {settings.api_port}")
    click.echo(f"   Environment: {settings.environment}")
    click.echo(f"   Docs: http://{settings.api_host}:{settings.api_port}/docs")
    click.echo("")
    
    import uvicorn
    
    # Use import string for reload mode, app object otherwise
    if settings.environment == "development":
        uvicorn.run(
            "src.api.main:app",  # Import string for reload
            host=settings.api_host,
            port=settings.api_port,
            reload=True,
            log_level=settings.log_level.lower()
        )
    else:
        from src.api.main import app
        uvicorn.run(
            app,
            host=settings.api_host,
            port=settings.api_port,
            reload=False,
            log_level=settings.log_level.lower()
        )


@cli.command()
def stats():
    """Show system statistics"""
    from src.database import get_db
    from src.database.models import NewsArticle, UniqueStory, Entity, StockImpact
    from src.agents.shared.vector_store.chroma_client import chroma_client
    
    click.echo("📊 MarketSight Statistics\n")
    
    try:
        with get_db() as db:
            total_articles = db.query(NewsArticle).count()
            unique_stories = db.query(UniqueStory).count()
            duplicates = db.query(NewsArticle).filter(
                NewsArticle.is_duplicate == True
            ).count()
            total_entities = db.query(Entity).count()
            total_impacts = db.query(StockImpact).count()
            
            dedup_rate = (duplicates / total_articles * 100) if total_articles > 0 else 0
            
            click.echo(f"📰 Articles:")
            click.echo(f"   Total: {total_articles}")
            click.echo(f"   Unique Stories: {unique_stories}")
            click.echo(f"   Duplicates: {duplicates} ({dedup_rate:.1f}%)")
            
            click.echo(f"\n🏷️  Entities:")
            click.echo(f"   Total Extracted: {total_entities}")
            
            click.echo(f"\n📊 Stock Impacts:")
            click.echo(f"   Total Mappings: {total_impacts}")
            
            # Vector DB stats
            vector_stats = chroma_client.get_collection_stats()
            click.echo(f"\n🔍 Vector Database:")
            click.echo(f"   News Articles: {vector_stats['news_articles']}")
            click.echo(f"   Entities: {vector_stats['entities']}")
            click.echo(f"   Model: {vector_stats['embedding_model']}")
    
    except Exception as e:
        click.echo(f"❌ Stats failed: {e}", err=True)
        sys.exit(1)


@cli.command()
def download_spacy():
    """Download required spaCy model"""
    click.echo(f"📥 Downloading spaCy model: {settings.spacy_model}")
    import subprocess
    try:
        subprocess.run(
            ["python", "-m", "spacy", "download", settings.spacy_model],
            check=True
        )
        click.echo("✅ spaCy model downloaded successfully")
    except subprocess.CalledProcessError as e:
        click.echo(f"❌ Download failed: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    cli()
