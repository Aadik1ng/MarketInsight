"""
PDF Ingestion - Process and index PDF documents into Qdrant.
Handles document chunking and metadata extraction.
"""

import os
from typing import List, Dict, Any, Optional
from pathlib import Path

try:
    import pypdf
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("Warning: pypdf not installed")


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text content from PDF file.
    
    Args:
        pdf_path: Path to PDF file
    
    Returns:
        Extracted text content
    """
    if not PDF_AVAILABLE:
        return ""
    
    try:
        with open(pdf_path, 'rb') as file:
            reader = pypdf.PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
        return text
    except Exception as e:
        print(f"PDF extraction error: {e}")
        return ""


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Split text into overlapping chunks.
    
    Args:
        text: Text to chunk
        chunk_size: Maximum chunk size in characters
        overlap: Overlap between chunks
    
    Returns:
        List of text chunks
    """
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
    
    return chunks


def extract_metadata_from_filename(filename: str) -> Dict[str, Any]:
    """
    Extract metadata from filename.
    
    Args:
        filename: PDF filename
    
    Returns:
        Metadata dictionary
    """
    # Common patterns: CompanyName_2023_AnnualReport.pdf
    parts = Path(filename).stem.split('_')
    
    metadata = {
        "filename": filename,
        "type": "document"
    }
    
    # Try to extract year
    for part in parts:
        if part.isdigit() and len(part) == 4:
            metadata["year"] = int(part)
            break
    
    # Try to identify document type
    filename_lower = filename.lower()
    if "annual" in filename_lower or "10-k" in filename_lower:
        metadata["doc_type"] = "annual_report"
    elif "quarterly" in filename_lower or "10-q" in filename_lower:
        metadata["doc_type"] = "quarterly_report"
    elif "presentation" in filename_lower:
        metadata["doc_type"] = "presentation"
    
    return metadata


from .qdrant_client import connect_qdrant

def ingest_pdf(file_path: str) -> Dict[str, Any]:
    """
    Process PDF and add to Qdrant vector database.
    
    Args:
        file_path: Path to PDF file
    
    Returns:
        Ingestion result with chunk count
    """
    if not PDF_AVAILABLE:
        return {"error": "PDF processing not available"}
    
    if not os.path.exists(file_path):
        return {"error": f"File not found: {file_path}"}
    
    try:
        # Extract text
        text = extract_text_from_pdf(file_path)
        if not text:
            return {"error": "No text extracted from PDF"}
        
        # Chunk text
        chunks = chunk_text(text, chunk_size=1000, overlap=200)
        
        # Extract metadata
        base_metadata = extract_metadata_from_filename(os.path.basename(file_path))
        
        # Connect to Qdrant internally
        db = connect_qdrant()
        if db.enabled:
            metadatas = [base_metadata.copy() for _ in chunks]
            success = db.add_documents(chunks, metadatas)
            
            if success:
                return {
                    "status": "success",
                    "file": os.path.basename(file_path),
                    "chunks": len(chunks),
                    "metadata": base_metadata
                }
        
        return {
            "status": "processed",
            "file": os.path.basename(file_path),
            "chunks": len(chunks),
            "metadata": base_metadata,
            "note": "Not added to Qdrant (Qdrant not available)"
        }
        
    except Exception as e:
        return {"error": str(e)}


def ingest_directory(directory_path: str, qdrant_client=None) -> Dict[str, Any]:
    """
    Process all PDFs in a directory.
    
    Args:
        directory_path: Path to directory containing PDFs
        qdrant_client: QdrantVectorDB instance
    
    Returns:
        Ingestion summary
    """
    if not os.path.isdir(directory_path):
        return {"error": "Invalid directory path"}
    
    pdf_files = list(Path(directory_path).glob("*.pdf"))
    
    results = {
        "total_files": len(pdf_files),
        "processed": 0,
        "failed": 0,
        "total_chunks": 0,
        "files": []
    }
    
    for pdf_file in pdf_files:
        result = ingest_pdf(str(pdf_file), qdrant_client)
        
        if "error" in result:
            results["failed"] += 1
        else:
            results["processed"] += 1
            results["total_chunks"] += result.get("chunks", 0)
        
        results["files"].append({
            "file": pdf_file.name,
            "result": result
        })
    
    return results


if __name__ == "__main__":
    print("PDF Ingestion - Import Test")
    print(f"PDF Available: {PDF_AVAILABLE}")
