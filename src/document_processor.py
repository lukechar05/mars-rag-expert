import os
import logging
from pathlib import Path
from typing import Dict, List
from langchain_community.document_loaders import PyPDFLoader

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Handles document ingestion and processing"""
    
    def __init__(self, vectorstore, text_splitter, documents_folder: str):
        self.vectorstore = vectorstore
        self.text_splitter = text_splitter
        self.documents_folder = documents_folder
    
    async def process_pdf(self, file_path: str) -> dict:
        """Process a single PDF document"""
        try:
            logger.info(f"📄 Processing: {os.path.basename(file_path)}")
            
            # Load PDF
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
            # Apply chunking strategy
            chunks = self.text_splitter.split_documents(documents)
            
            # Enrich metadata for better retrieval
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "source": os.path.basename(file_path),
                    "chunk_id": i,
                    "total_chunks": len(chunks),
                    "file_path": file_path,
                    "chunk_size": len(chunk.page_content)
                })
            
            # Add to vector store with embeddings
            self.vectorstore.add_documents(chunks)
            
            result = {
                "status": "success",
                "file": os.path.basename(file_path),
                "pages": len(documents),
                "chunks_created": len(chunks),
                "avg_chunk_size": sum(len(c.page_content) for c in chunks) // len(chunks)
            }
            
            logger.info(f"✅ {result['file']}: {result['chunks_created']} chunks, avg size: {result['avg_chunk_size']} chars")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error processing {file_path}: {str(e)}")
            return {
                "status": "error",
                "file": os.path.basename(file_path),
                "error": str(e)
            }
    
    async def ingest_documents_folder(self) -> dict:
        """Ingest all PDF documents from the documents folder"""
        documents_path = Path(self.documents_folder)
        pdf_files = list(documents_path.glob("*.pdf"))
        
        logger.info(f"🔍 Found {len(pdf_files)} PDF files in {self.documents_folder}")
        
        if not pdf_files:
            return {
                "status": "no_documents", 
                "message": f"No PDF files found in {self.documents_folder}"
            }
        
        # Process each document
        results = []
        total_chunks = 0
        
        for pdf_file in pdf_files:
            result = await self.process_pdf(str(pdf_file))
            results.append(result)
            if result["status"] == "success":
                total_chunks += result["chunks_created"]
        
        successful = [r for r in results if r["status"] == "success"]
        failed = [r for r in results if r["status"] == "error"]
        
        summary = {
            "status": "completed",
            "total_files": len(pdf_files),
            "successful": len(successful),
            "failed": len(failed),
            "total_chunks_created": total_chunks,
            "results": results
        }
        
        logger.info(f"📊 Ingestion Summary: {summary['successful']}/{summary['total_files']} files, {total_chunks} total chunks")
        return summary
