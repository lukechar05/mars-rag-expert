from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
from typing import List, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Pydantic models
class ChatRequest(BaseModel):
    question: str
    max_tokens: Optional[int] = 4000
    temperature: Optional[float] = 0.7

class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    chunks_used: int

class DocumentInfo(BaseModel):
    filename: str
    size: int
    processed: bool

def create_routes(document_processor, rag_retriever, collection, openai_client, DOCUMENTS_FOLDER, COLLECTION_NAME):
    """Create API routes with dependency injection"""
    
    router = APIRouter()

    @router.get("/")
    async def root():
        """Root endpoint with system status"""
        doc_count = collection.count()
        documents_path = Path(DOCUMENTS_FOLDER)
        pdf_files = list(documents_path.glob("*.pdf"))
        
        return {
            "message": "Mars RAG Expert API",
            "status": "running",
            "collection": COLLECTION_NAME,
            "documents_in_db": doc_count,
            "pdf_files_available": len(pdf_files),
            "chunking_strategy": {
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "method": "RecursiveCharacterTextSplitter"
            }
        }

    @router.get("/health")
    async def health_check():
        """Health check endpoint"""
        return {
            "status": "healthy",
            "chroma_db": "connected",
            "documents_in_db": collection.count(),
            "openai_configured": True
        }

    @router.post("/ingest")
    async def manual_ingest():
        """Manually trigger document ingestion"""
        logger.info("🔄 Manual ingestion triggered")
        result = await document_processor.ingest_documents_folder()
        return result

    @router.post("/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest):
        """RAG-powered chat endpoint"""
        try:
            # Perform dense retrieval
            relevant_docs = await rag_retriever.similarity_search(request.question, k=5)
            
            if not relevant_docs:
                return ChatResponse(
                    answer="I couldn't find relevant information in the Mars documents to answer your question.",
                    sources=[],
                    chunks_used=0
                )
            
            # Prepare context from retrieved chunks
            context_parts = []
            sources = set()
            
            for doc in relevant_docs:
                context_parts.append(f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}")
                sources.add(doc.metadata.get('source', 'unknown'))
            
            context = "\n\n---\n\n".join(context_parts)
            
            # Create RAG prompt
            prompt = f"""You are a Mars expert assistant. Answer the question based on the provided context from Mars-related documents.

            Context from Mars documents:
            {context}

            Question: {request.question}

            Instructions:
            - Provide a comprehensive answer based on the context
            - If the context doesn't contain enough information, say so clearly
            - Reference specific sources when possible at the very end of the response, almost like a citation section 
            - Focus on factual information from the documents"""

            # Get response from OpenAI
            response = openai_client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are a Mars expert assistant. Answer questions based on provided document context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=request.max_tokens,
                temperature=request.temperature
            )
            
            answer = response.choices[0].message.content
            
            return ChatResponse(
                answer=answer, 
                sources=list(sources),
                chunks_used=len(relevant_docs)
            )
            
        except Exception as e:
            logger.error(f"❌ Chat error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")

    @router.get("/documents")
    async def list_documents():
        """List available documents and their processing status"""
        documents_path = Path(DOCUMENTS_FOLDER)
        pdf_files = list(documents_path.glob("*.pdf"))
        
        document_info = []
        for pdf_file in pdf_files:
            document_info.append({
                "filename": pdf_file.name,
                "size": pdf_file.stat().st_size,
                "path": str(pdf_file),
                "processed": True  # Assume processed if in DB
            })
        
        return {
            "total_files": len(pdf_files),
            "documents": document_info,
            "chunks_in_db": collection.count()
        }

    @router.delete("/reset")
    async def reset_database():
        """Reset the ChromaDB collection (for development)"""
        try:
            # This would need access to chroma_client - will handle in main.py
            logger.info("🔄 Database reset requested")
            return {"status": "success", "message": "Reset endpoint - implement in main.py"}
        except Exception as e:
            logger.error(f"❌ Reset error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Reset failed: {str(e)}")

    return router
