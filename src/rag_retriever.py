import logging
from typing import List
from fastapi import HTTPException
from langchain.schema import Document

logger = logging.getLogger(__name__)

class RAGRetriever:
    """Handles dense retrieval operations using HNSW similarity search"""
    
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
    
    async def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """
        Perform dense retrieval using similarity search.
        
        Dense Retrieval Strategy:
        - Uses OpenAI embeddings to encode query and documents in same vector space
        - HNSW graph navigation for fast approximate nearest neighbor search
        - Cosine similarity for finding most relevant chunks
        - Returns top-k most similar documents with metadata
        
        Args:
            query: User question to search for
            k: Number of similar chunks to retrieve
            
        Returns:
            List of Document objects with page_content and metadata
        """
        try:
            logger.info(f"🔍 Searching for: '{query}' (top {k} results)")
            
            # HNSW similarity search through ChromaDB
            results = self.vectorstore.similarity_search(query, k=k)
            
            logger.info(f"📋 Found {len(results)} relevant chunks")
            for i, doc in enumerate(results):
                source = doc.metadata.get("source", "unknown")
                chunk_id = doc.metadata.get("chunk_id", "?")
                logger.info(f"  {i+1}. {source} (chunk {chunk_id})")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Search error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    
    async def similarity_search_with_scores(self, query: str, k: int = 5) -> List[tuple]:
        """
        Perform similarity search and return results with similarity scores.
        
        Returns:
            List of (Document, score) tuples
        """
        try:
            logger.info(f"🔍 Searching with scores for: '{query}' (top {k} results)")
            
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            
            logger.info(f"📋 Found {len(results)} relevant chunks with scores")
            for i, (doc, score) in enumerate(results):
                source = doc.metadata.get("source", "unknown")
                chunk_id = doc.metadata.get("chunk_id", "?")
                logger.info(f"  {i+1}. {source} (chunk {chunk_id}) - Score: {score:.3f}")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Search with scores error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Search with scores failed: {str(e)}")
    
    async def filtered_search(self, query: str, metadata_filter: dict, k: int = 5) -> List[Document]:
        """
        Perform similarity search with metadata filtering.
        
        Args:
            query: User question to search for
            metadata_filter: Dictionary to filter by metadata (e.g., {"source": "mars_facts.pdf"})
            k: Number of similar chunks to retrieve
            
        Returns:
            List of filtered Document objects
        """
        try:
            logger.info(f"🔍 Filtered search for: '{query}' with filter: {metadata_filter}")
            
            # Note: This would require ChromaDB's where clause functionality
            # For now, we'll do post-filtering
            all_results = await self.similarity_search(query, k=k*2)  # Get more results
            
            # Filter by metadata
            filtered_results = []
            for doc in all_results:
                match = True
                for key, value in metadata_filter.items():
                    if doc.metadata.get(key) != value:
                        match = False
                        break
                if match:
                    filtered_results.append(doc)
                if len(filtered_results) >= k:
                    break
            
            logger.info(f"📋 Filtered to {len(filtered_results)} relevant chunks")
            return filtered_results
            
        except Exception as e:
            logger.error(f"❌ Filtered search error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Filtered search failed: {str(e)}")
