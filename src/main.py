import os
import logging
from pathlib import Path
from typing import List, Optional
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from openai import OpenAI

from routes import create_routes
from document_processor import DocumentProcessor
from rag_retriever import RAGRetriever

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration from environment
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./storage/chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "mars_documents")
DOCUMENTS_FOLDER = os.getenv("DOCUMENTS_FOLDER", "../documents")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment variables")

# Initialize OpenAI client
openai_client = OpenAI(api_key=OPENAI_API_KEY)

def setup_directories():
    """Ensure required directories exist"""
    Path(CHROMA_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    Path(DOCUMENTS_FOLDER).mkdir(parents=True, exist_ok=True)
    logger.info(f"Directories setup complete: {CHROMA_DB_PATH}, {DOCUMENTS_FOLDER}")

def create_text_splitter():
    """
    Create text splitter with optimized chunking strategy for RAG.
    
    Chunking Strategy Explanation:
    - chunk_size=1000: Optimal balance between context and specificity
    - chunk_overlap=200: 20% overlap ensures important information isn't lost at boundaries
    - Hierarchical separators: Preserves document structure (paragraphs > sentences > words)
    - length_function=len: Character-based chunking for consistent token estimation
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",  # Paragraph breaks (highest priority)
            "\n",    # Line breaks
            ". ",    # Sentence endings
            " ",     # Word boundaries
            ""       # Character level (fallback)
        ]
    )

def initialize_chroma_db():
    """Initialize ChromaDB client and collection"""
    # Create persistent client
    client = chromadb.PersistentClient(
        path=CHROMA_DB_PATH,
        settings=Settings(
            anonymized_telemetry=False,
            allow_reset=True
        )
    )
    
    # Get or create collection
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        logger.info(f"✅ Loaded existing collection: {COLLECTION_NAME} ({collection.count()} documents)")
    except:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"description": "Mars RAG document collection with dense retrieval"}
        )
        logger.info(f"✅ Created new collection: {COLLECTION_NAME}")
    
    return client, collection

def initialize_embeddings():
    """Initialize OpenAI embeddings for dense retrieval"""
    return OpenAIEmbeddings(
        openai_api_key=OPENAI_API_KEY,
        model="text-embedding-3-small"  # Latest, cost-effective embedding model
    )


# Initialize components
setup_directories()
text_splitter = create_text_splitter()
chroma_client, collection = initialize_chroma_db()
embeddings = initialize_embeddings()

# Initialize Langchain ChromaDB wrapper for dense retrieval
vectorstore = Chroma(
    client=chroma_client,
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings
)

# Initialize services
document_processor = DocumentProcessor(vectorstore, text_splitter, DOCUMENTS_FOLDER)
rag_retriever = RAGRetriever(vectorstore)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown"""
    # Startup
    logger.info("🚀 Starting Mars RAG Expert...")
    logger.info(f"📁 Documents folder: {DOCUMENTS_FOLDER}")
    logger.info(f"🗄️  ChromaDB path: {CHROMA_DB_PATH}")
    logger.info(f"📚 Collection: {COLLECTION_NAME}")
    
    # Check current document count in DB
    current_count = collection.count()
    logger.info(f"📊 Current documents in ChromaDB: {current_count}")
    
    # Check documents folder
    documents_path = Path(DOCUMENTS_FOLDER)
    pdf_files = list(documents_path.glob("*.pdf"))
    logger.info(f"📄 PDF files in folder: {len(pdf_files)}")
    
    for pdf in pdf_files:
        logger.info(f"  - {pdf.name}")
    
    # Auto-ingest if no documents in DB but files exist
    if current_count == 0 and pdf_files:
        logger.info("🔄 No documents in database. Starting auto-ingestion...")
        try:
            result = await document_processor.ingest_documents_folder()
            logger.info(f"✅ Auto-ingestion completed: {result}")
        except Exception as e:
            logger.error(f"❌ Auto-ingestion failed: {str(e)}")
    elif current_count > 0:
        logger.info(f"✅ Database already contains {current_count} document chunks")
    
    yield
    # Shutdown (if needed)
    logger.info("🛑 Shutting down Mars RAG Expert...")

# FastAPI app with lifespan
app = FastAPI(
    title="Mars RAG Expert",
    description="RAG-powered FastAPI for Mars document Q&A with dense retrieval",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
router = create_routes(document_processor, rag_retriever, collection, openai_client, DOCUMENTS_FOLDER, COLLECTION_NAME)
app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("🚀 MARS RAG EXPERT - DOCUMENT INGESTION SYSTEM")
    print("="*60)
    print(f"📁 Documents folder: {DOCUMENTS_FOLDER}")
    print(f"🗄️  ChromaDB path: {CHROMA_DB_PATH}")
    print(f"📚 Collection: {COLLECTION_NAME}")
    print(f"🔧 Chunk size: {CHUNK_SIZE} chars (overlap: {CHUNK_OVERLAP})")
    print("="*60)
    
    # Check if documents exist
    documents_path = Path(DOCUMENTS_FOLDER)
    pdf_files = list(documents_path.glob("*.pdf"))
    print(f"📄 Found {len(pdf_files)} PDF files:")
    for pdf in pdf_files:
        print(f"  - {pdf.name} ({pdf.stat().st_size:,} bytes)")
    
    if pdf_files:
        print(f"\n✅ Documents will be auto-ingested on startup")
        print(f"🔍 Using dense retrieval with OpenAI embeddings")
        print(f"🧠 Chunking strategy: Recursive with {CHUNK_OVERLAP} char overlap")
    else:
        print(f"\n⚠️  No PDF files found. Add PDFs to {DOCUMENTS_FOLDER} folder")
    
    print("="*60)
    print("🌐 Starting server...")
    
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    debug = os.getenv("DEBUG", "True").lower() == "true"
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=debug
    )
