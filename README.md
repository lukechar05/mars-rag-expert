# Mars RAG Expert 🚀

A Retrieval-Augmented Generation (RAG) system for Mars-related document Q&A using FastAPI, ChromaDB, and OpenAI embeddings.

## Features

- **Dense Retrieval**: HNSW-indexed vector search with OpenAI embeddings
- **Document Processing**: Automatic PDF ingestion with intelligent chunking
- **RAG Pipeline**: Context-aware Q&A using GPT-4
- **Modular Architecture**: Separated concerns for maintainability
- **Docker Support**: Easy deployment with Docker Compose

## Quick Start with Docker

### Prerequisites
- Docker and Docker Compose
- OpenAI API key

### Setup

1. **Clone and navigate to project:**
```bash
git clone <your-repo>
cd mars-rag-expert
```

2. **Set your OpenAI API key:**
```bash
echo "OPENAI_API_KEY=your_openai_api_key_here" > .env
```

3. **Add your Mars PDF documents to the `documents/` folder**

4. **Build and run with Docker Compose:**
```bash
docker-compose up --build
```

5. **Test the API:**
```bash
# Health check
curl http://localhost:8000/health

# Ask a question about Mars
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the composition of Mars atmosphere?"}'
```

## Architecture

### Components
- **FastAPI**: REST API server
- **ChromaDB**: Vector database with HNSW indexing
- **LangChain**: Document processing and embeddings
- **OpenAI**: Embeddings (text-embedding-3-small) and LLM (GPT-4)

### Data Flow
```
PDF Documents → Text Chunks → OpenAI Embeddings → ChromaDB (HNSW) → Similarity Search → GPT-4 → Answer
```

## API Endpoints

- `GET /` - System status
- `GET /health` - Health check
- `GET /documents` - List processed documents
- `POST /chat` - Ask questions about Mars
- `POST /ingest` - Manually trigger document ingestion
- `DELETE /reset` - Reset database (development)

## Configuration

Environment variables (set in `.env` or docker-compose.yml):

```bash
OPENAI_API_KEY=your_openai_api_key
CHROMA_DB_PATH=./storage/chroma_db
COLLECTION_NAME=mars_documents
DOCUMENTS_FOLDER=./documents
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
API_HOST=0.0.0.0
API_PORT=8000
```

## Development

### Local Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Run locally
cd src
python main.py
```

### Project Structure
```
mars-rag-expert/
├── src/
│   ├── main.py              # FastAPI app and initialization
│   ├── routes.py            # API endpoints
│   ├── document_processor.py # PDF ingestion and chunking
│   └── rag_retriever.py     # Dense retrieval with HNSW
├── documents/               # Place your Mars PDFs here
├── storage/                 # ChromaDB persistent storage
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env                     # Environment variables
```

## Docker Commands

```bash
# Build and run
docker-compose up --build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f mars-rag-expert

# Stop services
docker-compose down

# Remove volumes (reset database)
docker-compose down -v
```

## Chunking Strategy

- **Chunk Size**: 1000 characters
- **Overlap**: 200 characters (20%)
- **Method**: RecursiveCharacterTextSplitter
- **Separators**: Paragraphs → Sentences → Words → Characters

## Vector Search

- **Algorithm**: HNSW (Hierarchical Navigable Small World)
- **Embeddings**: OpenAI text-embedding-3-small (1536 dimensions)
- **Similarity**: Cosine similarity
- **Retrieval**: Top-5 most relevant chunks

## Example Usage

```bash
# Ask about Mars atmosphere
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the composition of Mars atmosphere?",
    "max_tokens": 2000,
    "temperature": 0.7
  }'

# Response includes answer, sources, and chunk count
{
  "answer": "Mars atmosphere is primarily composed of...",
  "sources": ["mars_facts.pdf", "atmosphere_study.pdf"],
  "chunks_used": 5
}
```

## Troubleshooting

### Common Issues

1. **ChromaDB Import Error**: Install missing dependencies:
```bash
pip install langchain-community langchain-openai langchain-chroma
```

2. **No Documents Found**: Ensure PDFs are in `documents/` folder and readable

3. **OpenAI API Error**: Check your API key in `.env` file

4. **Port Already in Use**: Change port in docker-compose.yml:
```yaml
ports:
  - "8001:8000"  # Use port 8001 instead
```

## License

MIT License