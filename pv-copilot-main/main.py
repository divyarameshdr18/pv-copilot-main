"""FastAPI backend for the Pharmacovigilance AI Copilot — HTTP surface & lifespan only.

All routes are registered via APIRouter in src/api_routes.py.
Run with:
    uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api_routes import router
from src.logging_config import get_logger

log = get_logger("application")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup hook to pre-load/warm-up cached components (SentenceTransformer & SQLite)."""
    log.info("FastAPI lifecycle startup starting...")
    
    # 1. Warmup SQLite DB Schema
    from src import storage
    try:
        storage.init_db()
        log.info("SQLite Database initialized successfully.")
    except Exception as e:
        log.error("Failed to initialize SQLite Database: %s", e)

    # 2. Warmup SentenceTransformer model & FAISS index
    from src import embeddings, vector_store
    try:
        embeddings.get_model()
        log.info("SentenceTransformer embedding model warmed up successfully.")
    except Exception as e:
        log.warning("Embedding model warmup failed (will lazy load on demand): %s", e)

    # 3. Warmup FAISS Index & BM25 indices if they exist
    try:
        if vector_store.index_exists("minilm"):
            vector_store.load_index("minilm")
            vector_store.load_bm25("minilm")
            log.info("FAISS CPU and BM25 index pre-cached successfully.")
    except Exception as e:
        log.warning("Index pre-caching failed (will lazy load on demand): %s", e)

    yield
    log.info("FastAPI lifecycle shutdown complete.")


app = FastAPI(
    title="Pharmacovigilance AI Copilot API",
    version="1.0.0",
    description="Adverse-event entity extraction, RAG over FAERS, and AI case analysis.",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register all API endpoints
app.include_router(router)
