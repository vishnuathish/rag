from fastapi import FastAPI

try:
    from .routes.query import router as query_router
except ImportError:
    from routes.query import router as query_router

app = FastAPI(
    title="RAG API",
    description="A simple API for RAG (Retrieval-Augmented Generation) using FastAPI and LangChain.",
    version="1.0.0",
)

app.include_router(query_router)
