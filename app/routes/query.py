from fastapi import APIRouter, Body, HTTPException, Query
from langchain_community.embeddings import FastEmbedEmbeddings
from qdrant_client import QdrantClient
from dotenv import load_dotenv
from openai import AsyncOpenAI, AuthenticationError, OpenAIError, RateLimitError
from pathlib import Path
import os

try:
    from ..models.query import QueryRequest
except ImportError:
    from models.query import QueryRequest

load_dotenv(Path(__file__).parent.parent / ".env")

router = APIRouter(
    prefix="/query",
    tags=["query"],
)

# Generate embeddings locally. No OpenAI account or API credits are required.
embedding_model = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    max_length=512,
)

qdrant_client = QdrantClient(url="http://localhost:6333")
collection_name = "sample-20pages"

SYSTEM_PROMPT = """You are a document question-answering assistant.
Answer only from the provided document chunks.
If the answer is not supported by the chunks, say that the document does not contain the answer.
Do not invent information. Keep the answer clear and concise."""


@router.post("/")
async def query(
    request: QueryRequest | None = Body(default=None),
    query_param: str | None = Query(default=None, alias="query"),
):
    user_query = request.query if request is not None else query_param

    if not user_query or not user_query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if not qdrant_client.collection_exists(collection_name):
        raise HTTPException(
            status_code=404,
            detail=f"Qdrant collection '{collection_name}' does not exist.",
        )

    query_vector = embedding_model.embed_query(user_query)
    response = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=3,
        with_payload=True,
    )

    chunks = [
        {
            "text": point.payload.get("page_content", ""),
            "metadata": point.payload.get("metadata", {}),
            "score": point.score,
        }
        for point in response.points
    ]

    context = "\n\n".join(
        f"Chunk {index + 1}:\n{chunk['text']}"
        for index, chunk in enumerate(chunks)
        if chunk["text"]
    )

    if not context:
        return {
            "query": user_query,
            "answer": "No relevant document text was retrieved.",
            "chunks": chunks,
        }

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not configured in app/.env.",
        )

    try:
        openai_client = AsyncOpenAI(api_key=api_key)
        completion = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Document context:\n{context}\n\n"
                        f"Question: {user_query}\n\n"
                        "Answer the question using only the document context."
                    ),
                },
            ],
            temperature=0,
        )
    except AuthenticationError as error:
        raise HTTPException(
            status_code=401,
            detail="OpenAI authentication failed. Check OPENAI_API_KEY.",
        ) from error
    except RateLimitError as error:
        raise HTTPException(
            status_code=429,
            detail="OpenAI rate limit or account credit limit reached.",
        ) from error
    except OpenAIError as error:
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI chat completion failed: {error}",
        ) from error

    return {
        "query": user_query,
        "answer": completion.choices[0].message.content,
        "chunks": chunks,
    }