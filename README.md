# rag
First RAG application for learning purpose 

## Run the indexer

Install dependencies, start Qdrant, and build the vector collection:

```powershell
.\venv\Scripts\python.exe -m pip install fastembed
docker compose up -d
.\venv\Scripts\python.exe -m app.index
```

The indexer uses the local `BAAI/bge-small-en-v1.5` FastEmbed model, so it does not
require OpenAI credits. The existing Qdrant collection is recreated when the indexer runs.


Add the "OPENAI_API_KEY" in .env file