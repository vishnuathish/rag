from pathlib import Path
from dotenv import load_dotenv
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_qdrant import Qdrant
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from qdrant_client import QdrantClient, models

load_dotenv()  # Load environment variables from .env file

pdf_path = Path(__file__).parent / "data" /"sample-20pages.pdf"

# These two line are responsible for reading and loading into the memory 
loader = PyPDFLoader(str(pdf_path))
docs = loader.load()
print(pdf_path) # to check whether the path is correct or not
print(pdf_path.exists())



#splitting the documents into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=400)


# Generate embeddings locally. No OpenAI account or API credits are required.
embedding_model = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    max_length=512,
)

#Create a Qdrant vector store 
qdrant_client = QdrantClient(url="http://localhost:6333")
collection_name = "sample-20pages"

if qdrant_client.collection_exists(collection_name):
    qdrant_client.delete_collection(collection_name)

qdrant_client.create_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(
        size=384,
        distance=models.Distance.COSINE,
    ),
)

vector_store = Qdrant.from_documents(
    documents=text_splitter.split_documents(docs),
    embedding=embedding_model,
    collection_name=collection_name,
    url="http://localhost:6333",
)

print("Vector store created successfully!")