from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import Qdrant
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import os

load_dotenv()  # Load environment variables from .env file

pdf_path = Path(__file__).parent / "data" /"sample-20pages.pdf"

# These two line are responsible for reading and loading into the memory 
loader = PyPDFLoader(str(pdf_path))
docs = loader.load()
print(pdf_path) # to check whether the path is correct or not
print(pdf_path.exists())



#splitting the documents into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=400)


#Embedding the chuncks using OpenAI Embeddings
embedding_model = OpenAIEmbeddings(model="text-embedding-3-large", api_key=os.getenv("OPENAI_API_KEY"))  # Replace

#Create a Qdrant vector store 
vector_store = Qdrant.from_documents(
    documents=text_splitter.split_documents(docs),
    embedding=embedding_model,
    collection_name="sample-20pages",
    url="http://localhost:6333"
)

print("Vector store created successfully!")