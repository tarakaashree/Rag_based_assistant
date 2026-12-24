
import os
import uuid
from pathlib import Path
from typing import List

import chromadb
import numpy as np

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq


# Load environment variables
load_dotenv()

# Find project directory
BASE_DIR = Path(__file__).resolve().parents[1]

PDF_DIRECTORY = BASE_DIR / "data"
VECTOR_DIRECTORY = BASE_DIR / "data" / "vector_store"


# 1. Document Loading

def process_all_pdfs(pdf_directory):

    all_documents = []

    pdf_files = list(Path(pdf_directory).glob("**/*.pdf"))

    print(f"Found {len(pdf_files)} PDF files")

    for pdf_file in pdf_files:

        try:
            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source_file"] = pdf_file.name
                doc.metadata["file_type"] = "pdf"

            all_documents.extend(documents)

        except Exception as e:
            print(f"Error loading {pdf_file.name}: {e}")

    return all_documents


# 2. Text Splitting

def split_documents(documents, chunk_size=1000, chunk_overlap=200):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return splitter.split_documents(documents)


# 3. Embedding 

class EmbeddingManager:

    def __init__(self, model="all-MiniLM-L6-v2"):

        self.model = SentenceTransformer(model)

    def generate_embeddings(self, texts):

        return self.model.encode(texts)


# 4. Vector Store

class VectorStore:

    def __init__(self):

        self.client = chromadb.PersistentClient(
            path=str(VECTOR_DIRECTORY)
        )

        self.collection = self.client.get_or_create_collection(
            name="pdf_documents"
        )

    def add_documents(self, documents, embeddings):

        ids = []
        texts = []
        metadatas = []
        vectors = []

        for doc, embedding in zip(documents, embeddings):

            ids.append(str(uuid.uuid4()))
            texts.append(doc.page_content)
            metadatas.append(doc.metadata)
            vectors.append(embedding.tolist())

        if ids:
            self.collection.add(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=vectors
            )


# 5. Retriever

class RAGRetriever:

    def __init__(self, vector_store, embedding_manager):

        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query, top_k=5):

        query_embedding = self.embedding_manager.generate_embeddings(
            [query]
        )[0]

        count = self.vector_store.collection.count()

        if count == 0:
            return []

        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"]
        )

        retrieved_docs = []

        for doc, meta, dist, doc_id in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
            results["ids"][0]
        ):

            retrieved_docs.append({
                "id": doc_id,
                "content": doc,
                "metadata": meta,
                "distance": dist
            })

        return retrieved_docs


# 6. Document Ingestion Pipeline

def ingest_documents():

    print("Starting document ingestion...")

    documents = process_all_pdfs(PDF_DIRECTORY)

    if not documents:
        raise ValueError(
            f"No PDF documents found in {PDF_DIRECTORY}. "
            "Check whether your PDFs are inside the data folder."
        )

    print(f"Loaded {len(documents)} document pages")

    chunks = split_documents(documents)

    if not chunks:
        raise ValueError(
            "No chunks were generated. Check the PDF content."
        )

    print(f"Generated {len(chunks)} chunks")

    texts = [chunk.page_content for chunk in chunks]

    embeddings = embedding_manager.generate_embeddings(texts)

    if len(embeddings) == 0:
        raise ValueError("Embedding generation returned an empty result.")

    vector_store.add_documents(chunks, embeddings)

    print("Document ingestion completed successfully!")



embedding_manager = None
vector_store = None
rag_retriever = None
llm = None


def initialize_rag():

    global embedding_manager, vector_store
    global rag_retriever, llm

    if rag_retriever is not None:
        return

    api_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")

    if not api_key:
        raise ValueError("Groq API key is missing from .env")

    print("Initializing RAG components...")

    embedding_manager = EmbeddingManager()

    vector_store = VectorStore()

    # Ingest documents only if the collection is empty
    if vector_store.collection.count() == 0:
        ingest_documents()

    rag_retriever = RAGRetriever(
        vector_store,
        embedding_manager
    )

    llm = ChatGroq(
        groq_api_key=api_key,
        model="openai/gpt-oss-20b",
        temperature=0.1,
        max_tokens=1024
    )

    print("RAG pipeline initialized!")


# 8. RAG Response Function

def get_rag_response(query):

    initialize_rag()

    retrieved_docs = rag_retriever.retrieve(
        query,
        top_k=5
    )

    if not retrieved_docs:
        return "No relevant documents found in the knowledge base."

    context = "\n\n".join(
        doc["content"] for doc in retrieved_docs
    )

    prompt = f"""
Answer the question using only the provided context.

If the answer is not available in the context,
say that you don't know based on the documents.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content
