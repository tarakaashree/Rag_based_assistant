# RAG-Based Knowledge Assistant

A simple implementation of a Retrieval-Augmented Generation (RAG) application using **LangChain, Hugging Face Sentence Transformers, ChromaDB, Groq and Streamlit**.

## Overview

This project explores the implementation of a Retrieval-Augmented Generation (RAG) pipeline, from document ingestion and preprocessing to semantic retrieval and LLM-based response generation.

The application processes PDF documents, converts their content into smaller text chunks, generates vector embeddings and stores them in ChromaDB. When a user submits a question, the system retrieves relevant information from the vector database and passes it as context to a Large Language Model (LLM) to generate a response.

A simple Streamlit interface is provided to interact with the RAG pipeline through a question-and-answer interface.

The knowledge assistant is intended for questions related to:

- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)
- Natural Language Processing (NLP)
- Agentic AI
- Machine Learning
- Python Programming

The relevance and breadth of the answers depend on the documents available in the knowledge base.

## Project Structure

```text
Rag/
│
├── data/
│   ├── pdf/
│   ├── text_files/
│   ├── csv/
│   ├── sql/
│   └── vector_store/
│
├── notebook/
│   ├── doc.ipynb
│   └── main.py
│
├── frontend/
│   └── streamlit_frontend.py
│
├── .env
├── .gitignore
├── pyproject.toml
└── README.md
```

## RAG Pipeline

The application follows these steps:

### 1. Document Ingestion

PDF documents are loaded from the `data` directory using LangChain's `PyPDFLoader`.

The project also includes a Jupyter notebook (`doc.ipynb`) that explores how different file formats, including PDF, TXT, CSV and SQL, can be converted into LangChain document structures for ingestion and retrieval workflows.

### 2. Text Chunking

The extracted document content is divided into smaller, manageable chunks using LangChain's `RecursiveCharacterTextSplitter`.

- Chunk size: 1000 characters
- Chunk overlap: 200 characters

Chunking helps preserve relevant sections of information while making semantic retrieval more effective.

### 3. Embedding Generation

Each text chunk is converted into a numerical vector representation using the Hugging Face Sentence Transformers model:

**Model:** `all-MiniLM-L6-v2`

These embeddings capture the semantic meaning of the text and allow the system to retrieve information based on similarity rather than exact keyword matching.

### 4. Vector Storage

The generated embeddings, along with their corresponding text and metadata, are stored in **ChromaDB**, an open-source vector database.

ChromaDB provides persistent storage and supports similarity-based retrieval of relevant document chunks.

### 5. Query Processing and Retrieval

When a user submits a question:

1. The question is converted into an embedding using the same embedding model.
2. The query embedding is compared against the vectors stored in ChromaDB.
3. The most relevant document chunks are retrieved using similarity search.
4. The retrieved content is combined to form the context for the LLM.

### 6. LLM-Based Response Generation

The retrieved context and the user's question are passed to the Groq API using LangChain's `ChatGroq` integration.

**LLM:** `openai/gpt-oss-20b`

The model uses the retrieved context to generate a response. It is instructed to indicate when the requested information is not available in the provided documents.

### 7. Streamlit Interface

A lightweight Streamlit frontend provides a simple interface where users can enter questions and view the generated responses.

The frontend connects to the RAG pipeline implemented in `notebook/main.py`.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| RAG Framework | LangChain |
| Document Loading | PyPDFLoader |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Framework | Sentence Transformers |
| Vector Database | ChromaDB |
| LLM Provider | Groq |
| Language Model | openai/gpt-oss-20b |
| Frontend | Streamlit |
| Environment Management | uv |

## Getting Started

### Prerequisites

- Python 3.10 or later
- uv package manager
- Groq API key

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

Navigate into the project directory:

```bash
cd Rag
```

### 2. Create a Virtual Environment

```bash
uv venv
```

Activate the environment:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

If the project includes `pyproject.toml` with the required dependencies:

```bash
uv sync
```

Alternatively, install the dependencies individually through uv:

```bash
uv add streamlit langchain langchain-community langchain-text-splitters langchain-groq chromadb sentence-transformers python-dotenv pypdf numpy
```

### 4. Configure the Groq API Key

Create a `.env` file in the root directory of the project.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your actual API key.

Never commit your `.env` file or expose your API key in a public repository.

### 5. Run the Application

From the root directory of the project, execute:

```bash
uv run streamlit run frontend/streamlit_frontend.py
```

Streamlit will launch the application in your default browser.

## Extending the Knowledge Base

The knowledge base can be expanded by adding more relevant documents to the `data` directory.

For example, users can add technical documentation, research papers, tutorials, programming references and other domain-specific resources.

Adding more relevant documents allows the system to retrieve information from a broader collection of sources.

**Note:** The current Streamlit RAG pipeline indexes PDF documents. The TXT, CSV and SQL document-processing examples in `doc.ipynb` demonstrate additional ingestion approaches, but their loaders need to be integrated into the main pipeline before those formats can be queried through the application.

When new documents are added, the vector database needs to be updated or rebuilt so that the new content becomes available for retrieval.

## Learning Objectives

This project was developed as a practical exploration of the core components involved in building a RAG application.

Through its implementation, the project covers:

- Understanding document ingestion and preprocessing.
- Working with LangChain document structures.
- Implementing text chunking and overlap strategies.
- Generating semantic embeddings using Sentence Transformers.
- Storing and retrieving vector embeddings using ChromaDB.
- Understanding semantic similarity search.
- Connecting retrieved context with an LLM.
- Building a simple interactive application using Streamlit.

## Future Improvements

Potential improvements to the application include:

- Integrating additional document formats such as TXT, CSV and SQL into the main ingestion pipeline.
- Supporting document uploads directly through the interface.
- Displaying retrieved source documents alongside generated answers.
- Improving document management and incremental indexing.
- Adding retrieval evaluation to measure the relevance of retrieved chunks.
- Exploring different embedding models and retrieval strategies.

## Acknowledgements

This project was developed as a hands-on implementation of the concepts involved in Retrieval-Augmented Generation, with the objective of understanding how document processing, semantic search, vector databases and Large Language Models work together in a practical application.