# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a LangChain RAG (Retrieval-Augmented Generation) tutorial project that demonstrates how to build a question-answering system using vector embeddings and ChromaDB. The system loads markdown documents, creates embeddings using OpenAI, stores them in a vector database, and answers queries based on the retrieved context.

## Environment Setup

### Prerequisites

1. **MacOS users**: Install `onnxruntime` via conda before installing other dependencies:
   ```bash
   conda install onnxruntime -c conda-forge
   ```
   This is required for ChromaDB and avoids pip installation issues.

2. **Windows users**: Install Microsoft C++ Build Tools before installing dependencies. See: https://github.com/bycloudai/InstallVSBuildToolsWindows

### Installation

```bash
# Install main dependencies
pip install -r requirements.txt

# Install markdown dependencies
pip install "unstructured[md]"
```

### Environment Variables

Create a `.env` file in the project root with:
```
OPENAI_API_KEY=your_openai_api_key_here
```

## Common Commands

### Create/Update the Vector Database
```bash
python create_database.py
```
This loads documents from `data/books/` (markdown files), splits them into chunks, and stores embeddings in the `chroma/` directory.

### Query the Database
```bash
python query_data.py "Your question here"
```
Example:
```bash
python query_data.py "How does Alice meet the Mad Hatter?"
```

### Test Embeddings
```bash
python compare_embeddings.py
```
Utility script to demonstrate how embeddings work and compare similarity between words.

## Architecture

### Data Flow

1. **Document Loading** (`create_database.py`):
   - Loads markdown files from `DATA_PATH = "data/books"`
   - Uses `DirectoryLoader` with glob pattern `*.md`

2. **Text Splitting** (`create_database.py:split_text`):
   - Uses `RecursiveCharacterTextSplitter`
   - Chunk size: 300 characters
   - Chunk overlap: 100 characters
   - Preserves metadata including source file and start index

3. **Vector Storage** (`create_database.py:save_to_chroma`):
   - Clears existing ChromaDB if present (located at `CHROMA_PATH = "chroma"`)
   - Creates embeddings using OpenAI's embedding model
   - Persists to ChromaDB

4. **Querying** (`query_data.py`):
   - Loads ChromaDB from persistent directory
   - Performs similarity search with relevance scores (k=3 results)
   - Filters results with relevance threshold of 0.7
   - Constructs prompt with retrieved context
   - Uses ChatOpenAI to generate answer
   - Returns response with source citations

### Key Components

- **create_database.py**: Database creation pipeline
  - `load_documents()`: Loads markdown files
  - `split_text()`: Chunks documents
  - `save_to_chroma()`: Creates and persists vector store

- **query_data.py**: Query interface
  - Uses CLI argument parsing for query input
  - Implements RAG pattern with similarity search + LLM generation
  - Template-based prompting with context injection

- **compare_embeddings.py**: Embedding utility for testing and understanding vector representations

### Important Constants

- `CHROMA_PATH = "chroma"`: Vector database directory
- `DATA_PATH = "data/books"`: Source documents directory
- Relevance threshold: 0.7 (in `query_data.py:34`)
- Top-k results: 3 (in `query_data.py:33`)

## LangChain Module Updates

The codebase uses updated LangChain imports (not deprecated versions):
- `langchain_community.document_loaders` (not `langchain.document_loaders`)
- `langchain_openai` for embeddings and chat models (not `langchain.embeddings`)
