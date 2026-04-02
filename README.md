# HYBRID_RAG

Hybrid Retrieval-Augmented Generation app for chatting with a PDF using a Streamlit UI and a FastAPI backend. The retrieval stack combines semantic search with keyword search, reranks the results, and asks Gemini to answer only from the retrieved context.

## Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit UI]
    A --> C[FastAPI API]

    B --> D[Upload PDF]
    C --> D
    D --> E[PDF Loader]
    E --> F[Chunker]
    F --> G[Gemini Embeddings]
    G --> H[Vector Store]

    subgraph H1[Hybrid Retrieval Layer]
        H --> I[FAISS Semantic Search]
        H --> J[BM25 Keyword Search]
        I --> K[Merged Candidates]
        J --> K
    end

    A --> L[Ask Question]
    L --> M[Query Embedding]
    M --> H1
    K --> N[Cross-Encoder Reranker]
    N --> O[Top Context Chunks]
    O --> P[Gemini Answer Generator]
    P --> Q[Grounded Answer + Retrieved Context]
    Q --> B
    Q --> C
```

## Features

- Upload a PDF and build a local in-memory index for question answering.
- Use Gemini embeddings for semantic retrieval.
- Combine FAISS vector search with BM25 keyword search for hybrid retrieval.
- Rerank retrieved chunks with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Generate answers constrained to the retrieved PDF context.
- Chat through a Streamlit interface and inspect the retrieved chunks side by side.
- Access the same pipeline through FastAPI endpoints.

## Screenshots

### Home UI

![Home UI](assets/screenshots/home.png)

### Add Your Best Shots

Drop your extra screenshots into `assets/screenshots/` and extend this section before the next push, for example:

```md
![Processed PDF](assets/screenshots/processed.png)
![Chat Result](assets/screenshots/chat.png)
```

## Project Structure

```text
.
+-- streamlit_app.py   # Streamlit UI
+-- main.py            # FastAPI app
+-- loader.py          # PDF text extraction
+-- chunker.py         # Text chunking
+-- embedder.py        # Gemini embeddings
+-- vectorstore.py     # FAISS + BM25 hybrid store
+-- retriever.py       # Retrieval logic
+-- reranker.py        # Cross-encoder reranking
+-- generator.py       # Gemini answer generation
+-- requirements.txt   # Python dependencies
```

## How To Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Add your API key

Copy `.env.example` to `.env` and add your key:

```env
GOOGLE_API_KEY=your_google_api_key_here
```

### 3. Run the Streamlit app

```bash
streamlit run streamlit_app.py
```

### 4. Run the FastAPI app

```bash
uvicorn main:app --reload
```

Then open:

- Streamlit: `http://localhost:8501`
- FastAPI: `http://127.0.0.1:8000`

## API Endpoints

- `GET /` : health check
- `POST /upload` : upload and process a PDF
- `POST /ask` : ask a question against the processed PDF

## Tech Stack

- Python
- Streamlit
- FastAPI
- Gemini API (`google-genai`)
- FAISS
- BM25 (`rank-bm25`)
- Sentence Transformers cross-encoder
- PyPDF
