from fastapi import FastAPI, HTTPException, UploadFile
from google.genai.errors import ClientError

from loader import load_pdf
from chunker import chunk_text
from embedder import get_embeddings
from vectorstore import VectorStore
from retriever import retrieve
from generator import generate_answer
from reranker import rerank

app = FastAPI()


vectorstore = None


def handle_genai_error(exc):
    status_code = getattr(exc, "status_code", 500)
    if status_code == 429:
        raise HTTPException(
            status_code=429,
            detail="Gemini API embedding quota exceeded. Wait about a minute and try again."
        ) from exc

    raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/")
def home():
    return {"message": "My RAG API is running!"}

@app.post("/upload")
async def upload_pdf(file: UploadFile):
    global vectorstore

    try:
        file_path = file.filename

        with open(file_path, "wb") as f:
            f.write(await file.read())

        text = load_pdf(file_path)
        chunks = chunk_text(text)
        embeddings = get_embeddings(chunks)

        if not embeddings:
            raise HTTPException(status_code=400, detail="No embeddings were generated from the PDF.")

        vectorstore = VectorStore(dim=len(embeddings[0]))
        vectorstore.add(embeddings, chunks)
    except ClientError as exc:
        handle_genai_error(exc)

    return {"message": "PDF processed successfully"}

@app.post("/ask")
async def ask_question(query: str):
    global vectorstore

    if vectorstore is None:
        raise HTTPException(status_code=400, detail="Upload a PDF before asking questions.")

    try:
        retrieved_docs = retrieve(query, vectorstore, k=10)
        best_docs = rerank(query, retrieved_docs, top_k=3)
        answer = generate_answer(query, best_docs)
    except ClientError as exc:
        handle_genai_error(exc)

    return {
        "answer": answer,
        "context": best_docs
    }
