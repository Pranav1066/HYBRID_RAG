import os
import tempfile

import streamlit as st
from google.genai.errors import ClientError

from chunker import chunk_text
from embedder import get_embeddings
from generator import generate_answer
from loader import load_pdf
from reranker import rerank
from retriever import retrieve
from vectorstore import VectorStore


st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="📄",
    layout="wide",
)


def init_state():
    st.session_state.setdefault("vectorstore", None)
    st.session_state.setdefault("active_file", None)
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("last_context", [])


def handle_genai_error(exc):
    status_code = getattr(exc, "status_code", 500)
    if status_code == 429:
        st.error("Gemini API quota exceeded. Wait about a minute and try again.")
        return

    st.error(str(exc))


def build_vectorstore_from_upload(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1] or ".pdf"
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        text = load_pdf(temp_path)
        chunks = chunk_text(text)
        embeddings = get_embeddings(chunks)

        if not embeddings:
            raise ValueError("No embeddings were generated from the uploaded PDF.")

        vectorstore = VectorStore(dim=len(embeddings[0]))
        vectorstore.add(embeddings, chunks)
        return vectorstore, len(chunks)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def answer_query(query):
    retrieved_docs = retrieve(query, st.session_state.vectorstore, k=10)
    best_docs = rerank(query, retrieved_docs, top_k=3)
    answer = generate_answer(query, best_docs)
    return answer, best_docs


init_state()

st.title("RAG PDF Assistant")
st.caption("Upload one PDF, build a local RAG index, and ask questions against it.")

with st.sidebar:
    st.subheader("Document")
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file is not None:
        replace_label = "Process PDF"
        if st.session_state.active_file == uploaded_file.name:
            replace_label = "Reprocess PDF"

        if st.button(replace_label, use_container_width=True):
            with st.spinner("Processing PDF and building the vector store..."):
                try:
                    vectorstore, chunk_count = build_vectorstore_from_upload(uploaded_file)
                    st.session_state.vectorstore = vectorstore
                    st.session_state.active_file = uploaded_file.name
                    st.session_state.chat_history = []
                    st.session_state.last_context = []
                    st.success(f"Processed {uploaded_file.name} into {chunk_count} chunks.")
                except ClientError as exc:
                    handle_genai_error(exc)
                except Exception as exc:
                    st.error(str(exc))

    if st.session_state.active_file:
        st.info(f"Active PDF: {st.session_state.active_file}")

    if st.button("Clear Session", use_container_width=True):
        st.session_state.vectorstore = None
        st.session_state.active_file = None
        st.session_state.chat_history = []
        st.session_state.last_context = []
        st.rerun()

left_col, right_col = st.columns([2, 1])

with left_col:
    for item in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            st.write(item["answer"])

    query = st.chat_input("Ask a question about the uploaded PDF")

    if query:
        if st.session_state.vectorstore is None:
            st.error("Upload and process a PDF before asking questions.")
        else:
            with st.chat_message("user"):
                st.write(query)

            with st.chat_message("assistant"):
                with st.spinner("Searching and generating answer..."):
                    try:
                        answer, context = answer_query(query)
                        st.write(answer)
                        st.session_state.chat_history.append(
                            {"question": query, "answer": answer}
                        )
                        st.session_state.last_context = context
                    except ClientError as exc:
                        handle_genai_error(exc)
                    except Exception as exc:
                        st.error(str(exc))

with right_col:
    st.subheader("Retrieved Context")
    if st.session_state.last_context:
        for idx, chunk in enumerate(st.session_state.last_context, start=1):
            with st.expander(f"Chunk {idx}", expanded=(idx == 1)):
                st.write(chunk)
    else:
        st.caption("The top reranked chunks will appear here after you ask a question.")

    st.subheader("Question Tips")
    st.write("Ask using exact section names or phrases from the PDF for better retrieval.")
    st.write("Examples: `What is backpropagation?`, `What are GANs?`, `What is batch normalization?`")
