import sys
from pathlib import Path
import streamlit as st


BASE_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = BASE_DIR / "notebook"

sys.path.insert(0, str(NOTEBOOK_DIR))

from main import get_rag_response


st.title("RAG Knowledge Assistant")

st.write(
    "Ask questions about LLMs, RAG, NLP, "
    "Agentic AI, Machine Learning and Python."
)

question = st.chat_input("Ask your question...")

if question:

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner("Retrieving information..."):

            try:
                answer = get_rag_response(question)
                st.write(answer)

            except Exception as e:
                st.error(str(e))