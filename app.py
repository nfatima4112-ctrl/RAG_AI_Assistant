import streamlit as st
from dotenv import load_dotenv
import os
from pypdf import PdfReader
from langchain_groq import ChatGroq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="RAG AI Assistant")
st.title("📚 RAG AI Assistant")
st.write("Upload a PDF and ask questions about it.")

if not api_key:
    st.error("API key not found. Check your .env file.")
    st.stop()

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:
    reader = PdfReader(uploaded_file)

    # Create text chunks and keep original PDF page numbers
    chunks = []
    chunk_size = 150
    overlap = 30
    step = chunk_size - overlap

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()

        if not page_text or not page_text.strip():
            continue

        words = page_text.split()

        for start in range(0, len(words), step):
            chunk_text = " ".join(words[start:start + chunk_size])

            if chunk_text.strip():
                chunks.append({
                    "chunk_number": len(chunks) + 1,
                    "page_number": page_number,
                    "text": chunk_text
                })

    if not chunks:
        st.error("No readable text found in PDF.")
        st.stop()

    st.success("PDF uploaded successfully!")
    st.write("Total text chunks:", len(chunks))

    # Display chat history
    st.subheader("💬 Chat History")

    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):
            st.write(chat["answer"])
            st.caption("Source PDF pages: " + chat["pages"])

    question = st.text_input("Ask a question about your PDF:")

    if st.button("Get Answer"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            # Retrieve relevant chunks
            chunk_texts = [chunk["text"] for chunk in chunks]

            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform(chunk_texts)
            question_vector = vectorizer.transform([question])

            scores = cosine_similarity(
                question_vector, tfidf_matrix
            )[0]

            top_indices = scores.argsort()[-3:][::-1]

            retrieved_chunks = [
                chunks[i]
                for i in top_indices
                if scores[i] > 0
            ]

            if not retrieved_chunks:
                st.warning("No relevant information found in PDF.")
            else:
                context = "\n\n".join(
                    f"PDF page {chunk['page_number']}:\n{chunk['text']}"
                    for chunk in retrieved_chunks
                )

                # Generate answer using Groq
                llm = ChatGroq(
                    model="openai/gpt-oss-20b",
                    api_key=api_key
                )

                prompt = f"""
Answer using ONLY the following PDF information.
If the information is not available, say so.

PDF INFORMATION:
{context}

QUESTION:
{question}
"""

                response = llm.invoke(prompt)
                answer = response.content

                pages = ", ".join(
                    str(chunk["page_number"])
                    for chunk in retrieved_chunks
                )

                # Save question and answer to chat history
                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer,
                    "pages": pages
                })

                st.rerun()

    # Clear chat history
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

else:
    st.info("Please upload a PDF to start.")