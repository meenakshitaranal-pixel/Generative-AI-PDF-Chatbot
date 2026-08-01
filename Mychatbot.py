import streamlit as st
from PyPDF2 import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_ollama import ChatOllama

st.header("📚 NoteBot")

with st.sidebar:
    st.title("My Notes")
    file = st.file_uploader("Upload notes PDF", type="pdf")

if file is not None:

    pdf = PdfReader(file)

    text = ""

    for page in pdf.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    chunks = splitter.split_text(text)

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    vector_store = FAISS.from_texts(chunks, embeddings)

    question = st.text_input("Type your question")

    if question:

        docs = vector_store.similarity_search(question)

        llm = ChatOllama(
            model="llama3.2",
            temperature=0
        )

        prompt = ChatPromptTemplate.from_template(
            """
You are a helpful tutor.

Answer the question only from the context below.

Context:
{context}

Question:
{input}
"""
        )

        chain = create_stuff_documents_chain(llm, prompt)

        response = chain.invoke(
            {
                "context": docs,
                "input": question
            }
        )

        st.write(response)