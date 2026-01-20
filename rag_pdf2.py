import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from bs4 import BeautifulSoup


# Langchain imports
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_community.document_loaders import WebBaseLoader
from langchain_community.chat_message_histories import ChatMessageHistory

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()
st.set_page_config(page_title="News Article Q&A with Groq", layout="wide")
st.title("News Article Q&A with Groq")

# Sidebar Controls 
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Groq API Key", type="password")
    st.caption("Upload your news article -> Ask Questions about it!")

if not api_key:
    st.warning("Please enter your Groq API Key in the sidebar.")
    st.stop()

# LLM + Embeddings 
llm = ChatGroq(groq_api_key=api_key, model_name="moonshotai/kimi-k2-instruct-0905")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Upload PDFS
news_urls = st.text_area("Enter News Article URLs (one per line):").splitlines()

if news_urls:
    for url in news_urls:
        if not url.startswith(("http://", "https://")):
           st.warning("Please enter valid URLs starting with http:// or https://")
           st.stop()

# Load Documents
loader = WebBaseLoader(news_urls)
docs = loader.load()

if not docs:
    st.warning("No documents were loaded. Please check the URLs and try again.")
    st.stop()
# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200
)
splits = text_splitter.split_documents(docs)
if not splits:
    st.error("Documents were loaded. No text chunks were created.")
    st.stop()

# Cache Vectorstore
@st.cache_resource
def get_vectorstore(splits):
    return Chroma.from_documents(splits, embeddings, persist_directory="chroma_db")

vectorstore = get_vectorstore(splits)
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":3})

# Debug : show how many chunks were embedded
st.sidebar.write(f"**Number of document chunks:** {len(splits)}")

# History aware retriever
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that provides contextually relevant information based on the conversion history."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])
history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

# QA chain with context injection
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an assistant that helps users find information from news articles.{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
qa_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

# Session state
if "chat_history" not in st.session_state:
    st.session_state.chathistory = {}

def get_history(session_id: str):
    if session_id not in st.session_state.chathistory:
        st.session_state.chathistory[session_id] = ChatMessageHistory()
    return st.session_state.chathistory[session_id]

conversational_rag = RunnableWithMessageHistory(
    rag_chain,
    get_history,
    input_messages_key = "input",
    history_messages_key = "chat_history",
    output_messages_key = "answer",
)
# Chat UI
session_id = st.text_input("Enter a session ID", value="default_session")
user_q = st.chat_input("Ask your question here...")
 
if user_q:
    history = get_history(session_id)
    result = conversational_rag.invoke(
        {"input": user_q}, config={"configurable": {"session_id": session_id}}
    )
    st.chat_message("user").write(user_q)
    st.chat_message("assistant").write(result["answer"])

    # Debug : Show chat history in sidebar
    with st.sidebar.expander("Chat History"):
        for msg in history.messages:
            role = "User" if msg.type == "human" else "Assistant"
    st.write(f"**{role}:** {msg.content}")
    # Debug : Show retrieved docs
    if "context" in result:
        with st.expander("Retrieved Chunks"):
            for doc in result["context"]:
                st.write(f"{doc.metadata.get('source_file', 'Unknown')}")
                st.write(doc.page_content[:300] + "...")
    
    # show full chat history
    with st.expander(" Chat history"):
        for msg in history.messages:
            role = getattr(msg, "role", msg.type).title()
            st.write(f"**(role):** {msg.content}")
