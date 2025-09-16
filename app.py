import streamlit as st
from backend import load_docs, split_docs, get_embeddings, get_vectorstore, get_rag_chain

st.set_page_config(page_title="🧠 RAG Chatbot with Groq", layout="wide")
st.title("📚 RAG Chatbot")

# Session state initialization
if "rag_chain" not in st.session_state:
    with st.spinner("🔧 Setting up RAG pipeline..."):
        try:
            docs = load_docs("docs")
            chunks = split_docs(docs)
            embeddings = get_embeddings()
            vectorstore = get_vectorstore(chunks, embeddings)
            st.session_state.rag_chain = get_rag_chain(vectorstore)
        except Exception as e:
            st.error(f"❌ Failed to set up RAG: {e}")
            st.stop()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Chat History UI (display before input)
for role, message in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(message)

# User Input
user_input = st.chat_input("💬 Ask a question about your documents...")

if user_input:
    try:
        # Use invoke instead of deprecated run method
        response = st.session_state.rag_chain.invoke({"question": user_input})
        
        # Extract the answer from the response
        answer = response.get("answer", "No answer found")
        
        st.session_state.chat_history.append(("user", user_input))
        st.session_state.chat_history.append(("assistant", answer))
        
        # Rerun to update the chat display
        st.rerun()
        
    except Exception as e:
        st.error(f"❌ Error generating response: {e}")