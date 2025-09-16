# Simple RAG-Chatbot

A Streamlit-powered Retrieval-Augmented Generation (RAG) chatbot that leverages Groq's Llama-3 model to answer questions based on your own PDF documents.

## Features

- **Conversational RAG:** Combines retrieval from your documents with powerful LLM-based reasoning.
- **PDF Support:** Upload and query any PDF files placed in the `docs/` folder.
- **Fast & Scalable:** Uses Groq's Llama-3.3-70b-versatile model for high-quality, low-latency responses.
- **Memory:** Maintains chat history for context-aware conversations.
- **Open Source Embeddings:** Uses HuggingFace's `all-MiniLM-L6-v2` for free, local embeddings.
- **Vector Search:** Efficient document retrieval with FAISS.

## Project Structure

```
.
├── app.py                  # Streamlit UI
├── backend.py              # RAG pipeline and utility functions
├── requirements.txt        # Python dependencies
├── .env                    # API keys and environment variables
└── docs/                   # Place your PDF files here
    └── abcd.pdf
```

## Getting Started

### 1. Clone the Repository

```sh
git clone <https://github.com/Dhru3/Simple-RAG-Bot.git>
cd RAGmodelBot
```

### 2. Install Dependencies

```sh
pip install -r requirements.txt
```

### 3. Set Up Environment Variables

Create a `.env` file in the root directory (already present in this repo). Add your API keys:

```
GROQ_API_KEY=your_groq_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langchain_api_key
```

### 4. Add Your Documents

Place your PDF files inside the `docs/` folder.

### 5. Run the App

```sh
streamlit run app.py
```

## Usage

- Ask questions about the content of your PDFs.
- The chatbot will retrieve relevant information and generate answers using Groq's Llama-3 model.

## Requirements

- Python 3.8+
- See [requirements.txt](requirements.txt) for all dependencies.

---

*Built with ❤️ by Dhruti Purushotham*
