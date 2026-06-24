# DoubleX Chatbot - Intro to AI Assistant

A Retrieval-Augmented Generation (RAG) conversational assistant built using **LangChain**, **Google Gemini (gemini-2.0-flash)**, **Chroma DB**, and **Streamlit**. This application indexes an introductory AI course transcript and provides context-aware answers to student questions.

## Project Structure

* `app.py`: The main Streamlit web application. It handles document ingestion, token splitting, vectorstore management, and the streaming RAG chain.
* `main.py`: A lightweight script used to verify your Google Gemini API key integration and connectivity.
* `Intro_to_AI_Transcript.pdf`: *(Required)* The source PDF transcript containing the course material that the chatbot uses for answering questions.

## Features

- **Document Processing**: Uses `PyPDFLoader` and `TokenTextSplitter` to parse and chunk the course transcript.
- **Vector Ingestion & Persistence**: Embeds text chunks via `GoogleGenerativeAIEmbeddings` (`gemini-embedding-001`) and saves them locally in a Chroma vectorstore (`./intro-to-ai`) to prevent redundant rebuilds.
- **Advanced Retrieval**: Utilizes Maximal Marginal Relevance (MMR) retrieval (`k=1`, `lambda_mult=0.7`) to fetch relevant context while ensuring uniqueness.
- **Streaming UI**: Streamlit interface that streams responses token-by-token using `chain.stream()` for an optimized user experience.
- **Resource Caching**: Leverages `@st.cache_resource` across document loaders, embedding models, and RAG chains to keep performance quick and minimize API overhead.

## Prerequisites

Ensure you have Python 3.9+ installed along with a valid Google Gemini API key.

## Installation & Setup

1. **Clone or download** this repository to your local machine.

2. **Install the required packages**:
   ```bash
   pip install streamlit langchain langchain-community langchain-text-splitters langchain-core langchain-google-genai langchain-chroma pypdf python-dotenv