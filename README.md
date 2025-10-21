# Agentic RAG Pipeline

## Project Goal
- Build a Retrieval-Augmented Generation (RAG) pipeline that can ingest documents, generate embeddings, store them in a vector database, and answer user queries using LLMs.
- Evaluate different frameworks and models for document loading, chunking, embedding, retrieval, and response generation, with a focus on balancing performance, latency, and scalability.

## Pipeline Summary
The RAG pipeline handles PDF files of multiple languages, supports dynamic ingestion of new files, and provides a chatbot interface for user queries. Key stages of the pipeline include:

- **Document Loaders:**  
  - Current: `markitdown` + OCR fallback + `fitz` for metadata extraction.  
  - Benefits: Fast loading, OCR handles complex PDFs, `fitz` extracts detailed metadata.  
  - Drawbacks: No image extraction, poor table extraction.  

- **Document Chunkers:**  
  - Current: LangChain `RecursiveCharacterTextSplitter` (2000-character size, 200-character overlap).  
  - Benefits: Simple and fast; balances latency with fewer chunks.  
  - Drawbacks: No context preservation, tables may be sliced.  

- **Embedding Models:**  
  - Current: HuggingFace multilingual-e5-small (512-token, 384-dimensional vectors).  
  - Benefits: Multilingual support, handles 512-token chunks (high input for most open source embedding models).  
  - Drawbacks: Slower compared to other open-source models.  

- **LLMs for Response Generation:**  
  - Current: Gemini 2.5 Flash, Gemini 2.0 Flash Lite.  
  - Benefits: Low latency, easy integration with LangGraph.  
  - Drawbacks: Limited context window and rate limits.  

- **Vector Databases:**  
  - Current: ChromaDB.  
  - Benefits: Low latency, lightweight, easy to test.  
  - Drawbacks: Not scalable for production-level applications.  

- **Query-Answer History Caching:**  
  - Current: MongoDB + TF-IDF keyword similarity.  
  - Benefits: Lightweight, easy to implement.  
  - Drawbacks: TF-IDF doesn’t capture nuanced queries.

- **Chatbot Interface:**  
  - Current: Python Streamlit.  
  - Benefits: Easy to implement.  
  - Drawbacks: Limited state management.  

- **Intent Classification:**  
  - Current: LLM-based classification into 3 categories using engineered prompts.  
  - Benefits: Captures nuances between ILO and general questions.  
  - Drawbacks: Additional LLM call increases latency.

- **Retry Mechanism:**  
  - Current: LLM rephrases user query using chunk keywords to improve results.  
  - Benefits: Keywords from chunks improve query quality.  
  - Drawbacks: Bad chunks may worsen the query; additional LLM call increases latency.

- **Dynamic Ingestion:**  
  - Current: Users upload files to a directory and manually trigger ingestion.  
  - Benefits: Consistent ingestion with existing scripts.  
  - Drawbacks: Manual trigger required.  

---

## Skills Used
- Python programming for building the pipeline and chatbot interface.
- Document processing using `markitdown`, OCR, and `fitz`.
- Text chunking and embedding generation with LangChain and HuggingFace models.
- Vector storage and retrieval using ChromaDB.
- Query-answer history management using MongoDB.
- LLM integration for response generation and intent classification.
- Streamlit for interactive chatbot interface.

## Technical Skills
- Leveraged Python libraries including `langchain`, `langgraph`, `chromadb`, `sentence-transformers`, and `streamlit`.
- Implemented multilingual embeddings with HuggingFace Transformers.
- LLM integration using Gemini APIs.
- Basic MongoDB operations for caching and retrieval.
- Document processing with OCR and PDF metadata extraction.

## Real-World Impact
This RAG pipeline demonstrates how retrieval-augmented systems can be built and tested on a single-laptop setup with multilingual document support. It balances **performance, latency, and accuracy** while providing a framework that can be scaled in the future for larger datasets, more advanced embeddings, and larger LLMs.

## Future Improvements
- Batch processing for ingestion to handle larger volumes.
- Embedding models supporting larger token inputs.
- LLMs with larger context windows for improved response quality.
- Handling of statistical tables and images during document loading.
- Improved UI for reduced latency and better state management.

## Visualization / Interface Descriptions
- Streamlit interface allows users to upload documents, ask questions, and see responses.
- Chatbot displays retrieval history and intents, enabling easy debugging and evaluation.
- Logs show which chunks and embeddings were used for each response.

## Considerations for Adding to this code
- The `.env` file will need to be manually created on the local system with relevant password information.
- The `virtual environment` (venv) and `__pycache__` folders will need to be manually created on the local system.
