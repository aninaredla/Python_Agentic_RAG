# ─── Standard Library ────────────────────────────────────────────────────────────
import os
# import shutil
import string
from pathlib import Path
from urllib.parse import quote_plus

# ─── Third-Party Libraries ───────────────────────────────────────────────────────
import chromadb
from chromadb.config import Settings
import nltk
import streamlit as st
from dotenv import load_dotenv, find_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from pydantic import BaseModel, Field
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing_extensions import TypedDict

# ─── Typing / Type Hints ────────────────────────────────────────────────────────
from typing import Annotated, Literal

# ─── Local Modules ───────────────────────────────────────────────────────────────
from manual_ingestion_low_memory import PDF_DIR, COLLECTION_NAME, CHROMA_DB_DIR, run_ingestion

######################
####### CONFIG #######
######################

# Page configuration
st.set_page_config(page_title="ILO RAG Chatbot", page_icon="💼", layout="wide", initial_sidebar_state="expanded")

# Custom CSS
st.markdown(
    """
    <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 1rem;
        }
        .source-box {
            background-color: #f0f2f6;
            border-left: 4px solid #1f77b4;
            padding: 10px;
            margin: 10px 0;
            border-radius: 5px;
        }
        .upload-section {
            background-color: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin: 10px 0;
        }
        .stChatMessage {
            padding: 1rem;
        }
    </style>
    """, 
    unsafe_allow_html=True)

# Load Environment Variables
load_dotenv(find_dotenv())

# Ensure PDF_DIR exists
Path(PDF_DIR).mkdir(parents=True, exist_ok=True)

# Initialize session state
if "graph" not in st.session_state:
    st.session_state.graph = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "sources_history" not in st.session_state:
    st.session_state.sources_history = []
if "debug_info_history" not in st.session_state:
    st.session_state.debug_info_history = []
if "initialized" not in st.session_state:
    st.session_state.initialized = False
if "uploaded_files_list" not in st.session_state:
    st.session_state.uploaded_files_list = []
if "show_debug" not in st.session_state:
    st.session_state.show_debug = False

# Global Variables
TOP_K_RESULTS, MAX_RETRIES = 3, 3


@st.cache_resource
def initialize_models():
    """Initialize all models and connections (cached to avoid reloading)"""
    response_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", google_api_key=os.environ["GEMINI_API_KEY"],
        temperature=0, max_tokens=None, max_retries=2
    )
    fast_llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-lite", google_api_key=os.environ["GEMINI_API_KEY"],
        temperature=0, max_tokens=None, max_retries=2
    )
    
    embedding_model = SentenceTransformer("intfloat/multilingual-e5-small")
    
    # Connect to ChromaDB
    client = chromadb.PersistentClient( path=CHROMA_DB_DIR, settings=Settings(anonymized_telemetry=False))
    collection = client.get_collection(name=COLLECTION_NAME)
    
    password = os.environ.get("MONGODB_PASSWD")
    encoded_password = quote_plus(password)
    connection_string = f"mongodb+srv://anirudhn:{encoded_password}@testcluster.guuglxw.mongodb.net/?retryWrites=true&w=majority&appName=testCluster"
    chat_history_db = MongoClient(connection_string)["rag_db"]["chat_history_intent"]
    chat_history_db.create_index([("intent", 1)], background=True)
    
    return response_llm, fast_llm, embedding_model, collection, chat_history_db


################################
####### HELPER FUNCTIONS #######
################################

def preprocess_query(query):
    """Clean and lemmatize query text"""
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
    
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    q = query.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(lemmatizer.lemmatize(w) for w in q.split() if w not in stop_words and w.strip())


def retrieve_chunks(query, k, embedding_model, collection):
    """Retrieve top-k similar chunks from ChromaDB"""
    vector = embedding_model.encode(query).tolist()
    
    # ChromaDB query returns results with distances (cosine similarity)
    results = collection.query(
        query_embeddings=[vector],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )
    
    # Format results to match original structure
    chunks = []
    if results and results['ids'] and results['ids'][0]:
        for i in range(len(results['ids'][0])):
            chunks.append({
                "text": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "score": 1 - results['distances'][0][i]  # Convert distance to similarity score
            })
    
    return chunks


def format_sources(retrieved_chunks):
    """Format source metadata into readable string"""
    if not retrieved_chunks:
        return "No sources available."
    
    sources_list = []
    for idx, chunk in enumerate(retrieved_chunks, 1):
        metadata = chunk.get("metadata", {})
        filename = metadata.get("filename", "Unknown")
        title = metadata.get("title", "N/A") if metadata.get("title") else "N/A"
        author = metadata.get("author", "N/A") if metadata.get("author") else "N/A"
        subject = metadata.get("subject", "N/A") if metadata.get("subject") else "N/A"
        creation_date = metadata.get("creationDate", "N/A")
        
        source_str = f"**{idx}.** File: `{filename}` | Title: *{title}* | Author: *{author}* | Subject: *{subject}* | Date: *{creation_date}*"
        sources_list.append(source_str)
    
    return "\n\n".join(sources_list)


def find_cached_queries(query, chat_history_db, intent):
    """Find cached queries using TF-IDF similarity, filtered by intent"""
    q = query.lower().translate(str.maketrans('', '', string.punctuation))
    processed_query = preprocess_query(q)
    
    # Filter cached docs by intent before TF-IDF comparison
    cached_docs = list(chat_history_db.find(
        {"intent": intent},
        {"cached_question": 1, "cached_answer": 1, "_id": 0}
    ))
    
    if cached_docs:
        cached_queries = [doc["cached_question"] for doc in cached_docs]
        processed_cached = [preprocess_query(q) for q in cached_queries]
        tfidf = TfidfVectorizer()
        all_qs = [processed_query] + processed_cached
        tfidf_matrix = tfidf.fit_transform(all_qs)
        sims = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
        best_idx, best_score = sims.argmax(), sims.max()
        
        # Adjust threshold based on intent type
        threshold_map = {"ILO_query": 0.70, "general_query": 0.80, "not_query": 0.95}
        threshold = threshold_map.get(intent, 0.70)
        
        if best_score >= threshold:
            return {
                "cached_question": cached_docs[best_idx]["cached_question"],
                "cached_answer": cached_docs[best_idx]["cached_answer"],
                "cos_similarity": float(best_score)
            }
    
    return {"cached_question": "None", "cached_answer": "None", "cos_similarity": 0}


def get_existing_pdfs():
    """Get list of PDFs currently in PDF_DIR"""
    pdf_path = Path(PDF_DIR)
    if pdf_path.exists():
        return [f.name for f in pdf_path.glob("*.pdf")]
    return []


def save_uploaded_file(uploaded_file):
    """Save uploaded file to PDF_DIR"""
    try:
        pdf_path = Path(PDF_DIR)
        file_path = pdf_path / uploaded_file.name
        
        # Check if file already exists
        if file_path.exists():
            return False, f"File '{uploaded_file.name}' already exists."
        
        # Save file
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        return True, f"Successfully uploaded '{uploaded_file.name}'"
    except Exception as e:
        return False, f"Error uploading file: {str(e)}"


##############################################
########## LANGGRAPH IMPLEMENTATION ##########
##############################################

class LLM_Response(BaseModel):
    """LLM Response structure"""
    response: str | None
    bad_answer: int | None


class State(TypedDict):
    """Graph State structure"""
    messages: Annotated[list, add_messages]
    current_query: str | None
    is_cached: bool | None
    intent: str | None
    chunks: str | None
    sources: str | None
    response: LLM_Response | None
    retries_used: int | None


def find_cache(state: State, chat_history_db):
    """Find cached answers filtered by intent"""
    cached_query = find_cached_queries(state["current_query"], chat_history_db, state["intent"])
    
    if cached_query["cached_question"] == "None":
        return {"is_cached": False}
    else:
        cached_answer = cached_query["cached_answer"]
        return {
            "messages": [{"role": "assistant", "content": cached_answer}],
            "is_cached": True,
            "response": LLM_Response(response=cached_answer, bad_answer=0)
        }


class IntentClassifier(BaseModel):
    """Intent classification structure"""
    intent: Literal["not_query", "ILO_query", "general_query"] = Field(..., description="Classify user intent")


def classify_intent_agent(state: State, fast_llm):
    """Classify user intent"""
    if state['intent']:
        return {"intent": state['intent']}
    
    classifier_llm = fast_llm.with_structured_output(IntentClassifier)
    result = classifier_llm.invoke([
        {
            "role": "system",
            "content": """
            Classify the query into exactly one category. Return ONLY the category (not_query, ILO_query, general_query).
            **Categories:**
            1. Conversational Interaction (return not_query)
            - Casual greetings or small talk.
            - Examples: "Hi", "How are you?", "Good morning".

            2. ILO Knowledge Base Query (return ILO_query)
            - MUST satisfy at least 2 of these 3:
                a) Uses clear labor-related terms or their synonyms (e.g., labour, employment, wages, workers, unions, workplace, occupational safety, child labour, forced labour, international standards, ILO, social justice).
                b) Asks about systemic or international labor issues (not personal, company-specific, or local job/career advice).
            - Example: "What measures are being taken to prevent child labour?"

            3. All Other Information Requests (return general_query)
            - Anything not covered by 1 or 2.
            """
        },
        {"role": "user", "content": state["current_query"]}
    ])
    
    return {"intent": result.intent}


def not_query_agent(state: State, fast_llm):
    """Handle conversational queries"""
    messages = [
        {"role": "system", "content": "You are a friendly assistant. Respond naturally and conversationally."},
        {"role": "user", "content": state["current_query"]}
    ]
    reply = fast_llm.invoke(messages)
    return {"response": LLM_Response(response=reply.content, bad_answer=0)}


def general_query_agent(state: State, fast_llm):
    """Handle general queries"""
    messages = [
        {"role": "system", "content": "You are a useful assistant. Answer concisely with general knowledge."},
        {"role": "user", "content": state["current_query"]}
    ]
    reply = fast_llm.invoke(messages)
    return {"response": LLM_Response(response=reply.content, bad_answer=0)}


def ILO_query_agent(state: State, response_llm, embedding_model, collection):
    """Handle ILO-specific queries"""
    retrieved_chunks = retrieve_chunks(state["current_query"], TOP_K_RESULTS, embedding_model, collection)
    
    if not retrieved_chunks:
        return {
            "response": LLM_Response(response="The provided ILO reports do not contain information on this topic.", bad_answer=1),
            "sources": "No sources available."
        }
    
    structured_llm = response_llm.with_structured_output(LLM_Response)
    context_text = "\n\n".join([c["text"] for c in retrieved_chunks])
    sources_text = format_sources(retrieved_chunks)
    
    messages = [
        {
            "role": "system",
            "content": f"""
            You are an ILO expert. Based solely on the provided context, answer the user's question.
            If the context does not contain relevant info, set bad_answer=1 and response="The provided ILO reports do not contain information on this topic."
            If the context is relevant, set bad_answer=0 and give a concise answer.

            ### Context:
            {context_text}
            """
        },
        {"role": "user", "content": state["current_query"]}
    ]
    structured_response = structured_llm.invoke(messages)
    
    return {"chunks": context_text, "sources": sources_text, "response": structured_response}


def answer_quality_router(state: State):
    """Route based on answer quality"""
    if state["response"].bad_answer == 1:
        return {"next": "retry_mechanism_agent"}
    return {"next": "cache_query_agent"}


def cache_query_agent(state: State, chat_history_db):
    """Cache query and response for all intents (only good answers)"""
    if state["response"].bad_answer == 0:
        chat_history_db.insert_one({
            "cached_question": state["current_query"],
            "cached_answer": state["response"].response,
            "intent": state["intent"]
        })
    return {"messages": [{"role": "assistant", "content": state["response"].response}]}


def retry_mechanism_agent(state: State, fast_llm):
    """Retry mechanism for failed queries"""
    rephrase_messages = [
        {
            "role": "system",
            "content": f"""
            **Instructions:**
            - Extract key entities, locations, organizations, timeframes, and constraints from the user query.
            - Rewrite the query to be clearer and more specific while preserving original meaning.
            - If you find any useful keywords in the provided context, use them if they don't violate the previous 2 instructions.

            **User Query:** {state['current_query']}
            **Provided Context:** {state['chunks']}
            """
        },
        {"role": "user", "content": state["current_query"]}
    ]
    rephrased_query = fast_llm.invoke(rephrase_messages).content
    return {"current_query": rephrased_query, "retries_used": state["retries_used"] + 1}


def build_graph(response_llm, fast_llm, embedding_model, collection, chat_history_db):
    """Build the LangGraph workflow"""
    graph_builder = StateGraph(State)
    
    graph_builder.add_node("find_cache", lambda state: find_cache(state, chat_history_db))
    graph_builder.add_node("classify_intent_agent", lambda state: classify_intent_agent(state, fast_llm))
    graph_builder.add_node("not_query_agent", lambda state: not_query_agent(state, fast_llm))
    graph_builder.add_node("ILO_query_agent", lambda state: ILO_query_agent(state, response_llm, embedding_model, collection))
    graph_builder.add_node("general_query_agent", lambda state: general_query_agent(state, fast_llm))
    graph_builder.add_node("answer_quality_router", answer_quality_router)
    graph_builder.add_node("cache_query_agent", lambda state: cache_query_agent(state, chat_history_db))
    graph_builder.add_node("retry_mechanism_agent", lambda state: retry_mechanism_agent(state, fast_llm))
    
    graph_builder.add_edge(START, "classify_intent_agent")
    
    # All intents now go through cache lookup first
    graph_builder.add_conditional_edges(
        "classify_intent_agent",
        lambda state: state.get('intent'),
        {"not_query": "find_cache", "general_query": "find_cache", "ILO_query": "find_cache"}
    )
    
    # Route from cache based on cache hit and intent
    def route_from_cache(state):
        if state.get('is_cached'):
            return "END"
        intent = state.get('intent')
        return {"not_query": "not_query_agent", "general_query": "general_query_agent", "ILO_query": "ILO_query_agent"}[intent]
    
    graph_builder.add_conditional_edges(
        "find_cache",
        route_from_cache, 
        {"not_query_agent": "not_query_agent", "general_query_agent": "general_query_agent", "ILO_query_agent": "ILO_query_agent", "END": END})
    
    graph_builder.add_edge("not_query_agent", "answer_quality_router")
    graph_builder.add_edge("ILO_query_agent", "answer_quality_router")
    graph_builder.add_edge("general_query_agent", "answer_quality_router")
    graph_builder.add_conditional_edges(
        "answer_quality_router",
        lambda state: state.get("next"),
        {"retry_mechanism_agent": "retry_mechanism_agent", "cache_query_agent": "cache_query_agent"}
    )
    graph_builder.add_edge("cache_query_agent", END)
    graph_builder.add_conditional_edges(
        "retry_mechanism_agent",
        lambda state: state.get("retries_used"),
        {3: "cache_query_agent", 2: "find_cache", 1: "find_cache", 0: "find_cache"}
    )
    
    return graph_builder.compile()


#############################
######## STREAMLIT UI #######
#############################

def chat_tab():
    """Chat interface tab"""
    st.markdown('<p class="main-header">💼 ILO Knowledge Base Chatbot</p>', unsafe_allow_html=True)

    # --- CSS to lock chat input at bottom ---
    st.markdown(
        """
        <style>
        /* Fix chat input to bottom, offset by sidebar width */
        .stChatInput {
            position: fixed;
            bottom: 1rem;
            left: 20rem;              /* typical sidebar width (adjust as needed) */
            right: 2rem;
            width: auto;
            max-width: calc(100% - 22rem);
            z-index: 999;
            opacity: 0.97;            /* subtle transparency for aesthetics */
            backdrop-filter: blur(4px);
            box-shadow: 0 -2px 10px rgba(0,0,0,0.3);
            border-radius: 0.5rem;
        }

        /* Add bottom padding so last message isn't hidden */
        .block-container {
            padding-bottom: 7rem !important;
        }

        /* Handle small screens or collapsed sidebar */
        @media (max-width: 1000px) {
            .stChatInput {
                left: 1rem !important;
                right: 1rem !important;
                max-width: calc(100% - 2rem) !important;
            }
        }
        </style>
        """, 
        unsafe_allow_html=True)

    # --- Container for all chat messages ---
    chat_container = st.container()
    with chat_container:
        for idx, message in enumerate(st.session_state.chat_history):
            with st.chat_message(message["role"]):
                st.write(message["content"])

                if message["role"] == "assistant":
                    # Show sources if available
                    if idx < len(st.session_state.sources_history):
                        sources = st.session_state.sources_history[idx]
                        if sources and sources not in ["No sources retrieved.", "No sources available."]:
                            with st.expander("📚 View Sources"):
                                st.markdown(sources)

                    # Live debug info visibility based on checkbox
                    if st.session_state.get("show_debug", False) and idx < len(st.session_state.debug_info_history):
                        debug_info = st.session_state.debug_info_history[idx]
                        if debug_info:
                            with st.expander("🔍 Debug Information"):
                                st.json(debug_info)

    # --- Fixed chat input (always at bottom) ---
    user_input = st.chat_input("Ask a question about ILO documents...")

    if user_input:
        # Append user query
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        # Show user message immediately
        with st.chat_message("user"):
            st.write(user_input)

        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Generating Answer..."):
                forced_intent = "ILO_query" if st.session_state.get("force_ilo", False) else None
                state = {
                    "messages": [],
                    "current_query": user_input,
                    "is_cached": None,
                    "intent": forced_intent,
                    "chunks": None,
                    "sources": None,
                    "response": None,
                    "retries_used": 0
                }

                result = st.session_state.graph.invoke(state)
                response_text = result["response"].response if result["response"] else "No response generated."
                sources = result.get("sources", "No sources retrieved.")
                st.write(response_text)

                # Show sources
                if sources and sources not in ["No sources retrieved.", "No sources available."]:
                    with st.expander("📚 View Sources"):
                        st.markdown(sources)

                # Debug info collection
                debug_info = {
                    "Intent": result.get("intent"),
                    "Cached": result.get("is_cached"),
                    "Retries Used": result.get("retries_used"),
                    "Bad Answer": result["response"].bad_answer if result["response"] else None,
                    "Query": user_input
                }

                # Conditional debug info rendering
                if st.session_state.get("show_debug", False):
                    with st.expander("🔍 Debug Information"):
                        st.json(debug_info)

                # Update session history
                st.session_state.chat_history.append({"role": "assistant", "content": response_text})
                st.session_state.sources_history.append(sources)
                st.session_state.debug_info_history.append(debug_info)


def upload_tab():
    """PDF upload and management tab"""
    st.markdown('<p class="main-header">📤 Upload & Manage PDF Documents</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.subheader("📁 Upload New PDFs")
        st.info(f"📍 PDF Directory: `{PDF_DIR}`")
        
        uploaded_files = st.file_uploader(
            "Choose PDF files to upload",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload one or more PDF files to add to the knowledge base"
        )
        
        if uploaded_files:
            if st.button("Upload Files", type="primary"):
                success_count = 0
                error_count = 0
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Uploading {uploaded_file.name}...")
                    success, message = save_uploaded_file(uploaded_file)
                    
                    if success:
                        success_count += 1
                        st.success(message)
                    else:
                        error_count += 1
                        st.error(message)
                    
                    progress_bar.progress((idx + 1) / len(uploaded_files))
                
                status_text.text(f"✅ Upload complete: {success_count} succeeded, {error_count} failed")
                
                if success_count > 0:
                    st.warning("⚠️ Click 'Run Ingestion' below to index the new PDFs!")
                
                st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Ingestion trigger section
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.subheader("🔄 Run Document Ingestion")
        st.info("This will process any new PDFs and add them to the vector database. Already-ingested files will be skipped automatically.")
        
        if st.button("▶️ Run Ingestion", type="secondary", use_container_width=True):
            progress_bar = st.progress(0)
            status_container = st.container()
            
            def progress_callback(message, progress):
                """Update Streamlit UI with ingestion progress"""
                with status_container:
                    st.text(message)
                if progress is not None:
                    progress_bar.progress(progress)
            
            with st.spinner("Running ingestion process..."):
                try:
                    result = run_ingestion(progress_callback=progress_callback, interactive=False)
                    
                    if result["success"]:
                        st.success("Ingestion completed successfully!")
                        st.info(f"**Summary:**\n"
                               f"- Files processed: {result['files_processed']}\n"
                               f"- Files skipped: {result['files_skipped']}\n"
                               f"- Total chunks: {result['total_chunks']}\n"
                               f"- Collection: {result['collection_name']}")
                        
                        # Reload collection if new files were processed
                        if result['files_processed'] > 0:
                            st.warning("🔄 New documents added! Consider restarting the app to reload the collection.")
                    else:
                        st.error(f"❌ Ingestion failed: {result.get('error', 'Unknown error')}")
                        
                except Exception as e:
                    st.error(f"❌ Ingestion error: {str(e)}")
                    st.exception(e)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.subheader("📊 Upload Statistics")
        existing_pdfs = get_existing_pdfs()
        st.metric("Total PDFs", len(existing_pdfs))
        
        total_size = sum((Path(PDF_DIR) / f).stat().st_size for f in existing_pdfs if (Path(PDF_DIR) / f).exists())
        st.metric("Total Size", f"{total_size / (1024*1024):.2f} MB")
    
    st.divider()
    
    # Existing files section
    st.subheader("📚 Existing PDF Files")
    
    existing_pdfs = get_existing_pdfs()
    
    if not existing_pdfs:
        st.info("No PDF files found in the directory.")
    else:
        # Search/filter
        search_query = st.text_input("🔍 Search files", placeholder="Type to filter...")
        
        filtered_pdfs = [f for f in existing_pdfs if search_query.lower() in f.lower()] if search_query else existing_pdfs
        
        st.write(f"Showing {len(filtered_pdfs)} of {len(existing_pdfs)} files")
        
        # Display files in a table-like format
        for idx, filename in enumerate(filtered_pdfs):
            file_path = Path(PDF_DIR) / filename
            file_size = file_path.stat().st_size / 1024  # KB
            
            col_name, col_size = st.columns([3, 1])
            
            with col_name:
                st.write(f"📄 **{filename}**")
            
            with col_size:
                st.write(f"{file_size:.1f} KB")


def main():
    """Main Streamlit application"""
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.write("This chatbot can answer questions about information in International Labour Organization (ILO) documents.")
        
        st.header("📊 Settings")
        st.checkbox("Show debug info", key="show_debug", help="Display model intent, retries, and cache info.")
        st.checkbox("Force ILO Query", key="force_ilo", help="Treat all queries as ILO-related (skip intent classification).")
        
        st.header("🔄 Actions")
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.session_state.sources_history = []
            st.session_state.debug_info_history = []
            st.rerun()
        
        st.header("📈 Statistics")
        st.metric("Total Messages", len(st.session_state.chat_history))
        st.metric("PDF Files", len(get_existing_pdfs()))
    
    # Initialize models
    if not st.session_state.initialized:
        with st.spinner("🔄 Initializing models and connections..."):
            response_llm, fast_llm, embedding_model, collection, chat_history_db = initialize_models()
            st.session_state.graph = build_graph(response_llm, fast_llm, embedding_model, collection, chat_history_db)
            st.session_state.initialized = True
        st.success("✅ System initialized successfully!")
    
    # Create tabs
    tab1, tab2 = st.tabs(["💬 Chat", "📤 Upload PDFs"])
    
    with tab1:
        chat_tab()
    
    with tab2:
        upload_tab()


if __name__ == "__main__":
    main()