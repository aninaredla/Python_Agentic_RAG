import os, time, gc, csv
import fitz
from markitdown import MarkItDown
from pdf2image import convert_from_path
import pytesseract
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


# === Config ===
PDF_DIR = "rag_pdfs"
CHUNK_SIZE, CHUNK_OVERLAP = 2000, 200
EMBED_MODEL_ID = "intfloat/multilingual-e5-small"
COLLECTION_NAME = "ILO_documents_chroma"
BATCH_SIZE = 1000
INGESTION_LOG_FILE = COLLECTION_NAME + "_ingested_files.csv"
CHROMA_DB_DIR = "./ILO_documents_chroma"


def get_pdf_files(directory):
    return [os.path.join(directory, f) for f in os.listdir(directory) if f.lower().endswith(".pdf")]


def initialize_ingestion_log():
    """Initialize the ingestion log CSV file if it doesn't exist"""
    if not os.path.exists(INGESTION_LOG_FILE):
        print(f"📝 Creating ingestion log file: {INGESTION_LOG_FILE}")
        with open(INGESTION_LOG_FILE, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "chunk_size", "chunk_overlap", "embed_model", "collection_name"])
    else:
        print(f"📋 Ingestion log file found: {INGESTION_LOG_FILE}")


def is_file_ingested(filename):
    """Check if a file has already been ingested with current parameters"""
    if not os.path.exists(INGESTION_LOG_FILE):
        return False
    
    target_record = f"{filename},{CHUNK_SIZE},{CHUNK_OVERLAP},{EMBED_MODEL_ID},{COLLECTION_NAME}"
    
    with open(INGESTION_LOG_FILE, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row:
                current_record = ",".join(row)
                if current_record == target_record:
                    return True
    return False


def log_ingested_file(filename):
    """Add a file record to the ingestion log after successful ingestion"""
    with open(INGESTION_LOG_FILE, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([filename, CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL_ID, COLLECTION_NAME])
    print(f"  ✅ Logged ingestion: {filename}")


def extract_pdf_metadata(file_path):
    """Extract metadata from PDF using PyMuPDF (fitz)"""
    try:
        doc = fitz.open(file_path)
        metadata = doc.metadata
        doc.close()
        
        return {
            "filename": os.path.basename(file_path),
            "title": metadata.get("title", ""),
            "author": metadata.get("author", ""),
            "subject": metadata.get("subject", ""),
            "creationDate": metadata.get("creationDate", ""),
            "modDate": metadata.get("modDate", ""),
        }
    except Exception as e:
        print(f"⚠️ Metadata extraction failed: {e}")
        return {
            "filename": os.path.basename(file_path),
            "title": "",
            "author": "",
            "subject": "",
            "creationDate": "",
            "modDate": "",
        }


def load_document(file_path):
    """Load document using MarkItDown or fallback to OCR"""
    print(f"📄 Loading document: {os.path.basename(file_path)}")
    try:
        text = MarkItDown().convert(file_path).text_content.strip()
        if not text or (len(text) > 50 and text.count(" ") / len(text) < 0.05):
            raise ValueError("Bad extraction, fallback to OCR")
    except Exception:
        print("⚠️ MarkItDown failed, using OCR...")
        images = convert_from_path(file_path)
        text = "\n".join(pytesseract.image_to_string(img) for img in images)
    
    metadata = extract_pdf_metadata(file_path)
    metadata["source"] = os.path.basename(file_path)
    
    return [Document(page_content=text, metadata=metadata)]


def chunk_document(splitter, document):
    """Split document into chunks"""
    chunks = splitter.split_documents(document)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_number"] = i + 1
    return chunks


def generate_embeddings_for_file(chunks, embedding_model):
    """Generate embeddings for chunks from a single file"""
    print(f"  🧠 Generating embeddings for {len(chunks)} chunks...")
    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    ids = [f"{c.metadata['source']}:{i+1}" for i, c in enumerate(chunks)]
    embeddings = [embedding_model.encode(c.page_content).tolist() for c in chunks]
    return texts, metadatas, ids, embeddings


def upload_batch_to_chroma(collection, texts, metadatas, ids, embeddings):
    """Upload accumulated batch to ChromaDB and clear memory"""
    if not texts:
        return 0
    
    print(f"🚀 Uploading batch of {len(texts)} chunks to ChromaDB...")
    start = time.time()
    
    # ChromaDB expects documents, metadatas, ids, and embeddings
    collection.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids,
        embeddings=embeddings
    )
    
    elapsed = time.time() - start
    print(f"✅ Batch uploaded in {elapsed:.1f}s")
    num_texts = len(texts)
    
    del texts, metadatas, ids, embeddings
    gc.collect()
    
    return num_texts


def process_file(file_path, splitter, embedding_model):
    """Process a single file: load → chunk → embed"""
    doc = load_document(file_path)
    chunks = chunk_document(splitter, doc)
    print(f"  ✂️ Created {len(chunks)} chunks")
    
    texts, metadatas, ids, embeddings = generate_embeddings_for_file(chunks, embedding_model)
    
    del doc, chunks
    gc.collect()
    
    return texts, metadatas, ids, embeddings


def create_collection(client, interactive=True):
    """Create ChromaDB collection and handle CSV log synchronization"""
    try:
        # Check if collection exists
        existing_collections = [col.name for col in client.list_collections()]
        collection_exists = COLLECTION_NAME in existing_collections
        
        if collection_exists:
            if interactive:
                choice = input(f"⚠️ Collection '{COLLECTION_NAME}' exists. Re-create? (y/n): ").strip().lower()
                if choice != "y":
                    print("✅ Using existing collection. Will skip already-ingested files.")
                    return client.get_collection(name=COLLECTION_NAME)
            else:
                # Non-interactive mode: always use existing collection
                print("✅ Using existing collection. Will skip already-ingested files.")
                return client.get_collection(name=COLLECTION_NAME)
            
            print("🗑️ Dropping existing collection...")
            client.delete_collection(name=COLLECTION_NAME)
            
            if os.path.exists(INGESTION_LOG_FILE):
                print(f"🗑️ Deleting ingestion log file: {INGESTION_LOG_FILE}")
                os.remove(INGESTION_LOG_FILE)
                print("   (All files will be re-ingested)")

        print("🏗️ Creating new collection...")
        # ChromaDB uses cosine distance by default
        collection = client.create_collection(
            name=COLLECTION_NAME,
            metadata={"description": "ILO test documents", "hnsw:space": "cosine"}
        )
        return collection
        
    except Exception as e:
        print(f"❌ Error creating collection: {e}")
        raise


def run_ingestion(progress_callback=None, interactive=True):
    """
    Main ingestion function that can be called from terminal or Streamlit.
    
    Args:
        progress_callback: Optional function to report progress (for Streamlit UI)
                          Signature: callback(message: str, progress: float)
        interactive: Whether to prompt for user input (True for terminal, False for Streamlit)
    
    Returns:
        dict: Summary statistics of the ingestion process
    """
    def report_progress(message, progress=None):
        """Helper to report progress"""
        print(message)
        if progress_callback:
            progress_callback(message, progress)
    
    # Initialize models once
    report_progress("🔧 Initializing models...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    embedding_model = SentenceTransformer(EMBED_MODEL_ID)
    
    # Initialize ingestion log
    initialize_ingestion_log()
    
    # Get PDF files
    pdf_files = get_pdf_files(PDF_DIR)
    if not pdf_files:
        report_progress(f"❌ No PDFs found in {PDF_DIR}")
        return {"success": False, "error": "No PDF files found"}
    report_progress(f"📚 Found {len(pdf_files)} PDF files")
    
    # Connect to ChromaDB
    report_progress("🔌 Connecting to ChromaDB...")
    try:
        client = chromadb.PersistentClient(
            path=CHROMA_DB_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
        report_progress("✅ Connected to ChromaDB")
    except Exception as e:
        report_progress(f"❌ Failed to connect to ChromaDB: {e}")
        return {"success": False, "error": f"ChromaDB connection failed: {e}"}
    
    # Create collection
    try:
        collection = create_collection(client, interactive=interactive)
    except Exception as e:
        report_progress(f"❌ Failed to create/load collection: {e}")
        return {"success": False, "error": f"Collection error: {e}"}
    
    # Accumulation buffers
    acc_texts, acc_metadatas, acc_ids, acc_embeddings = [], [], [], []
    total_uploaded = 0
    files_processed = 0
    files_skipped = 0
    
    # Process files one by one
    for idx, file_path in enumerate(pdf_files, 1):
        filename = os.path.basename(file_path)
        progress = idx / len(pdf_files)
        report_progress(f"[{idx}/{len(pdf_files)}] Checking: {filename}", progress)
        
        # Check if file is already ingested
        if is_file_ingested(filename):
            report_progress(f"  ⏭️  Already ingested, skipping...")
            files_skipped += 1
            continue
        
        report_progress(f"  ▶️  Processing new file...")
        
        try:
            # Process single file
            texts, metadatas, ids, embeddings = process_file(file_path, splitter, embedding_model)
            
            # Accumulate chunks
            acc_texts.extend(texts)
            acc_metadatas.extend(metadatas)
            acc_ids.extend(ids)
            acc_embeddings.extend(embeddings)
            
            del texts, metadatas, ids, embeddings
            gc.collect()
            
            report_progress(f"  📊 Accumulated chunks: {len(acc_texts)}")
            
            # Upload if we've exceeded the batch size
            if len(acc_texts) >= BATCH_SIZE:
                uploaded = upload_batch_to_chroma(collection, acc_texts, acc_metadatas, 
                                                  acc_ids, acc_embeddings)
                total_uploaded += uploaded
                
                acc_texts, acc_metadatas, acc_ids, acc_embeddings = [], [], [], []
                gc.collect()
                report_progress(f"  💾 Total uploaded so far: {total_uploaded}")
            
            # Log successful ingestion
            log_ingested_file(filename)
            files_processed += 1
                
        except Exception as e:
            report_progress(f"❌ Error processing {file_path}: {e}")
            continue
    
    # Upload any remaining chunks
    if acc_texts:
        report_progress(f"📦 Uploading final batch of {len(acc_texts)} chunks...")
        uploaded = upload_batch_to_chroma(collection, acc_texts, acc_metadatas, 
                                          acc_ids, acc_embeddings)
        total_uploaded += uploaded
        
        del acc_texts, acc_metadatas, acc_ids, acc_embeddings
        gc.collect()
    
    # ChromaDB automatically indexes, no manual index creation needed
    if files_processed > 0:
        report_progress("✅ ChromaDB automatically indexes data - no manual indexing required")
    
    # Final summary
    summary = {
        "success": True,
        "files_processed": files_processed,
        "files_skipped": files_skipped,
        "total_chunks": total_uploaded,
        "collection_name": COLLECTION_NAME
    }
    
    report_progress(f"🎉 INGESTION COMPLETE")
    report_progress(f"   📈 Files processed: {files_processed}")
    report_progress(f"   ⏭️  Files skipped: {files_skipped}")
    report_progress(f"   📦 Total chunks uploaded: {total_uploaded}")
    report_progress(f"   🗄️  Collection: {COLLECTION_NAME}")
    
    return summary


def main():
    """Terminal entry point"""
    run_ingestion(progress_callback=None, interactive=True)


if __name__ == "__main__":
    main()