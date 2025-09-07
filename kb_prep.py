# ```python
import os
import chromadb
import datetime
import uuid
import pdfplumber
from docx import Document
import pandas as pd
from PyPDF2 import PdfReader
import pytesseract
from PIL import Image
import io
import re
import torch
import warnings

# Suppress transformers FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning, module="transformers.tokenization_utils_base")

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Verify SentenceTransformer import
try:
    from sentence_transformers import SentenceTransformer
except ImportError as e:
    print(f"Failed to import SentenceTransformer: {e}")
    print("Ensure compatible versions: pip install torch==2.4.1+cu124 transformers==4.44.2 sentence-transformers==3.1.1")
    raise

# Verify CUDA availability
cuda_available = torch.cuda.is_available()
device = "cuda" if cuda_available else "cpu"
print(f"CUDA available: {cuda_available}")
if cuda_available:
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
print(f"Using device for embeddings: {device}")

# Initialize ChromaDB with cosine similarity
client = chromadb.PersistentClient(path="./chroma_db")
try:
    collections = client.list_collections()
    collection_names = [c.name for c in collections]
    print(f"Available collections before processing: {collection_names}")
    collection = client.get_or_create_collection(name="support_kb", metadata={"hnsw:space": "cosine"})
    print(f"Using collection: support_kb, Count: {collection.count()}")
except Exception as e:
    print(f"Error initializing ChromaDB client: {str(e)}")
    raise

# Embedding function (all-mpnet-base-v2)
try:
    embedder = SentenceTransformer('all-mpnet-base-v2', device=device)
except Exception as e:
    print(f"Error loading SentenceTransformer: {e}")
    raise

def is_garbled(text):
    """Check if text contains excessive non-alphanumeric characters."""
    if not text:
        return True
    non_alnum = len(re.findall(r'[^a-zA-Z0-9\s]', text))
    total_chars = len(text)
    return non_alnum / total_chars > 0.2

def chunk_text(text, chunk_size=500, overlap=100):
    """Chunk text with overlap for better context retention."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def extract_text_from_file(file_path):
    """Extract text from various file formats, including images via OCR and tables."""
    ext = os.path.splitext(file_path)[1].lower()
    content = ""
    try:
        if ext == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            print(f"Extracted text from {file_path} (TXT): {content[:200]}...")
        elif ext == '.pdf':
            try:
                with pdfplumber.open(file_path) as pdf:
                    for page in pdf.pages:
                        text = page.extract_text()
                        if text and not is_garbled(text):
                            content += text + "\n"
                        # NEW: Extract tables from PDF
                        tables = page.extract_tables()
                        for table in tables:
                            table_str = "\n".join(["\t".join(map(str, row)) for row in table])
                            content += "Table:\n" + table_str + "\n\n"
                        # NEW: Always attempt OCR on images in the page
                        if page.images:
                            for img in page.images:
                                img_data = img['stream'].get_data()
                                image = Image.open(io.BytesIO(img_data))
                                ocr_text = pytesseract.image_to_string(image)
                                if ocr_text and not is_garbled(ocr_text):
                                    content += "OCR from image:\n" + ocr_text + "\n"
                print(f"Extracted text from {file_path} (pdfplumber): {content[:200]}...")
                if not content.strip() or is_garbled(content):
                    with open(file_path, 'rb') as f:
                        pdf = PdfReader(f)
                        for page in pdf.pages:
                            text = page.extract_text()
                            if text and not is_garbled(text):
                                content += text + "\n"
                    print(f"Extracted text from {file_path} (PyPDF2): {content[:200]}...")
            except Exception as e:
                print(f"PDF processing error for {file_path}: {str(e)}")
        elif ext == '.docx':
            doc = Document(file_path)
            for para in doc.paragraphs:
                if not is_garbled(para.text):
                    content += para.text + "\n"
            # NEW: Extract tables from DOCX
            for table in doc.tables:
                for row in table.rows:
                    row_text = "\t".join([cell.text.strip() for cell in row.cells])
                    content += "Table row:\n" + row_text + "\n"
                content += "\n"
            print(f"Extracted text from {file_path} (DOCX): {content[:200]}...")
        elif ext in ['.csv', '.xlsx']:
            if ext == '.csv':
                df = pd.read_csv(file_path, encoding='utf-8', encoding_errors='ignore')
            else:
                df = pd.read_excel(file_path)
            content = df.to_string(index=False)
            print(f"Extracted text from {file_path} ({ext.upper()}): {content[:200]}...")
        # NEW: Support for direct image files via OCR
        elif ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            image = Image.open(file_path)
            ocr_text = pytesseract.image_to_string(image)
            if ocr_text and not is_garbled(ocr_text):
                content = "OCR from image:\n" + ocr_text
            print(f"Extracted text from {file_path} (Image OCR): {content[:200]}...")
        else:
            raise ValueError(f"Unsupported file format: {ext}")
        if not content.strip() or is_garbled(content):
            print(f"Warning: No valid text extracted from {file_path}")
            return ""
    except Exception as e:
        print(f"Error extracting text from {file_path}: {str(e)}")
        return ""
    return content

def upload_docs(file_paths, source="company_docs", client_id=str(uuid.uuid4())):
    """Process uploaded file paths and store embeddings."""
    try:
        for file_path in file_paths:
            content = extract_text_from_file(file_path)
            if not content.strip():
                print(f"Skipping {file_path}: No valid text extracted")
                continue
            chunks = chunk_text(content)
            valid_chunks = [chunk for chunk in chunks if not is_garbled(chunk)]
            if not valid_chunks:
                print(f"Skipping {file_path}: No valid chunks after filtering")
                continue
            print(f"Chunks for {file_path}: {len(valid_chunks)} valid chunks, first chunk: {valid_chunks[0][:200]}...")
            embeddings = embedder.encode(valid_chunks, convert_to_tensor=False, batch_size=16).tolist()
            metadata = [
                {
                    "source": source,
                    "file_name": os.path.basename(file_path),
                    "chunk_id": i,
                    "date": datetime.date.today().isoformat(),
                    "client_id": client_id
                } for i in range(len(valid_chunks))
            ]
            ids = [str(uuid.uuid4()) for _ in valid_chunks]
            collection.add(embeddings=embeddings, metadatas=metadata, ids=ids, documents=valid_chunks)
            print(f"Processed {file_path} with {len(valid_chunks)} chunks")
        print(f"Uploaded and embedded {len(file_paths)} docs. Collection count: {collection.count()}")
        return True
    except Exception as e:
        print(f"Error in upload_docs: {e}")
        return False

def process_directory(doc_dir="./documents"):
    """Process all supported files in a directory."""
    try:
        if not os.path.exists(doc_dir):
            os.makedirs(doc_dir)
        file_paths = [
            os.path.join(doc_dir, file_name)
            for file_name in os.listdir(doc_dir)
            # NEW: Added image extensions
            if file_name.endswith(('.txt', '.pdf', '.docx', '.csv', '.xlsx', '.jpg', '.jpeg', '.png', '.bmp', '.tiff'))
        ]
        if not file_paths:
            print(f"No supported files found in {doc_dir}")
            return
        success = upload_docs(file_paths)
        if success:
            print(f"All documents in directory processed and stored in Chroma DB. Collection count: {collection.count()}")
            collections = client.list_collections()
            print(f"Available collections after processing: {[c.name for c in collections]}")
    except Exception as e:
        print(f"Error in process_directory: {e}")
        raise

if __name__ == "__main__":
    process_directory()
# ```