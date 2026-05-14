import pickle
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


# --------- Step 1: Extract Text from PDF ---------

def extract_text_from_pdf(file_path):
    reader = PdfReader(file_path)
    full_text = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    return full_text


# --------- Step 2: Clean Text ---------

def clean_text(text):
    lines = text.split("\n")
    cleaned_lines = []

    for line in lines:
        if len(line.strip()) > 30:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# --------- Step 3: Chunk Text (Sliding Window) ---------

def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks


# --------- Step 4: Build Embeddings + FAISS Index ---------

if __name__ == "__main__":
    pdf_path = "test.pdf"

    print("Loading PDF...")
    try:
        text = extract_text_from_pdf(pdf_path)
    except FileNotFoundError:
        print(f"Error: '{pdf_path}' not found. Place a PDF file in the project folder.")
        exit(1)

    text = clean_text(text)

    print("Chunking...")
    chunks = chunk_text(text)
    print(f"Total chunks: {len(chunks)}")

    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Creating embeddings...")
    embeddings = model.encode(chunks)
    embeddings = np.array(embeddings).astype("float32")

    # Normalize so inner product = cosine similarity
    faiss.normalize_L2(embeddings)

    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # Save index and chunks to disk
    faiss.write_index(index, "vector_indices.faiss")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print(f"Saved FAISS index ({embeddings.shape}) and {len(chunks)} chunks to disk.")
    print("Done! Now run query_rag.py to ask questions.")
