"""
Query the RAG pipeline:
  1. Load the saved FAISS index and text chunks
  2. Encode the user's question
  3. Retrieve the most relevant chunks
  4. Send them as context to Ollama/Mistral for an answer
"""

import pickle
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import ollama


def load_index_and_chunks():
    index = faiss.read_index("vector_indices.faiss")
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def retrieve_relevant_chunks(query, model, index, chunks, top_k=5):
    query_vector = model.encode([query])
    query_vector = np.array(query_vector).astype("float32")
    faiss.normalize_L2(query_vector)

    distances, indices = index.search(query_vector, top_k)

    context = ""
    for i in indices[0]:
        context += chunks[i] + "\n\n"

    return context


def generate_answer(query, context):
    prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{query}

Answer clearly:
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]


if __name__ == "__main__":
    print("Loading FAISS index and chunks...")
    try:
        index, chunks = load_index_and_chunks()
    except FileNotFoundError:
        print("Error: Index files not found. Run chunk_pdf.py first to build the index.")
        exit(1)

    print("Loading embedding model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    query = input("\nEnter your question:\n> ")

    print("\nSearching for relevant chunks...")
    context = retrieve_relevant_chunks(query, model, index, chunks)

    print("Generating answer with Mistral...\n")
    try:
        answer = generate_answer(query, context)
        print("Answer:\n")
        print(answer)
    except Exception as e:
        print(f"Error connecting to Ollama: {e}")
        print("Make sure Ollama is running (ollama serve) and Mistral is pulled (ollama pull mistral).")
