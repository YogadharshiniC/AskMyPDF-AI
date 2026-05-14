# PROJECT GUIDE — RAG System Basics

> A complete learning and revision guide for understanding this beginner RAG project from end to end.

---

## Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [Project Architecture Overview](#2-project-architecture-overview)
3. [Core Concepts](#3-core-concepts)
   - [What is RAG?](#31-what-is-rag-retrieval-augmented-generation)
   - [Why RAG is Needed](#32-why-rag-is-needed)
   - [What are Embeddings?](#33-what-are-embeddings)
   - [What is Semantic Similarity?](#34-what-is-semantic-similarity)
   - [What is Cosine Similarity?](#35-what-is-cosine-similarity)
   - [Why Chunking is Important](#36-why-chunking-is-important)
   - [Why Overlap Chunking is Used](#37-why-overlap-chunking-is-used)
   - [What SentenceTransformers Does](#38-what-sentencetransformers-does)
   - [Why FAISS is Used](#39-why-faiss-is-used)
   - [How Vector Search Works](#310-how-vector-search-works)
   - [How Ollama Works](#311-how-ollama-works)
   - [How Mistral is Used](#312-how-mistral-is-used)
   - [How the Retrieval Pipeline Works](#313-how-the-retrieval-pipeline-works)
   - [How Prompts are Built](#314-how-prompts-are-built)
4. [Full Project Workflow — PDF to Answer](#4-full-project-workflow--pdf-to-answer)
5. [Folder-by-Folder Explanation](#5-folder-by-folder-explanation)
6. [File-by-File Explanation](#6-file-by-file-explanation)
7. [FastAPI and CRUD Experiments](#7-fastapi-and-crud-experiments)
   - [What is FastAPI?](#71-what-is-fastapi)
   - [Basics of CRUD APIs](#72-basics-of-crud-apis)
   - [order_api.py — In-Memory API](#73-order_apipy--in-memory-api)
   - [crud_api.py — SQL Server CRUD API](#74-crud_apipy--sql-server-crud-api)
8. [How to Run the Project](#8-how-to-run-the-project)
9. [Common Beginner Mistakes](#9-common-beginner-mistakes)
10. [Suggested Future Improvements](#10-suggested-future-improvements)
11. [Glossary of Important AI/RAG Terms](#11-glossary-of-important-airag-terms)

---

## 1. What This Project Does

This project is a **beginner-level RAG (Retrieval-Augmented Generation) system**. It takes a PDF document, breaks it into small pieces, stores those pieces in a searchable format, and then uses an AI model to answer questions about the document.

**In plain English:** You give it a PDF. You ask it a question. It finds the most relevant paragraphs from the PDF and uses an AI to write you a clear answer based on those paragraphs.

The project also includes two bonus **FastAPI experiments** for learning how to build REST APIs and connect to a SQL Server database. These are separate from the RAG pipeline.

---

## 2. Project Architecture Overview

```
???????????????????????????????????????????????????????????????????
?                     RAG SYSTEM ARCHITECTURE                     ?
???????????????????????????????????????????????????????????????????

  INGESTION PHASE (chunk_pdf.py)         QUERY PHASE (query_rag.py)
  ??????????????????????????????         ?????????????????????????????

  ????????????                           ????????????????????
  ? PDF File ?                           ? User's Question  ?
  ????????????                           ????????????????????
       ?                                          ?
       ?                                          ?
  ????????????????                       ????????????????????
  ? Extract Text ?                       ? Convert Question ?
  ?  (pypdf)     ?                       ? to Embedding     ?
  ????????????????                       ? (MiniLM-L6-v2)  ?
       ?                                 ????????????????????
       ?                                          ?
  ????????????????                                ?
  ? Clean Text   ?                       ????????????????????
  ? (drop noise) ?                       ? Search FAISS     ?
  ????????????????                       ? Index for Top 5  ?
       ?                                 ? Similar Chunks   ?
       ?                                 ????????????????????
  ????????????????                                ?
  ? Chunk Text   ?                                ?
  ? (800 chars,  ?                       ????????????????????
  ?  100 overlap)?                       ? Build Prompt     ?
  ????????????????                       ? (Context + Q)    ?
       ?                                 ????????????????????
       ?                                          ?
  ????????????????                                ?
  ? Generate     ?                       ????????????????????
  ? Embeddings   ?                       ? Send to Ollama   ?
  ? (MiniLM-L6)  ?                       ? (Mistral Model)  ?
  ????????????????                       ????????????????????
       ?                                          ?
       ?                                          ?
  ????????????????                       ????????????????????
  ? Save FAISS   ?                       ? Return AI Answer ?
  ? Index + PKL  ?                       ????????????????????
  ????????????????

  OUTPUT FILES:
    vector_indices.faiss  ??? the searchable vector index
    chunks.pkl            ??? the original text chunks
```

---

## 3. Core Concepts

### 3.1 What is RAG (Retrieval-Augmented Generation)?

**Simple explanation:**
RAG is a technique where you first **retrieve** relevant information from your own documents and then **augment** (add to) the AI's prompt so it can **generate** a better answer. Instead of the AI relying only on what it learned during training, you give it specific context from your data.

**Why it is used:**
Large Language Models (LLMs) like Mistral are trained on general internet data. They don't know what's inside *your* private PDFs. RAG bridges this gap — it lets the AI answer questions about *your specific documents* without retraining the entire model.

**How this project uses it:**
1. `chunk_pdf.py` prepares your PDF data (the "Retrieval" part — making data searchable)
2. `query_rag.py` finds relevant chunks and sends them to Mistral (the "Augmented Generation" part)

**Beginner note:** Think of RAG like an open-book exam. The AI doesn't memorize your PDF — it looks up the answer in the relevant pages you hand it.

---

### 3.2 Why RAG is Needed

**Simple explanation:**
Without RAG, an LLM can only answer based on its training data. It cannot access your company's HR policies, your project guidelines, or any private document. RAG solves this by fetching the right information and injecting it into the prompt.

**Why it is used:**
- LLMs have a **knowledge cutoff** — they don't know about recent data
- LLMs **hallucinate** — they sometimes make up answers that sound correct but aren't
- LLMs **can't read your files** — they have no access to your local documents
- **Fine-tuning is expensive** — retraining a model on your data costs time and money

**How this project uses it:**
Instead of fine-tuning Mistral on your PDFs (which would be complex and resource-heavy), this project feeds the relevant PDF chunks directly into the prompt. Mistral reads those chunks and answers accordingly.

**Beginner note:** RAG is the most practical way to make an AI "know" about your private data. It is used by almost every real-world AI chatbot that works with custom documents.

---

### 3.3 What are Embeddings?

**Simple explanation:**
An embedding is a list of numbers (a vector) that represents the *meaning* of a piece of text. Words or sentences with similar meanings have similar numbers.

**Why they are used:**
Computers don't understand words — they understand numbers. Embeddings convert text into numbers in a way that preserves meaning. This lets us do math on text, like measuring how similar two sentences are.

**How this project uses them:**
- In `chunk_pdf.py`, every text chunk is converted to a **384-dimensional vector** using the `all-MiniLM-L6-v2` model
- In `query_rag.py`, the user's question is also converted to the same kind of vector
- These vectors are then compared to find which chunks are closest in meaning to the question

**Example:**
```
"Employee leave policy"  ?  [0.12, -0.34, 0.56, ..., 0.78]   (384 numbers)
"Vacation rules for staff" ?  [0.11, -0.33, 0.55, ..., 0.77]   (384 numbers — very similar!)
"Server firewall config" ?  [0.89, 0.02, -0.71, ..., 0.15]   (384 numbers — very different)
```

**Beginner note:** You don't need to understand what each number means. Just know that similar text produces similar numbers, and that's what makes searching by meaning possible.

---

### 3.4 What is Semantic Similarity?

**Simple explanation:**
Semantic similarity measures how close two pieces of text are *in meaning*, not just in words. "Happy" and "joyful" are semantically similar even though they share no letters.

**Why it is used:**
Traditional keyword search fails when users phrase questions differently from how the document is written. Semantic similarity finds the right answer even when the exact words don't match.

**How this project uses it:**
When you ask "What is the leave policy?", the system doesn't search for the exact words "leave policy" in the text. Instead, it compares the *meaning* of your question against the *meaning* of every chunk. A chunk about "vacation entitlements" would still match because the meanings are similar.

**Example:**
```
Question: "How many sick days do I get?"
Chunk A:  "Employees are entitled to 12 paid sick leaves per year."  ? HIGH similarity
Chunk B:  "The server room requires badge access at all times."     ? LOW similarity
```

**Beginner note:** Semantic search is the superpower that makes RAG much better than simple keyword search (like Ctrl+F in a PDF).

---

### 3.5 What is Cosine Similarity?

**Simple explanation:**
Cosine similarity is a way to measure how similar two vectors (lists of numbers) are. It looks at the *angle* between them, not the distance. Two vectors pointing in the same direction have high cosine similarity (close to 1.0). Two vectors pointing in completely different directions have low similarity (close to 0.0).

**Why it is used:**
It is one of the most common ways to compare embeddings. It works well because it focuses on the direction of meaning, not the magnitude (length) of the vectors.

**How this project uses it:**
In `chunk_pdf.py`, all embeddings are **L2-normalized** using `faiss.normalize_L2()`. When vectors are normalized (all have length 1.0), the **inner product** (dot product) between them becomes exactly equal to cosine similarity. This is why the project uses `IndexFlatIP` (Inner Product) — it is computing cosine similarity under the hood.

```python
# From chunk_pdf.py
faiss.normalize_L2(embeddings)               # Normalize all vectors to length 1
index = faiss.IndexFlatIP(dimension)          # Inner product = cosine similarity
```

**Beginner note:** You don't need to compute cosine similarity manually. FAISS handles it for you. The key idea is: normalize your vectors, use inner product, and you get cosine similarity automatically.

---

### 3.6 Why Chunking is Important

**Simple explanation:**
Chunking means breaking a large document into smaller pieces. A PDF might have 50 pages of text — that is way too much to send to an AI model at once. Chunking splits it into bite-sized pieces that can be individually searched and compared.

**Why it is used:**
- Embedding models have a **token limit** — they can't process a full document at once
- Smaller chunks allow **more precise retrieval** — you find the exact paragraph that answers the question, not an entire page
- LLMs also have a **context window limit** — you can only send so much text in a prompt

**How this project uses it:**
The `chunk_text()` function in `chunk_pdf.py` splits the cleaned text into chunks of **800 characters** each:

```python
def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks
```

**Beginner note:** Chunk size is a trade-off. Too small = chunks lack context. Too large = chunks contain too much irrelevant information. 800 characters is a reasonable starting point for experimentation.

---

### 3.7 Why Overlap Chunking is Used

**Simple explanation:**
Overlap chunking means each chunk shares some text with the next chunk. In this project, the last 100 characters of one chunk appear again at the beginning of the next chunk.

**Why it is used:**
Without overlap, an important sentence could be split right in the middle between two chunks. Neither chunk would contain the full sentence, and the meaning would be lost. Overlap ensures that sentences at the boundaries are captured in at least one complete chunk.

**How this project uses it:**
The chunking uses `chunk_size=800` and `overlap=100`:

```
Chunk 1: characters 0–799
Chunk 2: characters 700–1499    (overlaps with Chunk 1 by 100 chars)
Chunk 3: characters 1400–2199   (overlaps with Chunk 2 by 100 chars)
...
```

**Visual example:**
```
Full text: "...policy allows 12 sick | days per year. Employees must..."
                                  ?
                          Without overlap, this gets split here.

With 100-char overlap:
  Chunk 1: "...policy allows 12 sick days per year. Emp..."
  Chunk 2: "...ck days per year. Employees must..."
                    ? This sentence appears in BOTH chunks — safe!
```

**Beginner note:** Overlap adds a small amount of redundancy but significantly improves retrieval quality. 100 characters of overlap is a common starting value.

---

### 3.8 What SentenceTransformers Does

**Simple explanation:**
SentenceTransformers is a Python library that provides pre-trained models for converting sentences into embeddings (vectors). You give it a sentence, and it gives you back a list of numbers that represent that sentence's meaning.

**Why it is used:**
- It is **free and open-source** — no API keys needed
- It runs **locally** on your machine — no data leaves your computer
- It provides **high-quality embeddings** that capture semantic meaning
- The `all-MiniLM-L6-v2` model is **small and fast** — perfect for beginners

**How this project uses it:**
Both `chunk_pdf.py` and `query_rag.py` load the same model to ensure consistent embeddings:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert text to embeddings
embeddings = model.encode(chunks)        # In chunk_pdf.py (many chunks)
query_vector = model.encode([query])     # In query_rag.py (one question)
```

**About `all-MiniLM-L6-v2`:**
- Produces **384-dimensional vectors** (each text gets 384 numbers)
- Trained on over 1 billion sentence pairs
- Good balance of speed and quality
- Downloaded automatically the first time you use it (~80MB)

**Beginner note:** Always use the **same embedding model** for indexing and querying. If you build the index with `all-MiniLM-L6-v2` but search with a different model, the results will be meaningless because different models produce incompatible vectors.

---

### 3.9 Why FAISS is Used

**Simple explanation:**
FAISS (Facebook AI Similarity Search) is a library built by Meta for searching through large collections of vectors very quickly. Given a query vector, it finds the most similar vectors in the index.

**Why it is used:**
- It is **extremely fast** — can search millions of vectors in milliseconds
- It is **free and open-source**
- It runs **entirely on your machine** — no cloud service required
- It supports **saving and loading** indexes to disk
- It is the industry standard for vector search in research and production

**How this project uses it:**
In `chunk_pdf.py`, a FAISS index is built and saved:

```python
import faiss

dimension = embeddings.shape[1]              # 384 (from MiniLM-L6-v2)
index = faiss.IndexFlatIP(dimension)         # Create an inner-product index
index.add(embeddings)                        # Add all chunk embeddings

faiss.write_index(index, "vector_indices.faiss")   # Save to disk
```

In `query_rag.py`, the index is loaded and searched:

```python
index = faiss.read_index("vector_indices.faiss")   # Load from disk
distances, indices = index.search(query_vector, top_k)  # Find top 5 matches
```

**About `IndexFlatIP`:**
- `Flat` = brute-force search (compares against every vector). Simple, accurate, but slower for huge datasets
- `IP` = inner product. Combined with L2 normalization, this gives cosine similarity

**Beginner note:** For small datasets (up to ~100,000 chunks), `IndexFlatIP` is perfectly fine. For millions of vectors, FAISS offers more advanced index types that trade a tiny bit of accuracy for much faster search.

---

### 3.10 How Vector Search Works

**Simple explanation:**
Vector search is the process of finding items that are most similar to a query by comparing their vector representations. Instead of matching keywords, it matches *meaning*.

**Why it is used:**
Traditional databases search by exact match or keyword. Vector search finds results based on semantic closeness, which is essential for natural-language questions.

**How this project uses it — step by step:**

1. **All chunks are already embedded and stored** in the FAISS index (done by `chunk_pdf.py`)
2. **The user's question is embedded** using the same model
3. **FAISS compares** the question vector against every chunk vector
4. **FAISS returns the top-K** (5 in this project) most similar chunks, ranked by score

```python
# From query_rag.py
query_vector = model.encode([query])                    # Step 1: Embed question
query_vector = np.array(query_vector).astype("float32")
faiss.normalize_L2(query_vector)                        # Step 2: Normalize

distances, indices = index.search(query_vector, top_k)  # Step 3: Search

# distances ? similarity scores (higher = more similar)
# indices   ? positions of matching chunks in the original list
```

**Beginner note:** The `indices` returned by FAISS are positions in the chunk list (0, 1, 2, ...). The project uses these positions to look up the actual text in the `chunks` list loaded from `chunks.pkl`.

---

### 3.11 How Ollama Works

**Simple explanation:**
Ollama is a tool that lets you run large language models (LLMs) on your own computer. Instead of sending your data to a cloud API (like OpenAI), everything stays local. You install Ollama, download a model, and talk to it through a simple interface.

**Why it is used:**
- **Privacy** — your data never leaves your machine
- **Free** — no API costs, no usage limits
- **Offline** — works without internet (after model download)
- **Simple** — one command to install, one command to run
- **Fast iteration** — no rate limits, no billing concerns during development

**How this project uses it:**
The `query_rag.py` file uses the `ollama` Python library to send prompts and receive answers:

```python
import ollama

response = ollama.chat(
    model="mistral",
    messages=[{"role": "user", "content": prompt}]
)
answer = response["message"]["content"]
```

**Prerequisites:**
1. Install Ollama from [ollama.com](https://ollama.com/)
2. Start the server: `ollama serve`
3. Download Mistral: `ollama pull mistral`

**Beginner note:** Ollama runs a local HTTP server (usually on `http://localhost:11434`). The Python `ollama` library is just a wrapper that sends HTTP requests to this server. You must have Ollama running before executing `query_rag.py`.

---

### 3.12 How Mistral is Used

**Simple explanation:**
Mistral is the specific LLM (Large Language Model) used in this project for generating answers. It is an open-source model that runs locally via Ollama.

**Why it is used:**
- **Open-source and free** — no license fees
- **Small enough to run locally** — the 7B parameter version works on most modern machines
- **Good quality** — competitive with larger models for question-answering tasks
- **Fast** — generates responses quickly on consumer hardware

**How this project uses it:**
Mistral is the model specified in the `ollama.chat()` call:

```python
response = ollama.chat(
    model="mistral",          # ? This tells Ollama to use the Mistral model
    messages=[{"role": "user", "content": prompt}]
)
```

Mistral receives a prompt that includes the retrieved context (relevant text chunks from your PDF) and the user's question. It then generates a natural-language answer based on that context.

**Beginner note:** You can swap `"mistral"` with other models available in Ollama (like `"llama3"`, `"gemma"`, etc.) by just changing the string. No other code changes are needed.

---

### 3.13 How the Retrieval Pipeline Works

**Simple explanation:**
The retrieval pipeline is the sequence of steps from receiving a user's question to finding the most relevant text chunks from the indexed documents.

**How this project implements it (inside `query_rag.py`):**

```
???????????????????????
? User types question  ?   "What is the leave policy?"
???????????????????????
           ?
           ?
???????????????????????
? Load FAISS index &  ?   vector_indices.faiss + chunks.pkl
? text chunks         ?
???????????????????????
           ?
           ?
???????????????????????
? Encode question     ?   all-MiniLM-L6-v2 ? [0.12, -0.34, ...]
? into embedding      ?
???????????????????????
           ?
           ?
???????????????????????
? Normalize the       ?   faiss.normalize_L2(query_vector)
? query vector        ?
???????????????????????
           ?
           ?
???????????????????????
? FAISS searches for  ?   index.search(query_vector, top_k=5)
? top 5 similar       ?
? chunk embeddings    ?
???????????????????????
           ?
           ?
???????????????????????
? Look up the actual  ?   chunks[i] for each matching index
? text of those 5     ?
? chunks              ?
???????????????????????
           ?
           ?
???????????????????????
? Concatenate chunks  ?   "chunk1\n\nchunk2\n\nchunk3..."
? into a context      ?
? string              ?
???????????????????????
```

**Beginner note:** Retrieval is the "R" in RAG. Its quality directly affects the final answer. If the wrong chunks are retrieved, the AI will generate a wrong or irrelevant answer.

---

### 3.14 How Prompts are Built

**Simple explanation:**
A prompt is the text you send to the LLM. In RAG, the prompt is carefully structured to include both the retrieved context and the user's question, so the AI knows what information to base its answer on.

**How this project uses it:**
The `generate_answer()` function in `query_rag.py` builds the prompt:

```python
def generate_answer(query, context):
    prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{query}

Answer clearly:
"""
```

**Breaking down the prompt structure:**

| Section | Purpose |
|---|---|
| `"Answer the question using the context below."` | **Instruction** — tells the AI what to do |
| `Context: {context}` | **Retrieved chunks** — the relevant text from your PDF |
| `Question: {query}` | **User's question** — what needs to be answered |
| `"Answer clearly:"` | **Output guide** — encourages a clear response |

**Why this structure matters:**
- Without the instruction, the AI might summarize or do something unexpected
- Without the context, the AI would hallucinate or answer from general knowledge
- Without the explicit question, the AI wouldn't know what to focus on

**Beginner note:** Prompt engineering is a skill. Small changes to the prompt can significantly change the output quality. For example, adding "If the answer is not in the context, say 'I don't know'" would reduce hallucination.

---

## 4. Full Project Workflow — PDF to Answer

Here is the complete data flow from start to finish:

### Phase 1: Ingestion (run once per document)

**Command:** `python chunk_pdf.py`

```
Step 1 ? EXTRACT TEXT
       ? pypdf reads the PDF file page by page
       ? All text is concatenated into one long string
       ? ? Input:  test.pdf
       ? ? Output: raw text string (possibly thousands of characters)
       ?
Step 2 ? CLEAN TEXT
       ? Split text by newlines
       ? Remove any line with 30 or fewer characters
       ? This filters out headers, footers, page numbers, and noise
       ? ? Output: cleaned text string
       ?
Step 3 ? CHUNK TEXT
       ? Slide a window of 800 characters across the text
       ? Each window becomes one chunk
       ? Windows overlap by 100 characters to avoid splitting sentences
       ? ? Output: list of text chunks (e.g., 25 chunks)
       ?
Step 4 ? GENERATE EMBEDDINGS
       ? Load the all-MiniLM-L6-v2 model
       ? Convert each chunk into a 384-number vector
       ? Normalize all vectors (so inner product = cosine similarity)
       ? ? Output: numpy array of shape (num_chunks, 384)
       ?
Step 5 ? BUILD AND SAVE INDEX
       ? Create a FAISS IndexFlatIP with dimension 384
       ? Add all embedding vectors to the index
       ? Save index to vector_indices.faiss
       ? Save chunk texts to chunks.pkl
       ? ? Output: two files on disk
```

### Phase 2: Querying (run every time you have a question)

**Command:** `python query_rag.py`

```
Step 1 ? LOAD INDEX
       ? Read vector_indices.faiss and chunks.pkl from disk
       ? Now the search engine and the text are ready in memory
       ?
Step 2 ? ACCEPT QUESTION
       ? User types a question via the terminal
       ? Example: "What is the leave policy?"
       ?
Step 3 ? ENCODE QUESTION
       ? Load the same all-MiniLM-L6-v2 model
       ? Convert the question into a 384-number vector
       ? Normalize the vector
       ?
Step 4 ? SEARCH
       ? FAISS compares the question vector against all chunk vectors
       ? Returns the top 5 most similar chunks (by cosine similarity)
       ?
Step 5 ? BUILD PROMPT
       ? Concatenate the 5 retrieved chunks into a "context" string
       ? Combine with the question into a structured prompt
       ?
Step 6 ? GENERATE ANSWER
       ? Send the prompt to Ollama (Mistral model)
       ? Mistral reads the context and question
       ? Mistral generates a natural-language answer
       ?
Step 7 ? DISPLAY
       ? Print the answer to the terminal
```

---

## 5. Folder-by-Folder Explanation

```
RagSystem Basics/
??? data/
??? fastapi_experiments/
??? (root files)
```

### `data/`

**Purpose:** Stores the source PDF documents that the RAG system can be used with.

| File | Description |
|---|---|
| `HR_Policy_Document.pdf` | Sample HR policy document |
| `IT_Security_Policy.pdf` | Sample IT security policy document |
| `Project_Guidelines.pdf` | Sample project guidelines document |

**Note:** Currently, `chunk_pdf.py` reads from a hardcoded `test.pdf` file. To use the PDFs in `data/`, you would need to update the file path in `chunk_pdf.py`.

### `fastapi_experiments/`

**Purpose:** Contains standalone FastAPI learning experiments. These are **not connected** to the RAG pipeline — they exist for practicing how to build REST APIs.

| File | Description |
|---|---|
| `order_api.py` | Simple in-memory order management API |
| `crud_api.py` | Full CRUD To-Do list API with SQL Server backend |

### Root Directory

**Purpose:** Contains the core RAG pipeline files and project configuration.

| File | Description |
|---|---|
| `chunk_pdf.py` | **Ingestion script** — extracts, chunks, embeds, and indexes PDF text |
| `query_rag.py` | **Query script** — accepts questions and generates AI answers |
| `pdf_reader_demo.py` | **Demo script** — standalone PDF reading experiment |
| `requirements.txt` | Python package dependencies |
| `README.md` | Project overview and setup instructions |
| `.gitignore` | Files and folders excluded from Git |

**Generated files (not committed to Git):**

| File | Description |
|---|---|
| `vector_indices.faiss` | The FAISS vector index containing all chunk embeddings |
| `chunks.pkl` | Pickled list of text chunks (parallel to the index) |

---

## 6. File-by-File Explanation

### `chunk_pdf.py` — The Ingestion Pipeline

**Role in project:** This is the first script you run. It prepares your PDF for question-answering.

**What it does, function by function:**

#### `extract_text_from_pdf(file_path)`
- Opens the PDF using `pypdf.PdfReader`
- Loops through every page
- Extracts text from each page and concatenates it
- Returns one long string containing all the PDF text

```python
def extract_text_from_pdf(file_path):
    reader = PdfReader(file_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    return full_text
```

#### `clean_text(text)`
- Splits the text into individual lines
- Removes any line that is 30 characters or shorter
- This filters out page numbers, headers, footers, and other short noise
- Returns the cleaned text

```python
def clean_text(text):
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        if len(line.strip()) > 30:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)
```

#### `chunk_text(text, chunk_size=800, overlap=100)`
- Uses a sliding window to split text into 800-character pieces
- Each window overlaps the previous one by 100 characters
- Returns a list of chunk strings

#### Main block (`if __name__ == "__main__"`)
1. Reads `test.pdf`
2. Cleans the text
3. Chunks the text
4. Loads the `all-MiniLM-L6-v2` embedding model
5. Encodes all chunks into vectors
6. Normalizes vectors with `faiss.normalize_L2()`
7. Builds a FAISS `IndexFlatIP` index
8. Saves `vector_indices.faiss` and `chunks.pkl` to disk

---

### `query_rag.py` — The Query Pipeline

**Role in project:** This is the script you run every time you want to ask a question. It uses the index built by `chunk_pdf.py`.

**What it does, function by function:**

#### `load_index_and_chunks()`
- Reads the FAISS index from `vector_indices.faiss`
- Reads the text chunks from `chunks.pkl`
- Returns both so they can be used for searching

#### `retrieve_relevant_chunks(query, model, index, chunks, top_k=5)`
- Takes the user's question
- Converts it to an embedding using the same model
- Normalizes the embedding
- Searches the FAISS index for the 5 most similar chunks
- Concatenates those chunks into a single context string

#### `generate_answer(query, context)`
- Builds a structured prompt with context and question
- Sends the prompt to Ollama using the Mistral model
- Returns the AI-generated answer

#### Main block
1. Loads the saved index and chunks (exits if not found)
2. Loads the embedding model
3. Accepts a question from the user via `input()`
4. Retrieves relevant chunks
5. Generates and prints the answer

---

### `pdf_reader_demo.py` — Standalone PDF Demo

**Role in project:** A quick experiment to verify that PDF text extraction works. Not part of the RAG pipeline.

**What it does:**
- Opens `test.pdf` with pypdf
- Prints the total page count
- Extracts and prints all text from the PDF

---

### `requirements.txt` — Dependencies

| Package | What It Does |
|---|---|
| `pypdf` | Reads and extracts text from PDF files |
| `sentence-transformers` | Converts text to embeddings using pre-trained models |
| `faiss-cpu` | Fast vector similarity search (CPU version) |
| `numpy` | Numerical array operations |
| `ollama` | Python client for communicating with the Ollama LLM server |
| `fastapi` | Modern web framework for building APIs |
| `uvicorn` | ASGI server to run FastAPI applications |
| `pyodbc` | Database connectivity for SQL Server |

---

### `.gitignore` — What's Excluded from Git

Key exclusions:
- `*.faiss` and `*.pkl` — generated RAG index files (large, regeneratable)
- `venv/` — virtual environment (install locally, don't commit)
- `.env` — environment variables (may contain secrets)
- `__pycache__/` — Python bytecode cache

---

## 7. FastAPI and CRUD Experiments

### 7.1 What is FastAPI?

**Simple explanation:**
FastAPI is a modern Python web framework for building APIs (Application Programming Interfaces). An API lets other programs (or a web frontend) communicate with your Python code over HTTP.

**Why it is used:**
- **Fast to write** — minimal boilerplate, Python type hints generate docs automatically
- **Auto-generated docs** — visit `/docs` to get an interactive API playground (Swagger UI)
- **High performance** — built on Starlette and Pydantic
- **Great for learning** — the simplest way to build APIs in Python

**How this project uses it:**
Two separate experiment files in `fastapi_experiments/` demonstrate API basics:
- `order_api.py` — a simple in-memory API
- `crud_api.py` — a database-backed CRUD API

**Beginner note:** These experiments are **not connected** to the RAG pipeline. They are learning exercises for understanding how web APIs work. A future improvement would be to expose the RAG system through a FastAPI endpoint.

---

### 7.2 Basics of CRUD APIs

**Simple explanation:**
CRUD stands for **C**reate, **R**ead, **U**pdate, **D**elete — the four basic operations you can do with data. Almost every application (to-do lists, user management, product catalogs) uses CRUD.

| Operation | HTTP Method | What It Does | SQL Equivalent |
|---|---|---|---|
| **C**reate | `POST` | Add new data | `INSERT` |
| **R**ead | `GET` | Fetch existing data | `SELECT` |
| **U**pdate | `PUT` | Modify existing data | `UPDATE` |
| **D**elete | `DELETE` | Remove data | `DELETE` |

**Beginner note:** When you visit a website, your browser is making GET requests. When you fill out a form and submit, it's usually a POST request. APIs use these same HTTP methods.

---

### 7.3 `order_api.py` — In-Memory API

**Purpose:** Demonstrates the basics of FastAPI with a simple order system. Data is stored in a Python list (in memory) — it's lost when the server restarts.

**Endpoints:**

| Method | URL | What It Does |
|---|---|---|
| `GET` | `/` | Returns a welcome message |
| `POST` | `/orders` | Creates a new order (requires `item_id` and `price`) |
| `GET` | `/orders` | Returns all orders |

**How to run:**
```bash
cd fastapi_experiments
uvicorn order_api:app --reload
```
Then open `http://127.0.0.1:8000/docs` in your browser for the interactive API documentation.

**Key code:**
```python
app = FastAPI()
orders = []               # In-memory storage — resets on restart

@app.post("/orders")
def create_order(item_id: int, price: float):
    if price < 0:
        return {"error": "Invalid price — must be positive"}
    order = {
        "order_id": len(orders) + 1,
        "item_id": item_id,
        "price": price,
    }
    orders.append(order)
    return {"message": "Order saved successfully", "order_id": order["order_id"]}
```

---

### 7.4 `crud_api.py` — SQL Server CRUD API

**Purpose:** Demonstrates a full CRUD API backed by a real SQL Server database. This is a step up from `order_api.py` — data persists across server restarts.

**Endpoints:**

| Method | URL | What It Does |
|---|---|---|
| `GET` | `/` | Returns a welcome message |
| `POST` | `/tasks` | Adds a new task |
| `GET` | `/tasks` | Lists all tasks |
| `DELETE` | `/tasks/{task_id}` | Deletes a task by ID |
| `PUT` | `/tasks/{task_id}` | Updates a task's name by ID |

**Database details:**
- Uses **SQL Server** via `pyodbc` with **ODBC Driver 18**
- Connects using credentials from environment variables (`DB_SERVER`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`)
- Works with a table called `python_tasks` (columns: `id`, `task_name`)

**How to run:**
```bash
# Set environment variables first (or edit the defaults in the file)
cd fastapi_experiments
uvicorn crud_api:app --reload
```

**Key code:**
```python
conn = pyodbc.connect(
    f"DRIVER={{ODBC Driver 18 for SQL Server}};"
    f"SERVER={os.getenv('DB_SERVER', 'YOUR_SERVER_IP')};"
    f"DATABASE={os.getenv('DB_NAME', 'YOUR_DATABASE')};"
    f"UID={os.getenv('DB_USER', 'YOUR_USERNAME')};"
    f"PWD={os.getenv('DB_PASSWORD', 'YOUR_PASSWORD')};"
    f"TrustServerCertificate=yes;"
)

@app.post("/tasks")
def add_task(taskname: str):
    cursor = conn.cursor()
    cursor.execute("INSERT INTO python_tasks(task_name) VALUES (?)", taskname)
    conn.commit()
    return {"message": "Task added successfully"}
```

**Beginner note:** The `?` in the SQL query is a **parameterized query** — it prevents SQL injection attacks. Never insert user input directly into SQL strings.

---

## 8. How to Run the Project

### Prerequisites

1. **Python 3.9+** installed
2. **Ollama** installed from [ollama.com](https://ollama.com/)
3. Mistral model downloaded: `ollama pull mistral`
4. (For `crud_api.py` only) SQL Server accessible with ODBC Driver 18

### Step-by-step setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start Ollama (in a separate terminal)
ollama serve

# 4. Place your PDF in the project root as "test.pdf"
#    (or change the path in chunk_pdf.py)

# 5. Run the ingestion pipeline
python chunk_pdf.py

# 6. Ask questions
python query_rag.py
```

### Running FastAPI experiments

```bash
# Order API (in-memory)
cd fastapi_experiments
uvicorn order_api:app --reload

# CRUD API (SQL Server — needs database configured)
uvicorn crud_api:app --reload
```

---

## 9. Common Beginner Mistakes

### RAG Pipeline Mistakes

| Mistake | Why It Happens | How to Fix |
|---|---|---|
| **"Index files not found" error** | Running `query_rag.py` before `chunk_pdf.py` | Always run `chunk_pdf.py` first to build the index |
| **"Error connecting to Ollama"** | Ollama server is not running | Open a separate terminal and run `ollama serve` |
| **"Model not found" from Ollama** | Mistral hasn't been downloaded | Run `ollama pull mistral` first |
| **Bad search results** | Using a different embedding model for indexing vs querying | Always use the same model (`all-MiniLM-L6-v2`) in both scripts |
| **Chunks are too small/large** | Chunk size doesn't match your document type | Experiment with different `chunk_size` values (500–1500 is typical) |
| **Empty or garbled text from PDF** | PDF is scanned/image-based, not text-based | Use an OCR tool (like Tesseract) for scanned PDFs; `pypdf` only works with text-based PDFs |
| **"test.pdf" not found** | PDF filename or path doesn't match | Either rename your PDF to `test.pdf` or update the path in `chunk_pdf.py` |
| **Answer is wrong or hallucinated** | Wrong chunks were retrieved, or the prompt is too vague | Check what chunks are being retrieved; improve the prompt template |

### FastAPI Mistakes

| Mistake | Why It Happens | How to Fix |
|---|---|---|
| **"Module not found" for uvicorn** | Not in the virtual environment | Activate your venv first |
| **Port already in use** | Another server is running on port 8000 | Stop the other server or use `--port 8001` |
| **SQL connection fails** | Wrong credentials or SQL Server not reachable | Double-check `DB_SERVER`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` |
| **Data disappears on restart (order_api)** | In-memory storage is intentional in this demo | This is expected — use a database for persistence (like in `crud_api.py`) |

### General Python Mistakes

| Mistake | Why It Happens | How to Fix |
|---|---|---|
| **Import errors** | Dependencies not installed | Run `pip install -r requirements.txt` |
| **Wrong Python version** | Using Python 2 or a very old version | Use Python 3.9 or newer |
| **Virtual environment not activated** | Packages are installed in venv but you're running from global Python | Always activate your venv before running scripts |

---

## 10. Suggested Future Improvements

### Short-term (Easy)

- [ ] **Process multiple PDFs** — Loop through all files in `data/` instead of reading a single hardcoded `test.pdf`
- [ ] **Add a config file** — Move hardcoded values (chunk size, model name, file paths) into a `config.py` or `.env` file
- [ ] **Print retrieved chunks** — Show the user which chunks were used to generate the answer (for transparency and debugging)
- [ ] **Add "I don't know" handling** — Update the prompt to tell Mistral to say "I don't know" when the context doesn't contain the answer

### Medium-term (Moderate)

- [ ] **Expose RAG as a FastAPI endpoint** — Build an API so other applications (or a web UI) can send questions and get answers
- [ ] **Add a web frontend** — Create a simple HTML/JavaScript page where users can type questions
- [ ] **Support more file types** — Add support for `.txt`, `.docx`, `.csv` files alongside PDFs
- [ ] **Sentence-aware chunking** — Split text by sentences instead of fixed character counts for better chunk quality
- [ ] **Metadata tracking** — Store which PDF and which page each chunk came from

### Long-term (Advanced)

- [ ] **Use a vector database** — Replace FAISS files with ChromaDB, Pinecone, Weaviate, or Qdrant for production-grade storage
- [ ] **Add re-ranking** — After FAISS retrieval, use a cross-encoder model to re-rank chunks for better accuracy
- [ ] **Implement chat history** — Allow follow-up questions that reference previous answers
- [ ] **Add evaluation** — Measure retrieval quality and answer accuracy using test question-answer pairs
- [ ] **Hybrid search** — Combine vector search with keyword search (BM25) for better results
- [ ] **Deploy** — Containerize with Docker and deploy to a cloud server

---

## 11. Glossary of Important AI/RAG Terms

| Term | Definition |
|---|---|
| **RAG** | Retrieval-Augmented Generation — a technique that combines document retrieval with AI text generation to answer questions about specific data |
| **LLM** | Large Language Model — an AI model trained on massive text data to understand and generate human language (e.g., Mistral, GPT, LLaMA) |
| **Embedding** | A list of numbers (vector) that represents the meaning of a piece of text |
| **Vector** | An ordered list of numbers. In this project, each chunk is represented as a vector of 384 numbers |
| **Dimension** | The number of values in a vector. `all-MiniLM-L6-v2` produces 384-dimensional vectors |
| **Chunking** | Splitting a large document into smaller, manageable pieces |
| **Overlap** | The portion of text shared between consecutive chunks to avoid losing context at boundaries |
| **FAISS** | Facebook AI Similarity Search — a library for fast vector similarity search |
| **Index** | A data structure that organizes vectors for fast searching. Like a book index but for embeddings |
| **Cosine Similarity** | A measure of how similar two vectors are based on the angle between them (range: -1 to 1, where 1 = identical) |
| **Inner Product** | A mathematical operation between two vectors. When vectors are normalized, inner product equals cosine similarity |
| **L2 Normalization** | Scaling a vector so its length becomes 1.0, making inner product equivalent to cosine similarity |
| **Top-K** | The number of most-similar results to retrieve. This project uses K=5 |
| **Semantic Search** | Finding information based on meaning rather than exact keyword matching |
| **Prompt** | The text sent to an LLM as input. In RAG, it includes retrieved context + the user's question |
| **Prompt Engineering** | The practice of designing prompts to get better responses from LLMs |
| **Hallucination** | When an LLM generates information that sounds correct but is actually made up |
| **Context Window** | The maximum amount of text an LLM can process in a single request |
| **Token** | A unit of text (roughly a word or part of a word) that LLMs process |
| **Ollama** | A tool for running LLMs locally on your machine |
| **Mistral** | An open-source LLM used in this project for generating answers |
| **SentenceTransformers** | A Python library for creating sentence embeddings using pre-trained models |
| **all-MiniLM-L6-v2** | A small, fast embedding model that produces 384-dimensional vectors |
| **pypdf** | A Python library for reading and extracting text from PDF files |
| **FAISS IndexFlatIP** | A brute-force FAISS index that uses inner product for similarity search |
| **Pickle (.pkl)** | A Python format for saving objects to disk. Used here to save text chunks |
| **FastAPI** | A modern Python web framework for building REST APIs |
| **CRUD** | Create, Read, Update, Delete — the four fundamental data operations |
| **REST API** | An interface that allows programs to communicate over HTTP using standard methods (GET, POST, PUT, DELETE) |
| **Uvicorn** | An ASGI server used to run FastAPI applications |
| **pyodbc** | A Python library for connecting to databases (like SQL Server) using ODBC drivers |
| **ASGI** | Asynchronous Server Gateway Interface — a standard for Python web servers |
| **Swagger UI** | An auto-generated interactive API documentation page (available at `/docs` in FastAPI) |
| **Virtual Environment (venv)** | An isolated Python environment that keeps project dependencies separate from your system Python |
| **Fine-tuning** | Retraining an existing model on your specific data. RAG is an alternative to this |
| **Cross-encoder** | A model that takes a pair of texts and directly scores their relevance. More accurate than bi-encoders but slower |
| **BM25** | A traditional keyword-based search algorithm often combined with vector search in hybrid systems |
| **Vector Database** | A database specifically designed to store and search vector embeddings (e.g., ChromaDB, Pinecone, Weaviate) |
| **OCR** | Optical Character Recognition — converting images of text into actual text data |
| **Parameterized Query** | A SQL query that uses placeholders (`?`) instead of directly inserting user input, preventing SQL injection |

---

> **You've reached the end of the guide.** If you understood most of this, you have a solid grasp of how a basic RAG system works. The best next step is to experiment — change the chunk size, try different models, add more PDFs, and see how the answers change. Learning by doing is the fastest way to master these concepts.
