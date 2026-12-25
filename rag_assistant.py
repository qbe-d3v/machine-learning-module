import os
from dotenv import load_dotenv
from google import genai
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. LOAD ACADEMIC DOCUMENTS
# ==========================================

df = pd.read_csv("extracted_documents.csv")

df = df.dropna(subset=["text"])
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]

df = df.reset_index(drop=True)

print("Documents loaded:", len(df))


# ==========================================
# 2. SPLIT DOCUMENTS INTO CHUNKS
# ==========================================

def split_into_chunks(text, chunk_size=180, overlap=40):

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ==========================================
# 3. PROCESS ALL DOCUMENTS
# ==========================================

document_chunks = []

for _, row in df.iterrows():

    chunks = split_into_chunks(row["text"])

    for chunk_number, chunk in enumerate(chunks, start=1):

        document_chunks.append({
            "filename": row["filename"],
            "category": row["category"],
            "chunk_number": chunk_number,
            "text": chunk
        })


chunks_df = pd.DataFrame(document_chunks)

print("\nDocument chunking completed!")
print("Total chunks created:", len(chunks_df))


# ==========================================
# 4. LOAD THE EMBEDDING MODEL
# ==========================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully!")


# ==========================================
# 5. LOAD SAVED CHUNK EMBEDDINGS
# ==========================================

chunk_embeddings = np.load("chunk_embeddings.npy")

print("\nSaved chunk embeddings loaded successfully!")
print("Embedding shape:", chunk_embeddings.shape)

# Ensure the embeddings match the current chunks
if len(chunk_embeddings) != len(chunks_df):

    raise ValueError(
        "The number of saved embeddings does not match "
        "the number of document chunks."
    )


# ==========================================
# 6. RETRIEVE RELEVANT DOCUMENT PASSAGES
# ==========================================


def retrieve_relevant_chunks(query, top_k=5):

    query_embedding = embedding_model.encode(
        [query],
        normalize_embeddings=True
    )

    similarities = cosine_similarity(
        query_embedding,
        chunk_embeddings
    )[0]

    top_indices = similarities.argsort()[::-1][:top_k]

    retrieved_passages = []

    for index in top_indices:

        result = chunks_df.iloc[index]

        retrieved_passages.append(
            f"Source: {result['filename']}\n"
            f"Category: {result['category']}\n"
            f"Content: {result['text']}"
        )

    return "\n\n".join(retrieved_passages)


# ==========================================
# 8. CONNECT TO GEMINI
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)


# ==========================================
# 9. GENERATE GROUNDED AI ANSWERS
# ==========================================

def answer_question(question):

    context = retrieve_relevant_chunks(question)

    prompt = f"""
You are an academic AI assistant for university students.

Answer the student's question using the academic
documents provided below.

Instructions:
- Use the documents as your primary source.
- Explain concepts clearly and accurately.
- Do not invent information that is not supported
  by the provided documents.
- If the documents do not contain enough information,
  say so clearly.
- Use examples where helpful.

ACADEMIC DOCUMENTS:

{context}

STUDENT QUESTION:

{question}
"""

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    print("\nAI ASSISTANT ANSWER:")
    print(response.text)


# ==========================================
# 10. TEST THE AI ASSISTANT
# ==========================================

answer_question(
    "What is entropy in Information Theory, and why is it important?"
)



# ==========================================
# 7. TEST THE RETRIEVAL SYSTEM
# ==========================================

retrieve_relevant_chunks(
    "Explain entropy in Information Theory and how it measures information."
)
# ==========================================
# 8. CONNECT TO GEMINI
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env file!")

client = genai.Client(api_key=api_key)

print("\nGemini client initialized successfully!")


# ==========================================
# 9. TEST GEMINI API
# ==========================================

response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Explain entropy in Information Theory in two sentences."
)

print("\nGemini response:")
print(response.text)