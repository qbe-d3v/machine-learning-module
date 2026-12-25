
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. LOAD AND PREPARE DOCUMENTS
# ==========================================

df = pd.read_csv("extracted_documents.csv")

# Remove documents without usable text
df = df.dropna(subset=["text"])
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""]

df = df.reset_index(drop=True)

print("Documents loaded:", len(df))
print("\nAvailable categories:")
print(df["category"].value_counts())


# ==========================================
# 2. LOAD THE EMBEDDING MODEL
# ==========================================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("\nEmbedding model loaded successfully!")


# ==========================================
# 3. GENERATE DOCUMENT EMBEDDINGS
# ==========================================

document_embeddings = embedding_model.encode(
    df["text"].tolist(),
    show_progress_bar=True
)

print("\nDocument embeddings generated successfully!")
print("Embedding shape:", document_embeddings.shape)


# ==========================================
# 4. SEMANTIC SEARCH FUNCTION
# ==========================================

def search_documents(query, top_k=5, category=None):

    # Convert search query into an embedding
    query_embedding = embedding_model.encode([query])

    # Compare query with document embeddings
    similarities = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    # Apply category filtering if requested
    if category:
        candidate_indices = df.index[
            df["category"] == category
        ].to_numpy()
    else:
        candidate_indices = range(len(df))

    # Rank documents by similarity
    ranked_indices = sorted(
        candidate_indices,
        key=lambda i: similarities[i],
        reverse=True
    )[:top_k]

    print("\nSearch results:")

    for index in ranked_indices:
        print("\n----------------------------")
        print("Filename:", df.iloc[index]["filename"])
        print("Category:", df.iloc[index]["category"])
        print("Similarity:", round(float(similarities[index]), 3))


# ==========================================
# 5. TEST THE SEARCH ENGINE
# ==========================================

search_documents(
    "Find past examination questions for Signals and Systems",
    category="past questions"
)
search_documents(
    "I want to study Fourier series and signals"
)
search_documents(
    "Find lecture slides that teach Information Theory, including entropy, information content, source coding and channel capacity"
)