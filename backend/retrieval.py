
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / ".env"

BACKEND_DIR = Path(__file__).resolve().parent

CHROMA_PATH = Path(
    os.getenv(
        "CHROMA_PATH",
        str(BACKEND_DIR / "chromadb")
    )
)

load_dotenv(dotenv_path=ENV_PATH, override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")


EMBEDDING_MODEL = "gemini-embedding-001"
COLLECTION_NAME = "hypertension_manual"

TOP_K = 5

# NEW: Maximum allowed cosine distance
MAX_COSINE_DISTANCE = 0.40


# --------------------------------------------------
# 2. INITIALIZE GEMINI
# --------------------------------------------------

gemini_client = genai.Client(
    api_key=GEMINI_API_KEY
)


# --------------------------------------------------
# 3. CONNECT TO CHROMADB
# --------------------------------------------------

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print("Connected to ChromaDB")
print("Total indexed chunks:", collection.count())


# --------------------------------------------------
# 4. GENERATE QUERY EMBEDDING
# --------------------------------------------------

def generate_query_embedding(query: str):

    response = gemini_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    return response.embeddings[0].values


# --------------------------------------------------
# 5. RETRIEVE RELEVANT CHUNKS
# --------------------------------------------------

def retrieve_chunks(query: str, top_k: int = TOP_K):

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if collection.count() == 0:
        raise ValueError("ChromaDB collection is empty.")

    query_embedding = generate_query_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):

        retrieved_chunks.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return retrieved_chunks


# --------------------------------------------------
# 6. CHECK QUERY RELEVANCE (NEW)
# --------------------------------------------------

def is_query_relevant(retrieved_chunks):

    if not retrieved_chunks:
        return False

    # Lowest distance = most similar retrieved chunk
    best_distance = min(
        chunk["distance"]
        for chunk in retrieved_chunks
    )

    print("\nBest cosine distance:", round(best_distance, 4))

    if best_distance > MAX_COSINE_DISTANCE:
        return False

    return True


# --------------------------------------------------
# 7. DISPLAY RETRIEVED RESULTS
# --------------------------------------------------

def display_results(results):

    print("\n" + "=" * 60)
    print("RETRIEVED DOCUMENT CHUNKS")
    print("=" * 60)

    for index, chunk in enumerate(results, start=1):

        metadata = chunk["metadata"]

        print(f"\nResult {index}")
        print("-" * 40)

        print("Chunk ID:", chunk["chunk_id"])
        print("Page:", metadata.get("page", "N/A"))
        print("Section:", metadata.get("section", "N/A"))
        print("Cosine Distance:", round(chunk["distance"], 4))

        print("\nContent:")
        print(chunk["text"])


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    user_query = input("\nEnter your question: ")

    results = retrieve_chunks(user_query)

    if is_query_relevant(results):

        print("\nQuery is relevant to the knowledge base.")

        display_results(results)

    else:

        print("\nSorry, this question appears to be outside "
              "the scope of the hypertension knowledge base.")
