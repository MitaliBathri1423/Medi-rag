
import os
import json
import time
import chromadb

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

BACKEND_DIR = Path(__file__).resolve().parent

ENV_PATH = BASE_DIR / ".env"
CHUNKS_PATH = BASE_DIR / "data" / "chunks.json"
CHROMA_PATH = BACKEND_DIR / "chromadb"

load_dotenv(ENV_PATH, override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found")

client = genai.Client(api_key=GEMINI_API_KEY.strip())

EMBEDDING_MODEL = "gemini-embedding-001"

BATCH_SIZE = 50

COLLECTION_NAME = "hypertension_manual"


# --------------------------------------------------
# 2. Load chunks
# --------------------------------------------------

def load_chunks():

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_PATH}"
        )

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError("No chunks found in JSON file")

    print(f"Loaded {len(chunks)} chunks")

    return chunks


# --------------------------------------------------
# 3. Generate final document embeddings
# --------------------------------------------------

def generate_chunk_embeddings(chunks):

    all_embeddings = []

    total_chunks = len(chunks)

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        batch_number = start // BATCH_SIZE + 1

        print(
            f"Embedding batch {batch_number}: "
            f"{len(texts)} chunks"
        )

        for attempt in range(5):

            try:

                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        title="Hypertension Education Manual"
                    )
                )

                if (
                    response.embeddings is None
                    or len(response.embeddings) != len(texts)
                ):
                    raise RuntimeError(
                        "Unexpected embedding count returned"
                    )

                batch_embeddings = [
                    embedding.values
                    for embedding in response.embeddings
                ]

                all_embeddings.extend(batch_embeddings)

                break

            except Exception as error:

                message = str(error)

                is_rate_limit = (
                    "429" in message
                    or "RESOURCE_EXHAUSTED" in message
                )

                if attempt == 4:
                    raise RuntimeError(
                        f"Embedding failed: {error}"
                    ) from error

                wait_time = (
                    10 * (attempt + 1)
                    if is_rate_limit
                    else 2 ** (attempt + 1)
                )

                print(
                    f"Request failed. Retrying in "
                    f"{wait_time} seconds..."
                )

                time.sleep(wait_time)

        # Avoid sending requests too rapidly
        time.sleep(1)

    print(
        f"\nGenerated {len(all_embeddings)} chunk embeddings"
    )

    return all_embeddings


# --------------------------------------------------
# 4. Initialize ChromaDB
# --------------------------------------------------

def initialize_chromadb():

    chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "Hypertension education manual",
            "hnsw:space": "cosine"
        }
    )

    print("ChromaDB initialized successfully")

    return collection


# --------------------------------------------------
# 5. Store vectors in ChromaDB
# --------------------------------------------------

def store_chunks(collection, chunks, embeddings):

    if not (
        len(chunks) == len(embeddings)
    ):
        raise ValueError(
            "Chunk and embedding counts do not match"
        )

    for start in range(0, len(chunks), BATCH_SIZE):

        batch_chunks = chunks[start:start + BATCH_SIZE]

        batch_embeddings = embeddings[
            start:start + BATCH_SIZE
        ]

        ids = [
            chunk["chunk_id"]
            for chunk in batch_chunks
        ]

        documents = [
            chunk["text"]
            for chunk in batch_chunks
        ]

        metadatas = [
            chunk["metadata"]
            for chunk in batch_chunks
        ]

        collection.upsert(
            ids=ids,
            embeddings=batch_embeddings,
            documents=documents,
            metadatas=metadatas
        )

        print(
            f"Stored {min(start + len(batch_chunks), len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    print("\nAll chunks stored successfully")


# --------------------------------------------------
# 6. Verify storage
# --------------------------------------------------

def verify_collection(collection):

    total_records = collection.count()

    print("\n" + "=" * 50)
    print("CHROMADB VERIFICATION")
    print("=" * 50)

    print("Collection:", COLLECTION_NAME)

    print("Total stored vectors:", total_records)

    sample = collection.peek(limit=3)

    print("\nSample stored IDs:")

    for chunk_id in sample["ids"]:
        print(chunk_id)

    print("=" * 50)

    return total_records


# --------------------------------------------------
# 7. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("\nStarting vector indexing pipeline...")

    # Load final semantic chunks
    chunks = load_chunks()

    # Generate document embeddings
    embeddings = generate_chunk_embeddings(chunks)

    # Initialize persistent ChromaDB
    collection = initialize_chromadb()

    # Store vectors, text and metadata
    store_chunks(
        collection,
        chunks,
        embeddings
    )

    # Verify records
    stored_count = verify_collection(collection)

    if stored_count < len(chunks):
        raise RuntimeError(
            "Some chunks may not have been stored correctly"
        )

    print("\nVector indexing completed successfully!")
