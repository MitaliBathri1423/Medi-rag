
import os
import re
import time
import numpy as np
import pymupdf
import json 

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / ".env"
PDF_PATH = BASE_DIR / "data" / "sample.pdf"

# Explicitly load .env from project root
load_dotenv(dotenv_path=ENV_PATH, override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY or not GEMINI_API_KEY.strip():
    raise ValueError(
        f"GEMINI_API_KEY not found. Checked: {ENV_PATH}"
    )

print("Environment file exists:", ENV_PATH.exists())
print("Gemini API key loaded:", True)

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY.strip())

EMBEDDING_MODEL = "gemini-embedding-001"

MAX_CHUNK_SIZE = 1000
PERCENTILE_THRESHOLD = 75
EMBEDDING_BATCH_SIZE = 50


# --------------------------------------------------
# 2. Structure detection
# --------------------------------------------------

def is_heading(line):

    line = line.strip()

    if not line:
        return False

    # Ignore long lines
    if len(line) > 100:
        return False

    # Ignore complete sentences
    if line.endswith((".", "?", "!", ";", ",")):
        return False

    words = line.split()

    # Ignore lines containing too many words
    if len(words) > 12:
        return False

    # Detect uppercase headings
    is_uppercase = (
        line.isupper()
        and any(char.isalpha() for char in line)
    )

    # Detect title-case headings, including single-word headings
    is_title_case = (
        line.istitle()
        and len(line) >= 3
    )

    return is_uppercase or is_title_case


def extract_sections(page_text):

    lines = page_text.splitlines()

    sections = []

    current_section = "Unsectioned"
    current_paragraph = []

    def save_paragraph():

        if current_paragraph:

            paragraph_text = " ".join(
                current_paragraph
            ).strip()

            if paragraph_text:

                sections.append({
                    "section": current_section,
                    "text": paragraph_text
                })

            current_paragraph.clear()

    for line in lines:

        line = line.strip()

        if not line:
            save_paragraph()
            continue

        if is_heading(line):

            save_paragraph()

            current_section = line
            continue

        current_paragraph.append(line)

    save_paragraph()

    return sections


# --------------------------------------------------
# 3. Sentence segmentation
# --------------------------------------------------

def split_sentences(text):

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    # Protect common abbreviations so they are not
    # incorrectly treated as sentence boundaries.

    abbreviations = [
        "e.g.",
        "i.e.",
        "Dr.",
        "Mr.",
        "Mrs.",
        "Ms.",
        "Prof.",
        "No.",
        "vs.",
        "etc."
    ]

    protected = {}

    for index, abbreviation in enumerate(abbreviations):

        placeholder = f"ABBREVIATION{index}TOKEN"

        pattern = re.escape(abbreviation)

        text = re.sub(
            pattern,
            placeholder,
            text,
            flags=re.IGNORECASE
        )

        protected[placeholder] = abbreviation

    # Split when punctuation is followed by whitespace
    # and the next sentence starts with an uppercase
    # letter or number.

    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9])",
        text
    )

    # Restore protected abbreviations
    restored_sentences = []

    for sentence in sentences:

        for placeholder, abbreviation in protected.items():

            sentence = sentence.replace(
                placeholder,
                abbreviation
            )

        sentence = sentence.strip()

        if sentence:
            restored_sentences.append(sentence)

    return restored_sentences


# --------------------------------------------------
# 4. Generate Gemini embeddings in batches
# --------------------------------------------------


def generate_sentence_embeddings(sentences):

    if not sentences:
        return np.empty((0, 0), dtype=np.float32)

    all_embeddings = []

    total_sentences = len(sentences)

    total_batches = (
        total_sentences + EMBEDDING_BATCH_SIZE - 1
    ) // EMBEDDING_BATCH_SIZE

    for batch_number, start in enumerate(
        range(0, total_sentences, EMBEDDING_BATCH_SIZE),
        start=1
    ):

        batch = sentences[
            start:start + EMBEDDING_BATCH_SIZE
        ]

        print(
            f"Embedding batch {batch_number}/{total_batches} "
            f"({len(batch)} sentences)"
        )

        for attempt in range(5):

            try:

                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="SEMANTIC_SIMILARITY"
                    )
                )

                if (
                    response.embeddings is None
                    or len(response.embeddings) != len(batch)
                ):
                    raise RuntimeError(
                        "Unexpected number of embeddings returned"
                    )

                batch_embeddings = [
                    embedding.values
                    for embedding in response.embeddings
                ]

                all_embeddings.extend(batch_embeddings)

                break

            except Exception as error:

                error_message = str(error)

                is_rate_limit = (
                    "429" in error_message
                    or "RESOURCE_EXHAUSTED" in error_message
                )

                if attempt == 4:
                    raise RuntimeError(
                        f"Embedding failed after 5 attempts: {error}"
                    ) from error

                if is_rate_limit:
                    wait_time = 10 * (attempt + 1)
                else:
                    wait_time = 2 ** (attempt + 1)

                print(
                    f"Embedding request failed: {error_message[:200]}"
                )

                print(
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

        # Small delay between successful batches
        time.sleep(1)

    return np.array(
        all_embeddings,
        dtype=np.float32
    )


# --------------------------------------------------
# 5. Cosine similarity
# --------------------------------------------------

def cosine_similarity(vector_a, vector_b):

    denominator = (
        np.linalg.norm(vector_a) *
        np.linalg.norm(vector_b)
    )

    if denominator == 0:
        return 0.0

    similarity = (
        np.dot(vector_a, vector_b) / denominator
    )

    return float(similarity)


# --------------------------------------------------
# 6. Semantic boundary detection
# --------------------------------------------------

def detect_boundaries(embeddings):

    number_of_sentences = len(embeddings)

    # At least 4 sentence embeddings are required
    # to calculate a reasonably useful percentile
    # from 3 adjacent-sentence distances.

    if number_of_sentences < 4:

        return (
            [False] * max(0, number_of_sentences - 1),
            None
        )

    similarities = []

    # Compare each sentence with the next sentence
    for index in range(number_of_sentences - 1):

        similarity = cosine_similarity(
            embeddings[index],
            embeddings[index + 1]
        )

        similarities.append(similarity)

    # Convert similarity into semantic distance
    distances = [
        1.0 - similarity
        for similarity in similarities
    ]

    # Adaptive threshold using percentile
    threshold = float(
        np.percentile(
            distances,
            PERCENTILE_THRESHOLD
        )
    )

    # A larger distance indicates a larger
    # semantic change between adjacent sentences.
    #
    # Strict > avoids creating boundaries when
    # multiple distances are equal to the threshold.

    boundaries = [
        distance > threshold
        for distance in distances
    ]

    return boundaries, threshold


# --------------------------------------------------
# 7. Split oversized sentences
# --------------------------------------------------

def split_oversized_sentence(
    sentence,
    max_chunk_size=MAX_CHUNK_SIZE
):

    if len(sentence) <= max_chunk_size:
        return [sentence]

    words = sentence.split()

    parts = []
    current_part = ""

    for word in words:

        candidate = (
            f"{current_part} {word}".strip()
        )

        if len(candidate) <= max_chunk_size:

            current_part = candidate

        else:

            if current_part:
                parts.append(current_part)

            # Handle an unusually long individual token
            if len(word) > max_chunk_size:

                for start in range(
                    0,
                    len(word),
                    max_chunk_size
                ):

                    parts.append(
                        word[start:start + max_chunk_size]
                    )

                current_part = ""

            else:
                current_part = word

    if current_part:
        parts.append(current_part)

    return parts


# --------------------------------------------------
# 8. Build chunks
# --------------------------------------------------

def build_chunks(
    sentences,
    boundaries,
    max_chunk_size=MAX_CHUNK_SIZE
):

    chunks = []
    current_chunk = ""

    def save_chunk():

        nonlocal current_chunk

        if current_chunk:

            chunks.append(current_chunk.strip())

            current_chunk = ""

    for index, sentence in enumerate(sentences):

        # Ensure an individual sentence cannot
        # exceed the maximum chunk size.
        sentence_parts = split_oversized_sentence(
            sentence,
            max_chunk_size
        )

        for part in sentence_parts:

            candidate = (
                f"{current_chunk} {part}".strip()
            )

            # Enforce maximum character limit
            if (
                current_chunk
                and len(candidate) > max_chunk_size
            ):

                save_chunk()

            current_chunk = (
                f"{current_chunk} {part}".strip()
            )

        # Split at semantic boundaries
        if (
            index < len(boundaries)
            and boundaries[index]
        ):

            save_chunk()

    save_chunk()

    return chunks


# --------------------------------------------------
# 9. Main semantic chunking pipeline
# --------------------------------------------------

def semantic_chunk_pages(pages, source):

    all_chunks = []

    for page in pages:

        page_number = page["page"]
        page_text = page["text"]

        if not page_text.strip():
            print(
                f"Skipping page {page_number}: no extractable text"
            )
            continue

        print(
            f"\nProcessing page {page_number}"
        )

        # Step 1: Extract logical sections
        sections = extract_sections(page_text)

        for section in sections:

            section_name = section["section"]

            # Step 2: Split section into sentences
            sentences = split_sentences(
                section["text"]
            )

            if not sentences:
                continue

            print(
                f"Section: {section_name}"
            )

            print(
                f"Sentences: {len(sentences)}"
            )

            # Step 3: Generate sentence embeddings
            embeddings = generate_sentence_embeddings(
                sentences
            )

            # Step 4: Detect semantic boundaries
            boundaries, threshold = detect_boundaries(
                embeddings
            )

            # Step 5: Build chunks
            chunks = build_chunks(
                sentences,
                boundaries,
                MAX_CHUNK_SIZE
            )

            # Step 6: Store chunk text and metadata
            for chunk_index, chunk_text in enumerate(
                chunks,
                start=1
            ):

                chunk_id = (
                    f"{Path(source).stem}_"
                    f"page_{page_number}_"
                    f"chunk_{len(all_chunks) + 1}"
                )

                metadata = {

                    "source": source,

                    "page": page_number,

                    "section": section_name,

                    "chunk_index": chunk_index,

                    "boundary_percentile": (
                        PERCENTILE_THRESHOLD
                    )

                }

                # ChromaDB metadata should not contain None.
                # Only add the threshold when it exists.
                if threshold is not None:

                    metadata[
                        "similarity_distance_threshold"
                    ] = threshold

                all_chunks.append({

                    "chunk_id": chunk_id,

                    "text": chunk_text,

                    "metadata": metadata

                })

    return all_chunks


# --------------------------------------------------
# 10. PDF ingestion
# --------------------------------------------------

def load_pdf_pages(pdf_path):

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    pages = []

    with pymupdf.open(pdf_path) as doc:

        total_pages = len(doc)

        print(
            f"\nPDF loaded successfully: {pdf_path.name}"
        )

        print(
            f"Total PDF pages: {total_pages}"
        )

        for page_number, page in enumerate(doc, start=1):

            page_text = page.get_text("text").strip()

            pages.append({

                "page": page_number,

                "text": page_text

            })

    return pages


# --------------------------------------------------
# 11. Testing
# --------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("SEMANTIC CHUNKING PIPELINE")
    print("=" * 60)

    print(
        "\nProject root:",
        BASE_DIR
    )

    print(
        "PDF path:",
        PDF_PATH
    )

    print(
        "Environment file:",
        ENV_PATH
    )

    # Step 1: Load PDF
    pages = load_pdf_pages(PDF_PATH)

    # Step 2: Run semantic chunking
    chunks = semantic_chunk_pages(
        pages,
        source=PDF_PATH.name
    )

    # Save chunks for the vector indexing stage
    CHUNKS_PATH = BASE_DIR / "data" / "chunks.json"

    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nChunks saved successfully: {CHUNKS_PATH}")

    # Step 3: Display results
    print("\n" + "=" * 60)

    print(
        f"Total PDF pages: {len(pages)}"
    )

    print(
        f"Total semantic chunks: {len(chunks)}"
    )

    print("=" * 60)

    # Validate maximum chunk size
    oversized_chunks = [
        chunk
        for chunk in chunks
        if len(chunk["text"]) > MAX_CHUNK_SIZE
    ]

    print(
        f"Oversized chunks: {len(oversized_chunks)}"
    )

    # Display first 5 chunks
    for chunk in chunks[:5]:

        print("\n" + "-" * 60)

        print(
            "Chunk ID:",
            chunk["chunk_id"]
        )

        print(
            "Metadata:",
            chunk["metadata"]
        )

        print(
            "Character count:",
            len(chunk["text"])
        )

        print("-" * 60)

        print(chunk["text"])

    print("\nSemantic chunking completed.")
 