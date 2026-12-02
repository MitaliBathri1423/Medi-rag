
import time
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from retrieval import retrieve_chunks


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

GENERATION_MODEL = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 2. INITIALIZE GEMINI CLIENT
# --------------------------------------------------

gemini_client = genai.Client(
    api_key=GEMINI_API_KEY
)


# --------------------------------------------------
# 3. SYSTEM INSTRUCTION
# --------------------------------------------------

SYSTEM_INSTRUCTION = """
You are a healthcare information assistant.

Your task is to answer the user's question using ONLY
the retrieved context provided to you.

Follow these rules strictly:

1. Use only information available in the retrieved context.
2. Do not introduce external medical knowledge.
3. Do not invent facts, statistics, recommendations,
   or medical information.
4. If the context does not contain enough information,
   clearly state that the provided document does not
   contain sufficient information.
5. Explain information in clear, simple language.
6. Organize answers using bullet points when useful.
7. Cite the source page after relevant statements
   using the format [Page X].
8. Only cite page numbers present in the retrieved context.
9. Do not provide personal diagnoses or prescribe medication.
10. Do not change the meaning of the source material.
"""


# --------------------------------------------------
# 4. GENERATE RESPONSE WITH RETRY
# --------------------------------------------------

def generate_with_retry(prompt, max_retries=3):

    for attempt in range(max_retries):

        print(
            f"\nGemini API attempt {attempt + 1}/{max_retries}",
            flush=True
        )

        try:

            response = gemini_client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt,
                config={
                    "system_instruction": SYSTEM_INSTRUCTION,
                    "temperature": 0.2
                }
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response.")

            print("Gemini API request successful.", flush=True)

            return response.text

        except Exception as error:

            error_message = str(error)

            print(f"API Error: {error_message}", flush=True)

            is_temporary_error = (
                "503" in error_message
                or "UNAVAILABLE" in error_message
                or "504" in error_message
            )

            if not is_temporary_error or attempt == max_retries - 1:
                raise

            wait_time = 2 ** (attempt + 1)

            print(
                f"Retrying in {wait_time} seconds...",
                flush=True
            )

            time.sleep(wait_time)


# --------------------------------------------------
# 5. BUILD PROMPT
# --------------------------------------------------

def build_prompt(question, retrieved_chunks):

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        metadata = chunk["metadata"]

        page = metadata.get("page", "Unknown")
        section = metadata.get("section", "Unknown")

        context_part = f"""
CHUNK {index}
Page: {page}
Section: {section}

Content:
{chunk["text"]}
"""

        context_parts.append(context_part)

    context = "\n\n".join(context_parts)

    prompt = f"""
Retrieved Document Context:

{context}

User Question:
{question}

Generate a clear answer based only on the retrieved context.
Include source page citations.
"""

    return prompt


# --------------------------------------------------
# 6. GENERATE ANSWER
# --------------------------------------------------

def generate_answer(question):

    print("\n[1] Generating query embedding...", flush=True)

    retrieved_chunks = retrieve_chunks(question)

    print("[2] Retrieved chunks successfully.", flush=True)

    if not retrieved_chunks:
        return {
            "answer": "No relevant information was found in the document.",
            "sources": []
        }

    print("[3] Building prompt...", flush=True)

    prompt = build_prompt(question, retrieved_chunks)

    print("[4] Sending request to Gemini...", flush=True)

    answer = generate_with_retry(prompt)

    print("[5] Gemini response received.", flush=True)

    # Extract unique source pages from retrieved chunks
    sources = sorted({
        chunk["metadata"].get("page")
        for chunk in retrieved_chunks
        if chunk["metadata"].get("page") is not None
    })

    return {
        "answer": answer,
        "sources": sources
    }


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\nHealthcare RAG Assistant")
    print("=" * 50)

    while True:

        question = input(
            "\nAsk your question (type 'exit' to quit): "
        )

        if question.strip().lower() == "exit":
            print("Exiting assistant...")
            break

        if not question.strip():
            print("Please enter a valid question.")
            continue

        try:

            result = generate_answer(question)

            print("\nGenerated Answer:")
            print("-" * 50)

            print(result["answer"])

            print("\nRetrieved Source Pages:")
            print(result["sources"])

        except Exception as error:

            print("\nError:", error)


