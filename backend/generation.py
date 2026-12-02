 
import time
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from retrieval import retrieve_chunks, is_query_relevant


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
   contain sufficient information to answer the question.
5. If the user asks for recent or future information,
   such as 2026 guidelines, do not assume that older
   references provide current recommendations.
6. Do not treat a reference or citation title as proof
   that the retrieved document contains the full guideline.
7. Explain information in clear, simple language.
8. Organize answers using bullet points when useful.
9. Cite the source page after relevant statements
   using the format [Page X].
10. Only cite page numbers present in the retrieved context.
11. Do not provide personal diagnoses or prescribe medication.
12. Do not change the meaning of the source material.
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

            error_message = str(error).upper()

            print(f"API Error: {error}", flush=True)

            is_temporary_error = any(
                error_code in error_message
                for error_code in [
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "INTERNAL",
                    "503",
                    "UNAVAILABLE",
                    "504"
                ]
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

Before answering, check whether the retrieved context
actually contains enough information to answer the question.

If the information is missing, incomplete, outdated,
or does not support the requested answer, clearly say
that the provided document does not contain sufficient
information.

Include source page citations for factual statements.
"""

    return prompt


# --------------------------------------------------
# 6. DETECT GREETINGS
# --------------------------------------------------

def detect_greeting(question):

    normalized_question = question.lower().strip()

    normalized_question = re.sub(
        r"[^\w\s]",
        "",
        normalized_question
    )

    greeting_patterns = [
        r"^(hi+|hello+|hey+)$",
        r"^(good morning|good afternoon|good evening)$",
        r"^(hi+ there|hello there|hey there)$",
        r"^(hii+|heyy+)$"
    ]

    for pattern in greeting_patterns:

        if re.fullmatch(pattern, normalized_question):
            return True

    return False


# --------------------------------------------------
# 7. GENERATE ANSWER
# --------------------------------------------------

def generate_answer(question):

    question = question.strip()

    # STEP 1: Check whether the input is a simple greeting

    if detect_greeting(question):

        return {
            "answer": (
                "Hello! Welcome to MediRAG. "
                "I'm here to help you with questions "
                "about hypertension. What would you like to know?"
            ),
            "sources": []
        }

    # STEP 2: Generate query embedding and retrieve chunks

    print("\n[1] Generating query embedding...", flush=True)

    retrieved_chunks = retrieve_chunks(question)

    print("[2] Retrieved chunks successfully.", flush=True)

    # STEP 3: Check retrieval relevance

    print("[3] Checking query relevance...", flush=True)

    if not is_query_relevant(retrieved_chunks):

        print(
            "Query rejected: Outside knowledge base scope.",
            flush=True
        )

        return {
            "answer": (
                "I'm sorry, but I can only answer questions "
                "related to hypertension using the provided "
                "healthcare document. Please ask a relevant question."
            ),
            "sources": []
        }

    print("Query is relevant.", flush=True)

    # STEP 4: Build prompt

    print("[4] Building prompt...", flush=True)

    prompt = build_prompt(question, retrieved_chunks)

    # STEP 5: Generate answer using Gemini

    print("[5] Sending request to Gemini...", flush=True)

    answer = generate_with_retry(prompt)

    print("[6] Gemini response received.", flush=True)

    # STEP 6: Extract unique source pages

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
# 8. MAIN EXECUTION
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
