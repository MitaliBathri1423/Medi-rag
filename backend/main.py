
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from generation import generate_answer


# ==========================================
# 1. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="MediRAG API",
    description="Healthcare RAG Assistant API",
    version="1.0.0"
)


# ==========================================
# 2. CONFIGURE CORS
# ==========================================

import os

FRONTEND_URL = os.getenv(
    "FRONTEND_URL",
    "http://127.0.0.1:5500"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        FRONTEND_URL,
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 3. REQUEST SCHEMA
# ==========================================

class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="Healthcare question from the user"
    )


# ==========================================
# 4. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/")
def health_check():
    return {
        "status": "online",
        "message": "MediRAG API is running"
    }


# ==========================================
# 5. CHAT ENDPOINT
# ==========================================

@app.post("/chat")
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:

        # Call existing RAG pipeline
        result = generate_answer(question)

        return {
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except Exception as error:

        print(f"Error during RAG generation: {error}")

        raise HTTPException(
            status_code=500,
            detail="Failed to generate an answer"
        )
