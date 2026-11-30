
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-3.1-flash-lite"

try:
    response = client.models.generate_content(
        model=MODEL,
        contents="Explain hypertension in two sentences."
    )

    print("\nModel:", MODEL)
    print("\nGenerated response:")
    print(response.text)

except Exception as error:
    print("\nGeneration failed:")
    print(error)
