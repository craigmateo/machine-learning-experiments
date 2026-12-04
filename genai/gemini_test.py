import os
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(
    Path(__file__).resolve().parents[1] / ".env",
    override=True
)

API_KEY = os.environ["GEMINI_API_KEY"]
BASE_URL = os.environ["GEMINI_BASE_URL"]
MODEL = "gemini-2.5-flash"

response = requests.post(
    f"{BASE_URL}/v1beta/models/{MODEL}:generateContent",
    params={"key": API_KEY},
    json={
        "contents": [{
            "parts": [{
                "text": "Explain the fundamentals of machine learning."
            }]
        }]
    },
    timeout=60
)

response.raise_for_status()
data = response.json()

print(data["candidates"][0]["content"]["parts"][0]["text"])

print("\n--- Metadata ---")
print("Model:", data.get("modelVersion"))
print("Usage:", data.get("usageMetadata"))