import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options={
        "base_url": os.environ["GEMINI_BASE_URL"]
    },
)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain the fundamentals of machine learning."
)

print(response.text)