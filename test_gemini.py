import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY_2")

print("API Key Loaded:", api_key is not None)

try:
    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Say hello in one sentence."
    )

    print("\n✅ Gemini API is working!")
    print(response.text)

except Exception as e:
    print("\n❌ Gemini API Error:")
    print(type(e).__name__)
    print(e)