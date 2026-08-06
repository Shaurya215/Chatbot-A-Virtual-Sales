import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

print("API Key Loaded:", api_key is not None)

client = Groq(api_key=api_key)

try:
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": "Say hello in one sentence."
            }
        ],
        temperature=0.3,
        max_tokens=50
    )

    print("\n✅ Groq API is working!")
    print("Response:")
    print(response.choices[0].message.content)

except Exception as e:
    print("\n❌ Groq API Error:")
    print(type(e).__name__)
    print(e)