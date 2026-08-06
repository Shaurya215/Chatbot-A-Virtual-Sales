import sys
import requests
import uuid
import time
import json

sys.stdout.reconfigure(encoding='utf-8')

BASE_URL = "http://localhost:8000/api/v1/chat"

def chat(session_id, message):
    print(f"\nUser: {message}")
    try:
        response = requests.post(BASE_URL, json={"session_id": session_id, "message": message})
        response.raise_for_status()
        data = response.json()
        
        reply = data.get("response", data.get("reply", ""))
        intent = data.get("intent", "UNKNOWN")
        products = data.get("products", [])
        
        print(f"Bot [{intent}]: {reply}")
        if products:
            print(f"Products Found: {len(products)}")
            for p in products[:2]:
                print(f"  - {p.get('name')} by {p.get('brand')} (₹{p.get('price')})")
        return data
    except Exception as e:
        print(f"Error: {e}")
        try:
            print(response.text)
        except:
            pass
        return None

print("=== 1. Laptop Flow (Should not restart) ===")
sess1 = str(uuid.uuid4())
chat(sess1, "I want to buy a laptop")
chat(sess1, "1 lakh")
chat(sess1, "gaming")

print("\n=== 2. Goa Situation Flow ===")
sess2 = str(uuid.uuid4())
chat(sess2, "i want to go to goa")
chat(sess2, "sunscreen")

print("\n=== 3. Skincare Flow (Category Mapping) ===")
sess3 = str(uuid.uuid4())
chat(sess3, "Skincare for oily skin")
chat(sess3, "face wash")

print("\n=== 4. Direct Product Flow ===")
sess4 = str(uuid.uuid4())
chat(sess4, "Samsung Galaxy S25 Ultra")

print("\n=== 5. Intent Overrides ===")
sess5 = str(uuid.uuid4())
chat(sess5, "laptop")
chat(sess5, "50k") # Should be Shopping, not General Chat
chat(sess5, "coding") # Should be Shopping, not General Chat

