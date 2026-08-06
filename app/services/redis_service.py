import os
import sys
import redis
from dotenv import load_dotenv

# Fix Windows console encoding for emojis
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables from the existing .env file
load_dotenv()

# Read Redis configuration
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_USERNAME = os.getenv("REDIS_USERNAME", "default")
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "")
REDIS_DB = os.getenv("REDIS_DB", "0")

# Create a singleton Redis client
redis_client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    username=REDIS_USERNAME,
    password=REDIS_PASSWORD,
    db=REDIS_DB,
    decode_responses=True
)

def check_redis_connection():
    """
    Ping the Redis server to check the connection.
    Prints a success message if connected, otherwise prints the error.
    """
    try:
        redis_client.ping()
        print("✅ Redis Connected Successfully!")
    except Exception as e:
        print(f"❌ Redis Connection Failed: {e}")
