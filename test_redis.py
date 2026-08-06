from app.services.redis_service import redis_client, check_redis_connection

def test_redis():
    # 1. Call the connection check
    check_redis_connection()

    # 2. Store test data
    key = "test"
    value = "Hello Redis"
    redis_client.set(key, value)

    # 3. Read the value back
    retrieved_value = redis_client.get(key)

    # 4. Print the retrieved value
    print(retrieved_value)

if __name__ == "__main__":
    test_redis()
