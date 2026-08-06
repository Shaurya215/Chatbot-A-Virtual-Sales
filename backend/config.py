import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    MONGO_URI: str = os.getenv("MONGO_URI", "")
    DB_NAME: str = os.getenv("MONGO_DB_NAME", "product_recommendation")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "products")
    MONGO_TIMEOUT_MS: int = int(os.getenv("MONGO_TIMEOUT_MS", "5000"))

    @classmethod
    def validate(cls) -> None:
        if not cls.MONGO_URI:
            raise EnvironmentError(
                "MONGO_URI is not set. Please add it to your .env file.\n"
                "Example: MONGO_URI=mongodb+srv://<user>:<password>@cluster.mongodb.net/"
            )


config = Config()
