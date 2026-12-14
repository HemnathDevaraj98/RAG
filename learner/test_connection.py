from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
import os

load_dotenv()

# Test OpenAI
client = OpenAI()
print("OpenAI connection successful")

# Test Qdrant
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ.get("QDRANT_API_KEY")
)

print("Qdrant connection successful")
print(qdrant.get_collections())