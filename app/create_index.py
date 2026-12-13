import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

pc.create_index(
    name="agentic-rag-v2",
    dimension=3072,  # change to match your embedding model
    metric="cosine",  # use "dotproduct" for hybrid (sparse) search
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)
print(pc.describe_index("agentic-rag-v2"))
