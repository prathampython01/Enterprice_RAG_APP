import os
from dotenv import load_dotenv
from functools import lru_cache
from pydantic_settings import BaseSettings

load_dotenv()

class Setting(BaseSettings):

    google_api_key: str
    groq_api_key:str 
    groq_fallback_api_Key:str

    pinecone_api_key: str
    pinecone_index_name: str = "agentic-rag-v2"
    pinecone_namespace: str = 'rag-app'
    pinecone_env: str = 'us-east-1'
    pinecone_cloud:str = 'aws'

    groq_model: str =  "llama-3.3-70b-versatile"


os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

settings = Setting()
