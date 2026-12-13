import logfire
from dotenv import load_dotenv

load_dotenv()

logfire.configure(
    service_name="enterprise-rag",
    send_to_logfire=True,
)

logfire.info("Logfire connection test")

with logfire.span("Test ingestion"):
    logfire.info("Embedding test started")
    logfire.info("Embedding test completed")

print("Test completed")
