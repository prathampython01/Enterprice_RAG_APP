"""
Google Gemini embeddings for ingestion and retrieval.
"""

from functools import lru_cache

import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings

MODEL_NAME = "gemini-embedding-2"
EMBEDDING_DIM = 3072
BATCH_SIZE = 25


@lru_cache(maxsize=1)
def _get_model() -> GoogleGenerativeAIEmbeddings:
    """Create and cache the embedding model."""
    with logfire.span("Initialize embedding model", model=MODEL_NAME):
        return GoogleGenerativeAIEmbeddings(
            model=MODEL_NAME,
            output_dimensionality=EMBEDDING_DIM,
        )


def get_embedding_dim() -> int:
    return EMBEDDING_DIM


def embed_query(query: str) -> list[float]:
    """Generate an embedding for a search query."""

    with logfire.span("Embed query", model=MODEL_NAME):
        try:
            vector = _get_model().embed_query(query)

            logfire.info(
                "Query embedding generated",
                dimensions=len(vector),
            )

            return vector

        except Exception:
            logfire.exception("Query embedding failed")
            raise


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for document chunks in batches."""

    all_embeddings = []

    logfire.info(
        "Document embedding started",
        total_texts=len(texts),
        batch_size=BATCH_SIZE,
    )

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]

        with logfire.span(
            "Embed document batch",
            model=MODEL_NAME,
            batch_number=(i // BATCH_SIZE) + 1,
            start=i,
            size=len(batch),
        ):
            try:
                vectors = _get_model().embed_documents(batch)

                if len(vectors) != len(batch):
                    raise RuntimeError(
                        f"Expected {len(batch)} vectors, got {len(vectors)}"
                    )

                all_embeddings.extend(vectors)

                logfire.info(
                    "Embedding batch completed",
                    vectors=len(vectors),
                    dimensions=len(vectors[0]) if vectors else 0,
                )

            except Exception:
                logfire.exception(
                    "Embedding batch failed",
                    batch_start=i,
                    batch_size=len(batch),
                )
                raise

    logfire.info(
        "Document embedding completed",
        total_vectors=len(all_embeddings),
    )

    return all_embeddings
