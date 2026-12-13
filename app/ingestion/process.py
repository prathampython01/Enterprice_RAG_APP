import os
import sys
import uuid
import json
import logfire

from pinecone import Pinecone, ServerlessSpec

from app.config import settings
from app.retrieval.embedding import embed_texts, get_embedding_dim
from app.ingestion.loader import parse_pdf
from app.ingestion.loader import parse_html
from app.ingestion.loader import parse_text
from app.ingestion.chunking import chunk_text

logfire.configure(service_name="enterprise-rag-service",send_to_logfire=False)

# Local folder where parsed + chunked JSON metadata is saved (replaces GCS processed bucket)
PROCESSED_DATA_DIR = "processed_data"

# 3072-dim vectors are large, so keep each request under Pinecone's 2 MB limit
UPSERT_BATCH_SIZE = 25

# Initialize Pinecone client
pc = Pinecone(api_key=settings.pinecone_api_key)


def ensure_index(wipe: bool = False) -> None:
    """Create the Pinecone index if needed. With wipe=True, delete it first."""
    name = settings.pinecone_index_name

    if wipe and pc.has_index(name):
        with logfire.span("Wiping Index"):
            pc.delete_index(name)
            logfire.info(f"Index '{name}' deleted.")

    dim = get_embedding_dim()

    if not pc.has_index(name):
        pc.create_index(
            name=name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(            
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_env,
            ),
        )
        logfire.info(f"Created index '{name}' ({dim}-dim, cosine).")
        return

    existing_dim = pc.describe_index(name).dimension
    if existing_dim != dim:
        raise ValueError(
            f"Index '{name}' is {existing_dim}-dim but embeddings are {dim}-dim. "
            "Use another index name, or run with --wipe to delete this one."
        )


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def process_file(file_path: str, filename: str, source_type: str, index):
    """Parse → chunk → save locally → embed → index in Pinecone."""
    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            # 1. Extract text based on file extension
            ext = filename.lower().rsplit(".", 1)[-1]
            if ext == "pdf":
                full_text = parse_pdf(file_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)
            elif ext == "txt":
                full_text = parse_text(file_path)
            elif ext in ("docx", "pptx"):
                from app.ingestion.loader import parse_office

                full_text = parse_office(file_path)
            else:
                logfire.warning(f"Skipping unsupported file type: {filename}")
                return

            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename} — skipping.")
                return

            # 2. Chunk text
            chunks = chunk_text(full_text)
            if not chunks:
                return

            # 3. Save processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
            }
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Saved processed data → {local_path}")

            # 4. Embed and index in Pinecone
            with logfire.span("Vectorizing & Indexing"):
                embeddings = embed_texts(chunks)
                vectors = [
                    {
                        # Same file and position gives the same ID, so re-runs overwrite
                        "id": str(
                            uuid.uuid5(
                                uuid.NAMESPACE_URL, f"{source_type}/{filename}/{i}"
                            )
                        ),
                        "values": vector,
                        "metadata": {
                            "text": chunk,
                            "source": filename,
                            "source_type": source_type,
                        },
                    }
                    for i, (chunk, vector) in enumerate(zip(chunks, embeddings))
                ]

                for start in range(0, len(vectors), UPSERT_BATCH_SIZE):
                    index.upsert(vectors=vectors[start : start + UPSERT_BATCH_SIZE])

                logfire.info(
                    f"Indexed {len(vectors)} vectors to Pinecone from {filename}."
                )

        except Exception as e:
            logfire.error(f"Failed to process {filename}: {e}")


def process_directory(dir_path: str, source_type: str, index):
    """Process every file in a directory."""
    with logfire.span("Scanning Directory", path=dir_path, source=source_type):
        files = [
            f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))
        ]
        logfire.info(f"Found {len(files)} files in {dir_path}.")
        for filename in files:
            process_file(os.path.join(dir_path, filename), filename, source_type, index)


def run_universal_ingestion(
    base_dir: str, explicit_source_type: str = None, wipe: bool = False
):
    """
    Scan base_dir, map sub-folders to source types, and ingest all documents.
    Pass --wipe to delete and recreate the Pinecone index before ingestion.
    """
    with logfire.span("Universal Ingestion Started", base_directory=base_dir):
        ensure_index(wipe=wipe)
        index = pc.Index(settings.pinecone_index_name)

        # Route to sub-folders or treat the whole dir as one source
        subdirs = [
            d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))
        ]

        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = (
                    "true"
                    if "true" in base_name
                    else "noisy" if "noisy" in base_name else "general"
                )
            logfire.info(
                f"No sub-folders found — processing '{base_dir}' as '{source_type}'."
            )
            process_directory(base_dir, source_type, index)
        else:
            for subdir in subdirs:
                source_type = (
                    "true"
                    if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower() else subdir
                )
                process_directory(os.path.join(base_dir, subdir), source_type, index)


if __name__ == "__main__":
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(
        target_dir, explicit_source_type=explicit_type, wipe=wipe_requested
    )
    logfire.info("Ingestion job completed.")
