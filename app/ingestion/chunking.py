from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logfire


def chunk_text(text: str, chunk_size: int = 1500, chunk_overlap: int = 200) -> List[str]:
    """
    Split by paragraphs, falling back to lines, sentences, words
    and characters so chunks stay within chunk_size.
    """
    with logfire.span("✂️ Text Chunking", text_length=len(text)):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator="end",
        )
        chunks = splitter.split_text(text.replace("\r\n", "\n"))
        logfire.info("✅ Generated {count} chunks", count=len(chunks))
        return chunks
