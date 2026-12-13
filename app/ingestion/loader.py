import re
from pathlib import Path
import logfire
from bs4 import BeautifulSoup, NavigableString
from pypdf import PdfReader
from unstructured.partition.auto import partition


def parse_html(file_path: str) -> str:
    """
    Parses HTML with BeautifulSoup.
    Removes junk tags and keeps paragraph, list and table structure for RAG.
    """
    with logfire.span("📄 HTML Parsing", filename=file_path):
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f.read(), "html.parser")

            # 1. Remove junk
            for tag in soup(["script", "style", "noscript", "nav", "footer"]):
                tag.decompose()

            # 2. Set <pre> blocks aside so code indentation survives cleanup
            code_blocks = []
            for pre in soup.find_all("pre"):
                code_blocks.append(pre.get_text())
                pre.string = f"\x00{len(code_blocks) - 1}\x00"

            # Collapse source-code line breaks and indentation
            for node in list(soup.find_all(string=True)):
                if type(node) is NavigableString:
                    node.replace_with(re.sub(r"\s+", " ", node))

            # 3. Add line breaks only where the page structure needs them
            for br in soup.find_all("br"):
                br.replace_with("\n")
            for cell in soup.find_all(["td", "th"]):
                cell.insert_after(" | ")
            for row in soup.find_all(["li", "tr"]):
                row.insert_after("\n")
            for block in soup.find_all(
                [
                    "title",
                    "p",
                    "div",
                    "section",
                    "article",
                    "table",
                    "ul",
                    "ol",
                    "pre",
                    "h1",
                    "h2",
                    "h3",
                    "h4",
                    "h5",
                    "h6",
                ]
            ):
                block.insert_before("\n\n")
                block.insert_after("\n\n")

            # 4. Clean up spacing, then put the code blocks back
            lines = (
                re.sub(" {2,}", " ", line).strip().rstrip(" |")
                for line in soup.get_text().split("\n")
            )
            text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
            text = re.sub(
                r"\x00(\d+)\x00", lambda m: code_blocks[int(m.group(1))], text
            )

            logfire.info(f"✅ Extracted {len(text)} characters")
            return text
        except Exception as e:
            logfire.error(f"❌ HTML Parse Failed for {file_path}: {e}")
            raise


def parse_office(file_path: str) -> str:
    """
    Parses Office documents (.docx, .pptx) locally using Unstructured.
    """
    with logfire.span("📄 Office Document Parsing", filename=file_path):
        try:
            elements = partition(filename=file_path)
            full_text = "\n\n".join(str(el) for el in elements if str(el).strip())

            if not full_text:
                logfire.warning(f"⚠️ Unstructured returned empty text for {file_path}")
            else:
                logfire.info(f"✅ Extracted {len(full_text)} characters")

            return full_text
        except Exception as e:
            logfire.error(f"❌ Office Parse Failed for {file_path}: {e}")
            raise


def parse_pdf(file_path: str) -> str:
    """
    Extracts text from a PDF with pypdf.
    Retries blank pages with pdfplumber and keeps the original page order.
    Scanned (image-only) pages need OCR, which is not included here.
    """
    with logfire.span("📄 PDF Parsing", filename=file_path):
        try:
            reader = PdfReader(file_path)
            logfire.info(f"PDF has {len(reader.pages)} pages")

            pages = [page.extract_text() or "" for page in reader.pages]
            blank = [i for i, text in enumerate(pages) if not text.strip()]

            if blank:
                logfire.info(f"Retrying pages {[i + 1 for i in blank]} with pdfplumber")
                try:
                    import pdfplumber

                    with pdfplumber.open(file_path) as pdf:
                        for i in blank:
                            pages[i] = pdf.pages[i].extract_text() or ""
                except Exception as err:
                    logfire.warning(f"pdfplumber fallback failed: {err}")

            empty = [i + 1 for i, text in enumerate(pages) if not text.strip()]
            if empty:
                logfire.warning(
                    f"⚠️ No text on pages {empty}; they may be blank or scanned"
                )

            full_text = "\n\n".join(text.strip() for text in pages if text.strip())
            logfire.info(f"✅ Extracted {len(full_text)} characters")
            return full_text
        except Exception as e:
            logfire.error(f"❌ PDF Parse Failed for {file_path}: {e}")
            raise


def parse_text(file_path: str) -> str:
    """
    Parses plain text and Markdown files.
    """
    with logfire.span("📄 Text Parsing", filename=file_path):
        try:
            with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as f:
                return f.read()
        except Exception as e:
            logfire.error(f"❌ Text Parse Failed for {file_path}: {e}")
            raise


PARSERS = {
    ".pdf": parse_pdf,
    ".html": parse_html,
    ".htm": parse_html,
    ".docx": parse_office,
    ".pptx": parse_office,
    ".txt": parse_text,
    ".md": parse_text,
}


def load_document(file_path: str) -> str:
    """
    Picks the right parser from the file extension.
    """
    ext = Path(file_path).suffix.lower()
    if ext not in PARSERS:
        raise ValueError(f"Unsupported file type: {ext}")
    return PARSERS[ext](file_path)
