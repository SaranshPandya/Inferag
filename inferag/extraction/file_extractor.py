import io
from pathlib import Path
from typing import List, NamedTuple, Optional

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from docx.table import Table
from pypdf import PdfReader

TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".csv", ".tsv", ".json", ".yaml", ".yml", ".log"}
HTML_EXTENSIONS = {".html", ".htm"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | HTML_EXTENSIONS | {".pdf", ".docx"}


class ExtractionError(Exception):
    """The file can't be turned into text; the message is safe to show to the user."""


class Section(NamedTuple):
    text: str
    page: Optional[int] = None


def extract_file(filename: str, data: bytes) -> List[Section]:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(
            f"Unsupported file type '{extension}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    try:
        if extension == ".pdf":
            sections = _extract_pdf(data)
        elif extension == ".docx":
            sections = [Section(_extract_docx(data))]
        elif extension in HTML_EXTENSIONS:
            sections = [Section(_extract_html(data))]
        else:
            sections = [Section(_decode(data))]
    except Exception as e:
        raise ExtractionError(f"Could not read file: {e}") from e

    sections = [s for s in sections if s.text.strip()]
    if not sections:
        raise ExtractionError("No text found in file (scanned PDFs need OCR first)")
    return sections


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _extract_pdf(data: bytes) -> List[Section]:
    reader = PdfReader(io.BytesIO(data))
    return [
        Section(page.extract_text() or "", number)
        for number, page in enumerate(reader.pages, start=1)
    ]


def _extract_docx(data: bytes) -> str:
    parts = []
    for block in DocxDocument(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            parts.extend(" | ".join(cell.text for cell in row.cells) for row in block.rows)
        else:
            parts.append(block.text)
    return "\n".join(parts)


def _extract_html(data: bytes) -> str:
    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text("\n")
