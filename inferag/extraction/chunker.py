import re
from typing import List

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks of at most `size` characters.

    Prefers to break at a paragraph, then a line, a sentence, or a word.
    """
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\s*\n\s*\n\s*", "\n\n", text).strip()

    chunks = []
    start = 0
    while len(text) - start > size:
        end = start + size
        for separator in ("\n\n", "\n", ". ", " "):
            # Only accept a break in the second half, so chunks stay a useful size.
            position = text.rfind(separator, start + size // 2, end)
            if position != -1:
                end = position + len(separator)
                break
        chunks.append(text[start:end].strip())

        # Start the overlap on a word boundary where there is one.
        next_start = end - overlap
        space = text.find(" ", next_start, end - 1)
        start = space + 1 if space != -1 else next_start
    chunks.append(text[start:].strip())
    return [chunk for chunk in chunks if chunk]
