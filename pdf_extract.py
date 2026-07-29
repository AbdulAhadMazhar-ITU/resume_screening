"""Extract plain text from PDF bytes for the screening pipeline."""
from __future__ import annotations

from io import BytesIO


def extract_text_from_pdf(data: bytes) -> str:
    """
    Pull text from all pages. Returns empty string if nothing could be read
    (scanned PDFs without OCR may yield little or no text).
    """
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    parts: list[str] = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            parts.append(t)
    return "\n".join(parts).strip()
