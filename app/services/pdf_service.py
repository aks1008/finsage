
import fitz  # PyMuPDF
import pdfplumber
from typing import Tuple, Dict
import tempfile

class PDFService:
    async def extract_text(self, file) -> Tuple[str, Dict]:
        meta = {"filename": file.filename}
        # Save file to temp
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        # Try text extraction
        text = self._extract_text_pymupdf(tmp_path)
        if not text.strip():
            text = self._extract_text_pdfplumber(tmp_path)
        return text, meta

    def _extract_text_pymupdf(self, path):
        try:
            doc = fitz.open(path)
            return "\n".join(page.get_text() for page in doc)
        except Exception:
            return ""

    def _extract_text_pdfplumber(self, path):
        try:
            with pdfplumber.open(path) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
        except Exception:
            return ""
