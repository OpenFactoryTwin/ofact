# document_adapter.py
from pathlib import Path


class DocumentAdapter:
    """
    Passive loader for unstructured sources (PDF, Markdown, Word).
    Output: raw str — needs a KnowledgeExtractor to become useful.
    """

    def __init__(self, file_path: str | Path, encoding: str = "utf-8"):
        self.file_path = Path(file_path)
        self.encoding = encoding

    @property
    def source_identifier(self) -> str:
        return str(self.file_path)

    def load(self) -> str:
        suffix = self.file_path.suffix.lower()
        if suffix == ".md":
            return self.file_path.read_text(encoding=self.encoding)
        elif suffix == ".pdf":
            return self._load_pdf()
        elif suffix in (".docx", ".doc"):
            return self._load_word()
        raise ValueError(f"Unsupported format: {suffix}")

    def _load_pdf(self) -> str:
        import pypdf

        reader = pypdf.PdfReader(str(self.file_path))
        return "\n".join(page.extract_text() for page in reader.pages)

    def _load_word(self) -> str:
        import docx

        doc = docx.Document(str(self.file_path))
        return "\n".join(p.text for p in doc.paragraphs)

    def _load_excel(self) -> str:
        import docx

        doc = docx.Document(str(self.file_path))
        return "\n".join(p.text for p in doc.paragraphs)
