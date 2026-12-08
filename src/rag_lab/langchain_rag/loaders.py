"""Ingestion, step 1: turn files into LangChain Documents (text plus metadata)."""

from collections.abc import Callable
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from tqdm import tqdm


class DocumentLoader:
    """Loads .txt, .md and .pdf files. Other files are skipped."""

    def __init__(self) -> None:
        self._by_suffix: dict[str, Callable[[Path], list[Document]]] = {
            ".txt": self._load_text,
            ".md": self._load_text,
            ".pdf": self._load_pdf,
        }

    def load_file(self, path: Path) -> list[Document]:
        loader = self._by_suffix.get(path.suffix.lower())
        if loader is None:
            return []
        docs = loader(path)
        for doc in docs:
            doc.metadata["topic"] = path.stem.split("_")[0]   # space_*, health_*, computing_*
        return docs

    def load_folder(self, folder: Path, progress: bool = True) -> list[Document]:
        files = sorted(folder.iterdir())
        if progress:
            files = tqdm(files, desc="Loading files", unit="file")
        return [doc for path in files for doc in self.load_file(path)]

    @staticmethod
    def _load_text(path: Path) -> list[Document]:
        return [Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})]

    @staticmethod
    def _load_pdf(path: Path) -> list[Document]:
        """One Document per page, so answers can cite the page number."""
        return [
            Document(page_content=page.extract_text() or "", metadata={"source": path.name, "page": number})
            for number, page in enumerate(PdfReader(path).pages, start=1)
        ]
