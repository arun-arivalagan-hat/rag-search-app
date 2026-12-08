"""Ingestion, step 2: split documents into chunks and give each chunk a stable id."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class Chunker:
    """Recursive splitting: paragraphs first, then lines, then words, then characters."""

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def split(self, docs: list[Document]) -> tuple[list[Document], list[str]]:
        """Return the chunks and one id per chunk, like 'space_black_holes.pdf:p1:c2'.

        The same input always gives the same ids, so re-ingesting updates chunks instead of duplicating them.
        """
        chunks = self._splitter.split_documents(docs)
        counts: dict[str, int] = {}
        ids = []
        for chunk in chunks:
            key = f"{chunk.metadata['source']}:p{chunk.metadata.get('page', 0)}"
            counts[key] = counts.get(key, 0) + 1
            ids.append(f"{key}:c{counts[key]}")
        return chunks, ids
