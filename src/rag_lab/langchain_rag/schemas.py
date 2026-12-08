"""The two small result objects that move through the pipeline."""

from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk with how well it matched."""

    document: Document
    distance: float   # cosine distance from Chroma: 0 is identical, lower is closer

    @property
    def similarity(self) -> float:
        return 1.0 - self.distance

    @property
    def id(self) -> str | None:
        return self.document.id

    @property
    def source(self) -> str:
        return self.document.metadata.get("source", "?")

    @property
    def page(self) -> int | None:
        return self.document.metadata.get("page")


@dataclass(frozen=True)
class RAGResult:
    """Everything one question produced: the answer, its sources and the exact prompt."""

    question: str
    answer: str
    hits: list[Hit]
    prompt: str
