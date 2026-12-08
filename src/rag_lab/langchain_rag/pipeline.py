"""The one object you use: RAGPipeline wires loader, chunker, store and generator together."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from rag_lab.langchain_rag.chunking import Chunker
from rag_lab.langchain_rag.config import RAGConfig
from rag_lab.langchain_rag.generator import Generator
from rag_lab.langchain_rag.loaders import DocumentLoader
from rag_lab.langchain_rag.providers import default_embeddings, default_llm
from rag_lab.langchain_rag.schemas import Hit, RAGResult
from rag_lab.langchain_rag.store import ChromaStore


class RAGPipeline:
    """ingest() once, then ask() as often as you like.

    ``embeddings`` and ``llm`` are optional: leave them out for Gemini, or pass any LangChain
    embeddings / chat model (tests pass fakes, so they need no API key).
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        embeddings: Embeddings | None = None,
        llm: BaseChatModel | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.loader = DocumentLoader()
        self.chunker = Chunker(self.config.chunk_size, self.config.chunk_overlap)
        self.store = ChromaStore(
            embeddings or default_embeddings(self.config), self.config.persist_dir, self.config.collection
        )
        self.generator = Generator(llm or default_llm(self.config))

    def ingest(self, force: bool = False, progress: bool = True) -> int:
        """Load, chunk, embed and store the corpus. Skipped when the database already has chunks.

        ``force=True`` wipes the collection and re-embeds everything. Returns the chunk count.
        """
        if force:
            self.store.reset()
        if self.store.count() == 0:
            docs = self.loader.load_folder(self.config.corpus_dir, progress=progress)
            chunks, ids = self.chunker.split(docs)
            self.store.add(chunks, ids, batch_size=self.config.embed_batch_size, progress=progress)
        return self.store.count()

    def search(self, query: str, k: int | None = None, filter: dict | None = None) -> list[Hit]:
        return self.store.search(query, k or self.config.top_k, filter)

    def ask(self, question: str, k: int | None = None, filter: dict | None = None) -> RAGResult:
        hits = self.search(question, k, filter)
        return RAGResult(
            question=question,
            answer=self.generator.answer(question, hits),
            hits=hits,
            prompt=self.generator.build_prompt(question, hits),
        )
