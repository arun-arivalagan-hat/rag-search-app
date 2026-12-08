"""A small LangChain RAG pipeline: load files, chunk, embed into Chroma, retrieve, answer.

    from rag_lab.langchain_rag import RAGPipeline, print_result

    pipeline = RAGPipeline()
    pipeline.ingest()
    print_result(pipeline.ask("What is an event horizon?"))

Files:
    config.py     RAGConfig       all settings
    loaders.py    DocumentLoader  .txt .md .pdf -> Documents
    chunking.py   Chunker         recursive splitting + stable ids
    store.py      ChromaStore     embeddings + Chroma, cosine search
    generator.py  Generator       prompt | llm | text
    pipeline.py   RAGPipeline     wires the four together
    schemas.py    Hit, RAGResult  results
    display.py    print_result    printing helpers
    providers.py  default Gemini embeddings and chat model
"""

from rag_lab.langchain_rag.config import RAGConfig
from rag_lab.langchain_rag.display import print_hits, print_result
from rag_lab.langchain_rag.pipeline import RAGPipeline
from rag_lab.langchain_rag.schemas import Hit, RAGResult

__all__ = ["Hit", "RAGConfig", "RAGPipeline", "RAGResult", "print_hits", "print_result"]
