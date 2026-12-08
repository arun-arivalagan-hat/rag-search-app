"""Printing helpers, so notebooks and scripts show results the same way."""

from rag_lab.langchain_rag.schemas import Hit, RAGResult

LINE = "=" * 100


def print_hits(hits: list[Hit]) -> None:
    """Every retrieved chunk: rank, similarity, id, metadata and full text."""
    for rank, hit in enumerate(hits, start=1):
        print(f"#{rank}  similarity = {hit.similarity:.3f}   (distance = {hit.distance:.3f})")
        print(f"    id       : {hit.id}")
        print(f"    metadata : {hit.document.metadata}")
        print(f"    chars    : {len(hit.document.page_content)}")
        print("    text     :", hit.document.page_content.replace("\n", "\n               "))
        print()


def print_result(result: RAGResult, show_prompt: bool = True) -> None:
    """Question, answer, sources and (optionally) the exact prompt sent to the model."""
    print(f"{LINE}\nQUESTION\n{LINE}\n{result.question}")
    print(f"\n{LINE}\nANSWER\n{LINE}\n{result.answer}")
    print(f"\n{LINE}\nSOURCES (cosine similarity: higher = closer)\n{LINE}")
    for rank, hit in enumerate(result.hits, start=1):
        page = f", page {hit.page}" if hit.page is not None else ""
        print(f"[{rank}] {hit.source}{page}   similarity {hit.similarity:.3f}   id {hit.id}")
    if show_prompt:
        print(f"\n{LINE}\nFULL CONTEXT: the exact prompt sent to the model\n{LINE}\n{result.prompt}")
    print()
