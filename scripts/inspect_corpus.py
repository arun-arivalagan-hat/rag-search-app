"""Show every source's documents, word counts and chunk counts (the same chunking the app uses).

    python scripts/inspect_corpus.py            # one line per document, totals per source
    python scripts/inspect_corpus.py --chunks   # also print each chunk's first 70 characters
"""

from __future__ import annotations

import argparse
from collections import defaultdict

from rag_lab.api.service import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, SOURCE_ORDER, collect_documents
from rag_lab.chunking import add_overlap, chunk_recursive
from rag_lab.config import get_settings
from rag_lab.ingestion import clean_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks", action="store_true", help="print each chunk's opening text")
    show_chunks = parser.parse_args().chunks

    cleaned = clean_corpus(collect_documents(get_settings()))
    by_source: dict[str, list] = defaultdict(list)
    for c in cleaned:
        meta = c.retrieval_document.metadata
        by_source[f"{meta.get('source_type', 'local')}:{meta.get('source_name', 'local')}"].append(c.retrieval_document)

    order = {t: i for i, t in enumerate(SOURCE_ORDER)}
    grand_docs = grand_words = grand_chunks = 0
    for key in sorted(by_source, key=lambda k: (order.get(k.split(":")[0], 99), k)):
        docs = by_source[key]
        print(f"\n== {key}  ({len(docs)} documents)")
        print(f"   {'document':44} {'words':>7} {'chars':>7} {'chunks':>7}")
        words = chunks_total = 0
        for d in docs:
            chunks = add_overlap(d, chunk_recursive(d, DEFAULT_CHUNK_SIZE), DEFAULT_CHUNK_OVERLAP)
            w = len(d.text.split())
            words += w
            chunks_total += len(chunks)
            print(f"   {d.doc_id[:44]:44} {w:>7} {len(d.text):>7} {len(chunks):>7}")
            if show_chunks:
                for c in chunks:
                    print(f"        - {c.text[:70].replace(chr(10), ' ')!r}")
        print(f"   {'source total':44} {words:>7} {'':>7} {chunks_total:>7}")
        grand_docs += len(docs); grand_words += words; grand_chunks += chunks_total

    print(f"\nALL SOURCES: {grand_docs} documents, {grand_words} words, {grand_chunks} chunks "
          f"(chunk size {DEFAULT_CHUNK_SIZE}, overlap {DEFAULT_CHUNK_OVERLAP})")


if __name__ == "__main__":
    main()
