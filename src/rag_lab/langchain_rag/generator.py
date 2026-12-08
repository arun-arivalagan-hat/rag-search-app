"""Answer generation: retrieved chunks go into a prompt, the LLM writes the answer."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag_lab.langchain_rag.schemas import Hit

PROMPT = ChatPromptTemplate.from_template(
    "Answer the question using ONLY the context below. Be concise. "
    'If the context does not contain the answer, say "I don\'t know."\n\n'
    "Context:\n{context}\n\nQuestion: {question}"
)


class Generator:
    """prompt | llm | text, the 'chain' part of the pipeline."""

    def __init__(self, llm: BaseChatModel) -> None:
        self._chain = PROMPT | llm | StrOutputParser()

    @staticmethod
    def build_context(hits: list[Hit]) -> str:
        return "\n\n".join(f"[{hit.source}] {hit.document.page_content}" for hit in hits)

    def build_prompt(self, question: str, hits: list[Hit]) -> str:
        """The exact text the model receives (used for display)."""
        return PROMPT.format(context=self.build_context(hits), question=question)

    def answer(self, question: str, hits: list[Hit]) -> str:
        reply = self._chain.invoke({"context": self.build_context(hits), "question": question})
        return reply.strip()
