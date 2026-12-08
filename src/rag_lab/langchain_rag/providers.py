"""The default models (Gemini). Swap them by passing your own objects to RAGPipeline."""

import os

from dotenv import find_dotenv, load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from rag_lab.langchain_rag.config import RAGConfig


def _api_key() -> str:
    load_dotenv(find_dotenv(usecwd=True))
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GOOGLE_API_KEY is not set. Put it in .env (see .env.example).")
    return key


def default_embeddings(config: RAGConfig) -> Embeddings:
    return GoogleGenerativeAIEmbeddings(model=config.embedding_model, google_api_key=_api_key())


def default_llm(config: RAGConfig) -> BaseChatModel:
    return ChatGoogleGenerativeAI(model=config.llm_model, google_api_key=_api_key())
