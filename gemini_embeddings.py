"""Gemini embeddings shared by the bot (main.py) and the indexer (pinecone_vector.py).

models/embedding-001 was shut down on the Gemini API on 2025-10-30.
gemini-embedding-001 is supported until 2028; it is asked for 768 dims so it
fits the existing 768-dim `coach` index. Vectors from the two models are not
comparable, so re-run pinecone_vector.py once after switching.
"""
import os
from typing import List

import google.generativeai as genai

DEFAULT_MODEL = "models/gemini-embedding-001"
DEFAULT_DIM = 768


class GeminiEmbeddings:
    """Same interface as LangChain embeddings: embed_query / embed_documents."""

    def __init__(self, google_api_key: str, model: str = None, dimension: int = None):
        genai.configure(api_key=google_api_key)
        self.model = model or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_MODEL)
        self.dimension = int(dimension or os.getenv("EMBEDDING_DIM", DEFAULT_DIM))

    def _embed(self, content, task_type: str):
        return genai.embed_content(
            model=self.model,
            content=content,
            task_type=task_type,
            output_dimensionality=self.dimension,
        )["embedding"]

    def embed_query(self, text: str) -> List[float]:
        return list(self._embed(text, "retrieval_query"))

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [list(v) for v in self._embed(list(texts), "retrieval_document")]
