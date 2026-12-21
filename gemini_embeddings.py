"""Gemini embeddings shared by the bot (main.py) and the indexer (pinecone_vector.py).

models/embedding-001 was shut down on the Gemini API on 2025-10-30.
gemini-embedding-001 is supported until 2028; it is asked for 768 dims so it
fits the existing 768-dim `coach` index. Vectors from the two models are not
comparable, so re-run pinecone_vector.py once after switching.

Uses google-genai: google-generativeai reached end of life in 2025.
"""
import os
from typing import List

from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-embedding-001"
DEFAULT_DIM = 768
TIMEOUT_MS = 30_000  # per request, so a slow call can't stall the webhook
MAX_BATCH = 100  # the Gemini API's limit on texts per embedding request


class GeminiEmbeddings:
    """Same interface as LangChain embeddings: embed_query / embed_documents."""

    def __init__(self, google_api_key: str, model: str = None, dimension: int = None):
        self.client = genai.Client(
            api_key=google_api_key, http_options=types.HttpOptions(timeout=TIMEOUT_MS)
        )
        self.model = model or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_MODEL)
        self.dimension = int(dimension or os.getenv("EMBEDDING_DIM", DEFAULT_DIM))

    def _embed(self, texts: List[str], task_type: str) -> List[List[float]]:
        vectors: List[List[float]] = []
        for start in range(0, len(texts), MAX_BATCH):
            result = self.client.models.embed_content(
                model=self.model,
                contents=texts[start:start + MAX_BATCH],
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=self.dimension
                ),
            )
            vectors.extend(list(e.values) for e in result.embeddings)
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(list(texts), "RETRIEVAL_DOCUMENT")
