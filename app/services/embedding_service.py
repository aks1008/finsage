import numpy as np
from app.utils.config import settings
import httpx
import tiktoken
from typing import List

class EmbeddingService:
    def __init__(self):
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP
        self.api_key = settings.GEMINI_API_KEY
        self.embedding_url = "https://generativelanguage.googleapis.com/v1beta/models/embedding-001:embedContent?key=" + self.api_key

    def chunk_text(self, text: str) -> List[str]:
        # Use tiktoken for tokenization (OpenAI tokenizer, works for Gemini)
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text)
        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk = enc.decode(tokens[start:end])
            chunks.append(chunk)
            start += self.chunk_size - self.chunk_overlap
        return chunks

    async def create_embeddings(self, chunks: List[str]) -> List[List[float]]:
        embeddings = []
        async with httpx.AsyncClient() as client:
            for chunk in chunks:
                payload = {"content": chunk}
                resp = await client.post(self.embedding_url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                emb = data["embedding"]["values"]
                embeddings.append(emb)
        return embeddings

    async def embed_query(self, query: str) -> List[float]:
        async with httpx.AsyncClient() as client:
            payload = {"content": query}
            resp = await client.post(self.embedding_url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["embedding"]["values"]
