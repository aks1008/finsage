import httpx
from app.services.embedding_service import EmbeddingService
from app.services.faiss_service import FAISSService
from app.utils.config import settings
from typing import Tuple

class RAGService:
    def __init__(self, embedding_service: EmbeddingService, faiss_service: FAISSService):
        self.embedding_service = embedding_service
        self.faiss_service = faiss_service
        self.gemini_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent?key=" + settings.GEMINI_API_KEY

    async def answer_query(self, query: str, faiss_id: str) -> Tuple[str, list]:
        # Embed query
        query_emb = await self.embedding_service.embed_query(query)
        # Retrieve top chunks
        chunks, meta = self.faiss_service.search(faiss_id, query_emb, top_k=5)
        # Optionally: fetch internet context (not implemented here)
        # Compose prompt
        context = "\n---\n".join(chunks)
        prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        # Call Gemini reasoning
        async with httpx.AsyncClient() as client:
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            resp = await client.post(self.gemini_url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            answer = data["candidates"][0]["content"]["parts"][0]["text"]
        return answer, chunks
