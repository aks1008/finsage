import numpy as np
import faiss
import os
import uuid
from app.utils.config import settings

class FAISSService:
    def __init__(self):
        self.faiss_dir = settings.FAISS_DIR
        os.makedirs(self.faiss_dir, exist_ok=True)
        self.indexes = {}

    def store_embeddings(self, embeddings, chunks, meta):
        faiss_id = str(uuid.uuid4())
        dim = len(embeddings[0])
        index = faiss.IndexFlatL2(dim)
        np_embeddings = np.array(embeddings).astype('float32')
        index.add(np_embeddings)
        faiss.write_index(index, os.path.join(self.faiss_dir, f"{faiss_id}.index"))
        # Save chunks and meta
        np.save(os.path.join(self.faiss_dir, f"{faiss_id}_chunks.npy"), np.array(chunks))
        np.save(os.path.join(self.faiss_dir, f"{faiss_id}_meta.npy"), np.array([meta]))
        return faiss_id

    def load_index(self, faiss_id):
        index_path = os.path.join(self.faiss_dir, f"{faiss_id}.index")
        if not os.path.exists(index_path):
            raise ValueError("Index not found")
        index = faiss.read_index(index_path)
        chunks = np.load(os.path.join(self.faiss_dir, f"{faiss_id}_chunks.npy"), allow_pickle=True)
        meta = np.load(os.path.join(self.faiss_dir, f"{faiss_id}_meta.npy"), allow_pickle=True)[0]
        return index, chunks, meta

    def search(self, faiss_id, embedding, top_k=5):
        index, chunks, meta = self.load_index(faiss_id)
        D, I = index.search(np.array([embedding]).astype('float32'), top_k)
        return [chunks[i] for i in I[0]], meta

    def delete_index(self, faiss_id):
        for ext in [".index", "_chunks.npy", "_meta.npy"]:
            path = os.path.join(self.faiss_dir, f"{faiss_id}{ext}")
            if os.path.exists(path):
                os.remove(path)
