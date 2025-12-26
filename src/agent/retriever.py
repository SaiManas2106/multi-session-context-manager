from .embeddings import get_embedder
from .storage import ChromaStore
from typing import List

class Retriever:
    def __init__(self):
        self.embedder = get_embedder()
        self.store = ChromaStore(collection_name='project_context')

    def retrieve_jit(self, query_text: str, top_k=5):
        emb = self.embedder.embed_documents([query_text])[0]
        res = self.store.query(emb, top_k)
        return res
