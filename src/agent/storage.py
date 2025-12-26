import os
import chromadb
from chromadb.config import Settings
from typing import List
import numpy as np

PERSIST_DIR = os.getenv('CHROMA_PERSIST_DIR', './data/chroma_db')

def get_client():
    return chromadb.Client(Settings(chroma_db_impl='duckdb+parquet', persist_directory=PERSIST_DIR))

class ChromaStore:
    def __init__(self, collection_name='project_context'):
        self.client = get_client()
        try:
            self.collection = self.client.get_collection(collection_name)
        except Exception:
            self.collection = self.client.create_collection(name=collection_name)

    def upsert(self, ids: List[str], embeddings: List[List[float]], metadatas: List[dict], documents: List[str]):
        self.collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)
        self.client.persist()

    def query(self, embedding, top_k=5):
        res = self.collection.query(query_embeddings=[embedding], n_results=top_k, include=['metadatas','documents','distances'])
        return res
