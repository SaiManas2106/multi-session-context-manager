import os
from langchain.embeddings import OpenAIEmbeddings

EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'text-embedding-3-small')

def get_embedder():
    # Wrap creation for easier swapping in tests
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)
