from .initializer import Initializer
from .retriever import Retriever
from .summarizer import Summarizer
from .embeddings import get_embedder
import os
import uuid

class ContextManager:
    def __init__(self):
        self.initializer = Initializer()
        self.retriever = Retriever()
        self.summarizer = Summarizer()
        self.embedder = get_embedder()

    def initialize_session(self, project_root: str, session_id: str):
        return self.initializer.initialize(project_root, session_id)

    def handle_task(self, project_root: str, session_id: str, task_prompt: str):
        # 1. JIT retrieve candidates relevant to task
        retr = self.retriever.retrieve_jit(task_prompt, top_k=5)
        docs = retr.get('documents', [[]])[0] if isinstance(retr.get('documents'), list) else retr.get('documents')
        # 2. Generate a decision (via LLM) - here we return a dummy placeholder
        decisions = f"Decisions for task {task_prompt} based on {len(docs)} retrieved docs"
        # 3. Compress and store decision
        compressed = self.summarizer.compress_decisions(decisions)
        # upsert compressed memory as new doc
        emb = self.embedder.embed_documents([compressed])[0]
        try:
            self.retriever.store.upsert(ids=[str(uuid.uuid4())], embeddings=[emb], metadatas=[{'session': session_id}], documents=[compressed])
        except Exception as e:
            print('Upsert failed:', e)
        return {'decisions': decisions, 'compressed_memory': compressed, 'retrieved_docs': docs}
