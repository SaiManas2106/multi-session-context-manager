from typing import Dict, Any, List
import os, json
from .storage import ChromaStore
from .summarizer import Summarizer

# Pre-session initializer: loads project summaries, dependency graphs, and compressed memories
class Initializer:
    def __init__(self):
        self.store = ChromaStore(collection_name='session_memories')
        self.summarizer = Summarizer()

    def build_project_summary(self, project_root: str) -> str:
        # very simple: walk files and collect filenames and short stats
        files = []
        for root, dirs, filenames in os.walk(project_root):
            for f in filenames:
                if f.endswith('.py') or f.endswith('.java') or f.endswith('.md'):
                    files.append(os.path.relpath(os.path.join(root, f), project_root))
        summary = f"Project has {len(files)} source files. Top files: {files[:10]}"
        return summary

    def load_previous_memory(self, session_id: str):
        # fetch recent summaries for session from Chroma (if any)
        # For demo, we perform a similarity query with an empty embedding to get recent docs
        try:
            res = self.store.query([0.0]*1536, top_k=3)
            docs = res.get('documents', [])
            return docs
        except Exception:
            return []

    def initialize(self, project_root: str, session_id: str) -> Dict[str, Any]:
        project_summary = self.build_project_summary(project_root)
        prev_mem = self.load_previous_memory(session_id)
        return {'project_summary': project_summary, 'previous_memory': prev_mem}
