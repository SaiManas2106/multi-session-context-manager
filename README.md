# Multi-Session Context Manager for Code Generation Agents

This repository contains a scaffold implementation of a Multi-Session Context Manager designed to help LLM agents maintain coherence across multiple development sessions on an evolving codebase.

Key features:
- Pre-session initialization: project summaries, dependency graph extraction, and loading compressed memory.
- Intra-session dynamic retrieval: ChromaDB-based semantic retrieval for just-in-time file fetching.
- Post-session persistence: compressed memory (summaries & decision logs) stored in ChromaDB for future initializations.
- Benchmark harness to compare multiple context strategies and measure token-efficiency, coherence and task completion quality.

## Quickstart
1. Copy `.env.example` -> `.env` and fill your keys.
2. Create virtualenv and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the FastAPI demo service:
   ```bash
   python -m src.app
   ```
4. Run benchmark:
   ```bash
   python -m benchmarks.run_benchmark
   ```

## Notes
- This scaffold uses OpenAI embeddings by default. Swap the embedder easily in `src/agent/embeddings.py`.
- ChromaDB is used as the vector store (in-process). For production you may run it as a server or switch to Qdrant/Weaviate.
