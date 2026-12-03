# helpdesk-rag

## Codebase Overview

An internal IT helpdesk Q&A backend: a FastAPI API runs a LangGraph retrieve → generate flow over
a small markdown knowledge base and returns grounded answers with their source excerpts. Claude
(`claude-opus-5-5`) is the primary LLM and Ollama (`llama3.1:8b`) the free local mode, switched by
`LLM_PROVIDER`; embeddings always run locally (fastembed).

**Stack**: Python 3.12, uv, FastAPI, LangGraph, anthropic SDK, ollama client, fastembed, NumPy, pytest, Docker Compose.
**Structure**: `src/helpdesk_rag/` = `api/` (HTTP) → `service.py` → `rag/` (chunking, prompts, graph) → `ports.py`; all provider/storage code in `integrations/`, created only by `integrations/factory.py`; `tests/` offline with fakes, `tests/integration/` for real providers; sample docs in `data/docs/`.

For detailed architecture, see [docs/CODEBASE_MAP.md](docs/CODEBASE_MAP.md).
