# Persian Cultural RAG Agent

A production-oriented Retrieval-Augmented Generation (RAG) backend for Iranian cultural, architectural, and historical knowledge — built with **FastAPI**, **Hybrid Retrieval (Qdrant + BM25)**, **Jina Cross-Encoder Reranking**, **OpenRouter**, **PostgreSQL + Alembic**, **JWT Authentication**, **Arize Phoenix**, and **Docker**.

> هدف پروژه ساخت یک سیستم RAG گفت‌وگومحور و مستند برای دسترسی دقیق به اطلاعات بناها، مکان‌ها و محتوای تاریخی و فرهنگی ایران است.

---

## Highlights

- **Hybrid Small-to-Big Retrieval:** Combines **Qdrant** dense search (1024-dim Jina embeddings, cosine similarity) with **Hazm + BM25Okapi** sparse search, merges byte-identical duplicates (SHA-256), fuses votes at the **parent level** with Reciprocal Rank Fusion (RRF, `k=60`), and expands matched child chunks to full parent context.
- **Cross-Encoder Reranking:** Reorders top-20 hybrid candidates with **Jina Reranker** (`jina-reranker-v2-base-multilingual`) down to the top-5 most relevant parent passages.
- **Grounded Persian Generation:** Answers strictly from retrieved sources via **OpenRouter** with inline `[1]`–`[n]` citations and explicit refusal when evidence is insufficient.
- **Conversational Routing & Contextualization:** `ConversationRouter` classifies each chat turn into `CHAT_ONLY`, `RAG_REQUIRED`, or `OUT_OF_DOMAIN`, rewriting follow-up turns into standalone retrieval queries using PostgreSQL conversation history.
- **Auth & Persistence:** `bcrypt` password hashing + `PyJWT` Bearer tokens (`/auth/*`), with per-user conversation and message persistence (`users → conversations → messages`) managed via **SQLAlchemy 2.x** and **Alembic**.
- **Observability:** Stage-level OpenInference spans (`rag.pipeline`, `rag.retrieve`, `rag.rerank`, `rag.generate`) exported to **Arize Phoenix** with optional privacy-safe mode (`PHOENIX_CAPTURE_CONTENT=false`) and `X-Request-ID` correlation logging.
- **Containerized:** Non-root Python 3.12 Docker image with automatic `alembic upgrade head`, built-in `/health` healthcheck, and read-only runtime artifact mounts.

---

## Architecture

```mermaid
flowchart TD
    subgraph Offline["1. Offline Indexing Pipeline"]
        RAW["Persian Wikipedia Pages"] --> CLEAN["Clean & Parent-Child Chunking"]
        CLEAN --> CHUNK["chunked_data.json (Parents + Children)"]
        CHUNK --> EMB["Jina Child Embeddings"]
        CHUNK --> BM25B["Hazm Tokenizer + BM25 Builder"]
    end

    subgraph Stores["2. Storage & Observability"]
        QDRANT[("Qdrant Vector DB")]
        BM25[("BM25 Index + ParentStore (ro mount)")]
        PG[("PostgreSQL (users / conversations / messages)")]
        PHOENIX["Arize Phoenix (OpenInference Traces)"]
    end

    EMB --> QDRANT
    BM25B --> BM25
    CHUNK --> BM25

    subgraph API["3. FastAPI Application"]
        CLIENT["Client / Swagger UI"] --> AUTH["/auth/* (JWT + bcrypt)"]
        CLIENT --> CONV["/conversations/* (Bearer JWT)"]
        CLIENT --> CHAT["POST /chat (Bearer JWT)"]
        CLIENT --> QUERY["POST /query"]
        CLIENT --> RETRIEVE["POST /retrieve"]

        CHAT --> CS["ChatService"]
        CS --> ROUTER["ConversationRouter + Query Contextualizer"]

        ROUTER -->|"CHAT_ONLY"| DIRECT["Direct Reply"]
        ROUTER -->|"OUT_OF_DOMAIN"| OOD["Domain Refusal"]
        DIRECT --> CS
        OOD --> CS

        ROUTER -->|"RAG_REQUIRED + standalone_query"| HYBRID
        QUERY --> HYBRID
        RETRIEVE --> HYBRID

        HYBRID["Hybrid Retriever (Jina Query Embed + BM25)"]
        HYBRID --> FUSE["SHA-256 Dedupe + Parent RRF Fusion"]
        FUSE --> RERANK["Jina Cross-Encoder Reranker (Top-20 to Top-5)"]

        RERANK -.->|"/retrieve response"| RETRIEVE
        RERANK --> CTX["Context Builder"]
        CTX --> GEN["OpenRouter Generator (Grounded Persian + Citations)"]

        GEN -.->|"/query response"| QUERY
        GEN -.->|"RAG answer + sources"| CS
    end

    AUTH --> PG
    CONV --> PG
    CS <-->|"Load history / Persist turns"| PG
    QDRANT <--> HYBRID
    BM25 --> HYBRID
    GEN -.->|"Stage Spans"| PHOENIX
```

---

## Dataset & Chunking

Data is segmented into semantic units (leads and sections) and split using a **parent-child** strategy so search operates on focused child chunks while generation receives full parent context:

| Parameter / Metric | Value |
|---|---|
| Pages indexed | `4,130` |
| Semantic units | `13,809` |
| Parent chunks | `16,043` (target `900` / max `1200` tokens) |
| Child chunks | `25,268` (target `400` / max `500` tokens, overlap `40`) |
| Dense vectors | `1024`-dim Jina embeddings in Qdrant (Cosine) |
| Retrieval → Rerank | Top-`20` hybrid candidates → Top-`5` reranked parents |

---

## Tech Stack

| Layer | Technologies |
|---|---|
| API & Validation | FastAPI, Uvicorn, Pydantic v2 (`EmailStr`) |
| Retrieval | Qdrant (`qdrant-client`), Jina Embeddings & Reranker, `rank-bm25`, `hazm` |
| LLM & Orchestration | LangChain (`langchain-core`, `langchain-openai`), OpenRouter |
| Database & Migrations | PostgreSQL, SQLAlchemy 2.x, Alembic, `psycopg2-binary` |
| Authentication | `PyJWT`, `bcrypt` |
| Observability | Arize Phoenix (`arize-phoenix-otel`), OpenTelemetry / OpenInference |
| Containerization | Docker, Docker Compose |

---

## Project Structure

```text
persian-cultural-rag-agent/
├── alembic/                    # Database migrations (users, conversations, messages)
├── src/
│   ├── api/                    # FastAPI app, routes, schemas, middleware, error handlers
│   ├── core/                   # Structured logging & JWT/bcrypt security
│   ├── data/                   # Offline cleaning, combining & parent-child chunking
│   ├── database/               # SQLAlchemy base, session, ORM models & repositories
│   ├── evaluation/             # Retrieval & generation evaluation scripts + review UI
│   ├── rag/                    # Stateless RAGPipeline, OpenRouter generator, Phoenix tracer, factory
│   ├── retrieval/              # BM25, Qdrant dense, hybrid RRF + ParentStore, Jina reranker
│   └── services/               # Auth, Conversation, Chat, Router, Contextualizer, RAG & Retrieval services
├── tests/                      # Unit & API tests (auth, chat_history, database, api)
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── requirements.txt
```

---

## Quick Start (Docker)

### 1. Configure environment

```powershell
Copy-Item .env.example .env
```

Fill in your credentials in `.env`:
- `OPENROUTER_API_KEY`, `JINA_API_KEY`, `JWT_SECRET_KEY`
- `DATABASE_URL` — use the explicit `postgresql+psycopg2://` scheme with `SQLAlchemy>=2.1` and `psycopg2-binary`
- `API_PORT` — defaults to `8000` (set e.g. `8001` if port `8000` is occupied on your host)

### 2. Ensure runtime dependencies & artifacts are ready

- **External services** reachable at the URLs in `.env`: PostgreSQL (`5432`), Qdrant (`6333`), and optionally Arize Phoenix (`6006`).
- **Prebuilt retrieval artifacts** placed locally (mounted read-only into the container by `docker-compose.yml`):
  - `Data/processed/bm25/index.pkl` and `Data/processed/bm25/metadata.json`
  - `Data/processed/chunked_data.json`

### 3. Build and run

```powershell
docker compose up --build -d
```

On startup, the container runs `alembic upgrade head` automatically and starts Uvicorn on port `8000`.

- **Swagger UI:** `http://127.0.0.1:8000/docs` (or `http://127.0.0.1:<API_PORT>/docs`)
- **Health check:** `http://127.0.0.1:8000/health`
- **Qdrant Dashboard:** `http://127.0.0.1:6333/dashboard`
- **Arize Phoenix UI:** `http://127.0.0.1:6006`

---

## Local Development (Without Docker)

Requires **Python 3.12+** (required by `hazm==0.12.1`).

```powershell
pip install -r requirements.txt
alembic upgrade head
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

CLI tools for direct retrieval/pipeline inspection:

```powershell
# Hybrid retrieval (Dense + BM25)
python -m src.retrieval.hybrid_retriever "تخت جمشید" --top-k 5

# BM25-only offline mode
python -m src.retrieval.hybrid_retriever "مسجد نصیرالملک" --no-dense --top-k 3
```

---

## API Reference

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | No | Service health check |
| `POST` | `/auth/register` | No | Register a new user (`email`, `password`) |
| `POST` | `/auth/login` | No | Obtain a JWT Bearer access token |
| `GET` | `/auth/me` | Bearer | Return the authenticated user's profile |
| `POST` | `/retrieve` | No | Hybrid retrieval + Jina reranking (no generation) |
| `POST` | `/query` | No | Stateless end-to-end RAG query with citations |
| `POST` | `/conversations` | Bearer | Create a conversation |
| `GET` | `/conversations` | Bearer | List authenticated user's conversations |
| `GET` | `/conversations/{id}` | Bearer | Get conversation details |
| `GET` | `/conversations/{id}/messages` | Bearer | List persisted messages in a conversation |
| `DELETE` | `/conversations/{id}` | Bearer | Delete a conversation and its messages |
| `POST` | `/chat` | Bearer | Stateful routed chat (`CHAT_ONLY` / `RAG_REQUIRED` / `OUT_OF_DOMAIN`) |

### Example Requests

```bash
# 1. Health check
curl http://127.0.0.1:8000/health

# 2. Stateless RAG query
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "مسجد صورتی ایران کجاست و نامش چیست؟"}'

# 3. Hybrid retrieval + reranking only
curl -X POST http://127.0.0.1:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "مسجد نصیرالملک شیراز", "top_k": 3}'

# 4. Register, login, create a conversation, and chat
curl -X POST http://127.0.0.1:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email": "user@example.com", "password": "StrongPassword123!"}'

TOKEN=$(curl -s -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "user@example.com", "password": "StrongPassword123!"}' | jq -r .access_token)

CONV_ID=$(curl -s -X POST http://127.0.0.1:8000/conversations \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"title": "تخت جمشید"}' | jq -r .id)

curl -X POST http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"conversation_id\": $CONV_ID, \"message\": \"تخت جمشید متعلق به کدام دوره تاریخی است؟\"}"
```

---

## Configuration

See [`.env.example`](.env.example) for the complete list. Key settings:

| Variable | Description | Default |
|---|---|---|
| `API_PORT` | Host port mapped to container port `8000` | `8000` |
| `OPENROUTER_API_KEY` | OpenRouter API key (required) | — |
| `OPENROUTER_MODEL` | Generation model slug (pin a stable model for production) | `openrouter/free` |
| `JINA_API_KEY` | Jina API key for embeddings and reranking (required) | — |
| `QDRANT_URL` / `QDRANT_COLLECTION` | Qdrant endpoint & collection name | `http://localhost:6333` / `persian_cultural_chunks` |
| `DATABASE_URL` | PostgreSQL SQLAlchemy URL (`postgresql+psycopg2://...`) | — |
| `JWT_SECRET_KEY` | Secret key used to sign JWT access tokens | — |
| `RAG_CANDIDATE_K` / `RAG_FINAL_K` | Hybrid candidate count / post-rerank context count | `20` / `5` |
| `PHOENIX_TRACING_ENABLED` / `PHOENIX_BATCH` | Enable Phoenix tracing & async batch export | `true` / `true` |
| `PHOENIX_CAPTURE_CONTENT` | Set `false` to omit raw queries/answers from traces | `true` |
| `CHAT_ROUTER_MODEL` | Model used for turn routing & query contextualization | `openrouter/free` |

---

## Testing & Evaluation

Run the unit and API test suite (uses isolated fakes and SQLite — no live Postgres/Qdrant required):

```powershell
python -m pytest -v
```

Offline retrieval and generation evaluation scripts live under `src/evaluation/` (`evaluate_retrieval.py`, `evaluate_generation.py`, `build_dataset.py`, and the Gradio human-review helper `review.py`).
