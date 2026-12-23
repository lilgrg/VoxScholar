# Architecture Decision Records (ADRs) & Delivery Roadmap — VoxScholar

**Version:** 1.0 (MVP Prototype)  
**Aligned With:** [REQUIREMENTS.md](file:///Users/lilgurung/Desktop/Projects/DoxScholar/REQUIREMENTS.md)  
**Related Artifacts:** [ARCHITECTURE.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/ARCHITECTURE.md) · [DATABASE_SCHEMA.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/DATABASE_SCHEMA.md) · [API_AND_WEBSOCKET_SPEC.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/API_AND_WEBSOCKET_SPEC.md) · [EVAL_AND_OBSERVABILITY.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/EVAL_AND_OBSERVABILITY.md) · [REPO_BLUEPRINT.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/REPO_BLUEPRINT.md)

---

## 1. Architecture Decision Records

### ADR-001: PostgreSQL 16 + `pgvector` + `tsvector` as Unified Store for MVP
* **Status:** Accepted
* **Context:** VoxScholar requires relational metadata (`documents`, `parent_chunks`, `child_chunks`, `sessions`, `turns`), dense semantic vector search (`FR-1.2`), keyword/lexical search (`FR-2.2`), and atomic transactional guarantees between document deletes and index cleanup — without inflating local Docker startup complexity for an MVP.
* **Decision:** Use a single **PostgreSQL 16** instance with the **`pgvector`** extension (HNSW cosine index) and native **`tsvector` + GIN** index for hybrid retrieval combined via Reciprocal Rank Fusion (RRF), plus `langgraph-checkpoint-postgres` for durable graph state. See [DATABASE_SCHEMA.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/DATABASE_SCHEMA.md).
* **Consequences:**
  * *Positive:* Single backup/migration lifecycle (Alembic), ACID consistency between citations and chunks, SQL-native filtering by `doc_id`/`page_number`, minimal ops footprint (`1` DB container).
  * *Negative:* PostgreSQL `tsvector` lacks true corpus-wide BM25 IDF saturation scaling beyond millions of chunks; HNSW index memory grows linearly with chunk count.
* **Alternatives Rejected:**
  * *Separate Qdrant/Milvus + Postgres:* Doubles infra footprint and introduces dual-write consistency bugs for an MVP corpus (< 500K chunks).
  * *SQLite + `sqlite-vec`:* Weak concurrent write behavior across 10+ simultaneous voice sessions and ingestion workers.
* **Phase 2 Trigger:** Revisit dedicated search/vector tiers only if corpus exceeds `2M` child chunks or p95 hybrid retrieval exceeds `120 ms`.

---

### ADR-002: LangGraph Cyclic Multi-Agent Graph (vs. Linear RAG Chain)
* **Status:** Accepted
* **Context:** Target use cases require decomposing comparative queries into 2–6 sub-queries (`FR-2.1`), combining local + live ArXiv/web retrieval (`FR-2.2`), detecting contradictions across documents, and executing up to 2 self-correction loops (`FR-2.3`). Linear chains cannot express bounded conditional retries or durable turn state cleanly.
* **Decision:** Orchestrate research via a stateful **LangGraph** `StateGraph` with explicit nodes (`planner` -> `retriever` -> `critic` -> conditional loop `<= 2` -> `synthesizer`), bounded `recursion_limit`, and typed state schemas. Pair it with a fast pre-graph router emitting immediate spoken acknowledgments (`< 1.0 s`, `FR-3.4`).
* **Consequences:**
  * *Positive:* Deterministic loop bounds prevent runaway token spend; per-node OpenTelemetry spans map 1:1 to graph nodes (`langgraph.planner`, `langgraph.retriever`, `langgraph.critic`, `langgraph.synthesizer`); native streaming of intermediate events to `/ws/voice`.
  * *Negative:* Higher latency for deep-research turns (mitigated by `router_ack` think-out-loud pacing) and slightly steeper state-modeling discipline.
* **Alternatives Rejected:**
  * *Linear LCEL RAG chain:* Cannot detect missing evidence or run targeted follow-up retrieval when documents contradict each other.
  * *Autonomous free-form agent loops (ReAct without graph bounds):* Unpredictable tool call counts, harder to evaluate deterministically, and higher hallucination risk.

---

### ADR-003: Docling Layout-Aware Parsing + Parent-Child Chunking
* **Status:** Accepted
* **Context:** Research PDFs, RFCs, and financial filings contain multi-column layouts, nested headings, and dense tables (`FR-1.1`). Naive PDF text extraction scrambles columns and destroys table semantics, directly causing citation and numerical errors.
* **Decision:** Use **Docling** to convert PDF/DOCX into structured Markdown preserving heading hierarchy, page numbers, and tables. Index **child chunks** (~384 tokens, 64-token overlap) with embeddings and `tsvector` for precision retrieval, while storing full **parent sections** (up to ~1,600 tokens) in PostgreSQL for synthesis context (`FR-1.2`, `FR-1.3`).
* **Consequences:**
  * *Positive:* Dramatically improves multi-column and table extraction accuracy while keeping dense retrieval vectors sharp and synthesis context coherent. Every retrieved child maps deterministically to `(doc_id, filename, page_number, section_title)`.
  * *Negative:* Docling ingestion is CPU/GPU-heavy (~1–4 s/page on CPU for complex scanned PDFs); requires running asynchronously outside the FastAPI event loop (see ADR-006).
* **Alternatives Rejected:**
  * *`pypdf` / `PyMuPDF` raw text extraction:* Fails on multi-column academic PDFs and drops table column alignments.
  * *Flat fixed-size chunking:* Either too small (loses surrounding caveats/notes needed for contradiction detection) or too large (dilutes cosine similarity).

---

### ADR-004: Dual-Format Output Contract + Deterministic Speech Sanitizer
* **Status:** Accepted
* **Context:** Voice and screen outputs have conflicting formatting requirements (`FR-2.4`). Screens need rich Markdown memos with `[filename, p. X]` citations; TTS engines read raw `*`, `#`, `|`, and `[` literally, ruining UX and violating the NFR (**0 raw Markdown characters in TTS input buffers**).
* **Decision:** Enforce a strict structured output schema on `langgraph.synthesizer` producing two distinct fields (`spoken_brief` and `research_memo`). Pass `spoken_brief` through a deterministic regex/AST **Speech Sanitizer** + post-sanitization validator (`validate_tts_buffer()` in [EVAL_AND_OBSERVABILITY.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/EVAL_AND_OBSERVABILITY.md)) before any text enters the TTS buffer.
* **Consequences:**
  * *Positive:* Guarantees 0 raw Markdown characters in TTS input even when an LLM ignores prompt instructions; keeps spoken answers concise while preserving full auditability in the screen memo.
  * *Negative:* Slightly higher completion token cost (~15–25% more tokens per turn) vs. generating one output.
* **Alternatives Rejected:**
  * *Prompt-only instruction ("don't use Markdown"):* LLMs routinely leak bullets, bolding, or bracketed citations under complex multi-source contexts.
  * *Stripping Markdown from the single research memo:* Destroys spoken naturalness (reads citation lists and tables poorly) or strips citations needed on screen.

---

### ADR-005: Raw PCM WebSocket Streaming + Generation-Fenced Barge-In (vs. WebRTC for MVP)
* **Status:** Accepted
* **Context:** VoxScholar needs bi-directional audio streaming (`FR-3.1`), Silero VAD end-of-speech + interruption handling (`FR-3.2`), and support for 10+ concurrent sessions per worker (`NFR`).
* **Decision:** Use FastAPI **WebSockets (`/ws/voice`)** carrying binary 16 kHz / 16-bit mono raw PCM frames (Server → Client prefixed with the canonical 12-byte `>III` header: `turn_id`, `generation_id`, `seq`) alongside JSON control events tagged with monotonic **`generation_id`**. When Silero VAD detects user speech during active playback, the server increments `generation_id`, cancels active TTS/agent tasks, drops any in-flight chunks carrying stale `generation_id` values, and emits `tts_cancel`. See [API_AND_WEBSOCKET_SPEC.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/API_AND_WEBSOCKET_SPEC.md).
* **Consequences:**
  * *Positive:* Zero ICE/STUN/TURN/SFU infrastructure for MVP; trivial to test with Python clients and minimal browser `AudioWorklet`; generation fencing eliminates race conditions where stale TTS audio plays after barge-in.
  * *Negative:* TCP head-of-line blocking under lossy mobile/WAN networks and no built-in hardware AEC (Acoustic Echo Cancellation) beyond browser `getUserMedia({ audio: { echoCancellation: true } })`.
* **Alternatives Rejected:**
  * *WebRTC (LiveKit / Pipecat SFU) for MVP:* Adds substantial deployment, signaling, and NAT-traversal complexity unnecessary for a local/LAN MVP prototype.
* **Phase 2 Trigger:** Add an optional WebRTC transport adapter (e.g., LiveKit) if public WAN/mobile deployment exhibits >1% audio stall rate.

---

### ADR-006: Isolated Inference Execution for Local ML Models (vs. In-Event-Loop Execution)
* **Status:** Accepted
* **Context:** Local ML workloads — Docling PDF parsing, Silero VAD, Faster-Whisper STT, and Kokoro-82M TTS — are CPU/GPU-bound and block Python's GIL/thread for tens of milliseconds to several seconds. Running them inline on FastAPI's `asyncio` event loop freezes WebSocket heartbeats, causes audio frame drops, and breaks the 10-session concurrency NFR.
* **Decision:** Isolate blocking inference behind async executors / worker pools:
  * **Ingestion (Docling):** Offload to a dedicated bounded worker pool (MVP: `ProcessPoolExecutor` / background task queue persisted via DB job status; Phase 2: Celery/ARQ worker container).
  * **Voice ML (STT / TTS / VAD):** Run Faster-Whisper and Kokoro-82M in a dedicated bounded thread/process pool (`max_workers` tuned to CPU/GPU cores) with backpressure queues; keep Silero VAD lightweight (~1–2 ms per 32 ms frame) in an isolated inference helper off the main loop.
* **Consequences:**
  * *Positive:* FastAPI event loop remains responsive (`< 5 ms` loop lag) under 10 concurrent WebSocket sessions; zero dropped audio frames caused by a simultaneous PDF upload.
  * *Negative:* Requires IPC serialization overhead (negligible for PCM chunks and job IDs) and explicit queue sizing/OOM protection.
* **Alternatives Rejected:**
  * *Direct synchronous calls inside `async def` routes/WebSocket handlers:* Immediately stalls all other connected voice sessions during transcription or PDF parsing.

---

### ADR-007: Pluggable Provider Interfaces via `.env` (Local-First + Cloud-Ready)
* **Status:** Accepted
* **Context:** NFR requires LLM, Embedding, STT, and TTS providers to be swappable via `.env`, supporting both 100% local (privacy-first / air-gapped) and cloud API modes.
* **Decision:** Define strict Python `Protocol` interfaces inside `src/voxscholar/providers/base.py` (`LLMProvider`, `EmbeddingProvider`, `STTProvider`, `TTSProvider`, `ExternalSearchProvider`). Instantiate concrete adapters solely via a factory reading validated Pydantic settings from `.env`. Forbid importing third-party provider SDKs anywhere outside `src/voxscholar/providers/`.
* **Consequences:**
  * *Positive:* Zero vendor lock-in; offline CI tests swap in deterministic mock providers; developers can run fully local (`Ollama` + `bge-base-en-v1.5` + `Faster-Whisper` + `Kokoro-82M`) or hybrid cloud (`OpenAI/Anthropic` + `Deepgram` + `Cartesia/ElevenLabs`) with zero code changes.
  * *Negative:* Slight upfront adapter boilerplate; providers with unique features (e.g., streaming audio formats) must normalize to VoxScholar's canonical PCM/token contract.
* **Alternatives Rejected:**
  * *Direct SDK imports scattered in agent/voice modules:* Makes switching providers or mocking in CI brittle and error-prone.

---

## 2. Risk Register

| ID | Risk | Likelihood | Impact | Mitigation Strategy | Owner |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **R-01** | TTFA exceeds `1,200 ms` on CPU-only laptops running local Whisper + local LLM | High | High | Use `Faster-Whisper` INT8 (`tiny`/`small`), sentence-stream TTS immediately on first clause, and enforce `< 1.0 s` `router_ack` for deep research. Document cloud fallback profile in `.env.example`. | Voice / Infra |
| **R-02** | Acoustic echo triggers false barge-in when user is on laptop speakers without headphones | High | Medium | Enable browser `echoCancellation: true`, add configurable Silero VAD barge-in probability threshold (`VAD_BARGE_IN_THRESHOLD=0.75`) and minimum speech duration (`180 ms`) debounce. | Voice |
| **R-03** | Docling parsing stalls on large scanned PDFs (100+ pages) or consumes excessive RAM | Medium | High | Offload ingestion to bounded worker pool (ADR-006), enforce max file size / page count limits in MVP, stream page-level progress status, and mark failed jobs cleanly. | Ingestion |
| **R-04** | Embedding dimension mismatch when user switches `EMBEDDING_MODEL` in `.env` | Medium | High | Record `embedding_model` and `embedding_dim` metadata on the corpus/table; validate dimension at startup and fail fast with an explicit re-index error if mismatched. | Storage |
| **R-05** | LLM hallucinates citations or leaks Markdown symbols into `spoken_brief` | Medium | High | Deterministic `validate_citations()` strips unretrieved/non-existent citations; `speech_sanitizer` + `validate_tts_buffer()` blocks all forbidden Markdown chars before TTS. | Agent |
| **R-06** | Self-correction loop spikes latency or token spend on ambiguous queries | Low | Medium | Hard-cap Critic retries at `2` iterations (`MAX_CRITIC_LOOPS=2`), set per-node timeouts, and emit immediate `router_ack` progress updates. | Agent |
| **R-07** | External ArXiv/Web search API rate-limits or times out during live research | Medium | Low | Wrap external connectors in circuit breaker + `4.0 s` timeout; degrade gracefully to local hybrid retrieval with explicit disclosure in `research_memo`. | Agent |

---

## 3. Delivery Roadmap (Milestones 1–4)

```mermaid
flowchart LR
    M1["Milestone 1: Ingestion & Hybrid Storage"] --> M2["Milestone 2: Multi-Agent Research Graph"]
    M2 --> M3["Milestone 3: Real-Time Voice Loop"]
    M2 --> M4["Milestone 4: Evaluation Harness"]
    M3 --> M4
```

### Milestone 1 — Ingestion & Hybrid Storage
* **Scope:** Dockerized PostgreSQL 16 (`pgvector` + `tsvector`), Alembic schema migrations, Docling parser, hierarchical parent-child chunking, and `POST /api/v1/documents/ingest`.
* **Dependencies:** Docker Desktop / Engine, pinned `EMBEDDING_PROVIDER` (`local` or cloud).
* **Concrete Deliverables:**
  * `docker/docker-compose.yml` running `db` (`pgvector/pgvector:pg16`) with healthcheck.
  * Alembic initial migration matching [DATABASE_SCHEMA.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/DATABASE_SCHEMA.md).
  * `src/voxscholar/ingestion/` (Docling parser, Markdown heading/page chunker, parent-child linker).
  * Hybrid search repository (`pgvector` cosine + `tsvector` GIN + RRF merge).
* **Exit / Acceptance Criteria:**
  * Ingesting a 10-page multi-column PDF with tables completes asynchronously and returns `doc_id` with status `indexed`.
  * 100% of stored `child_chunks` have non-null `doc_id`, `filename`, `page_number`, `section_title`, `parent_id`, and `embedding`.
  * Hybrid retrieval query returns relevant parent sections in `< 100 ms` (p95) on a 100-document fixture set.

### Milestone 2 — Multi-Agent Research Graph
* **Scope:** LangGraph cyclic workflow (`planner` -> `retriever` -> `critic` -> `synthesizer`), local hybrid + ArXiv/web search tools, contradiction/gap detection with max 2 retry loops, dual-format output contract, and deterministic Speech Sanitizer.
* **Dependencies:** Milestone 1 hybrid retrieval APIs; `LLM_PROVIDER` & `SEARCH_PROVIDER` configured in `.env`.
* **Concrete Deliverables:**
  * `src/voxscholar/agent/` (graph definition, state schema, prompts, retry guards, dual output parser).
  * `src/voxscholar/providers/search/` (ArXiv + optional Tavily/Serper connector with timeout/fallback).
  * Deterministic `speech_sanitizer.py` and citation verifier.
  * Text-mode debug endpoint (`POST /api/v1/research/query`) for headless testing before voice integration.
* **Exit / Acceptance Criteria:**
  * Complex comparative query decomposes into `2–6` sub-queries and synthesizes cited evidence from `>= 2` files.
  * Contradiction test pair triggers Critic flag naming both documents and conflicting values within `<= 2` retry loops.
  * `validate_tts_buffer(output.spoken_brief)` passes with `0` forbidden Markdown characters across 20 test queries.

### Milestone 3 — Real-Time Voice Loop
* **Scope:** FastAPI `/ws/voice` WebSocket server, Silero VAD end-of-speech + generation-fenced barge-in cancellation, isolated Faster-Whisper STT and Kokoro-82M TTS workers, `< 1.0 s` `router_ack` think-out-loud pacing, and minimal browser test client.
* **Dependencies:** Milestone 2 LangGraph streaming interface; local/cloud STT & TTS providers.
* **Concrete Deliverables:**
  * `src/voxscholar/voice/` (session state machine, Silero VAD wrapper, generation fence, STT/TTS worker pool executors).
  * `src/voxscholar/api/ws_voice.py` implementing [API_AND_WEBSOCKET_SPEC.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/API_AND_WEBSOCKET_SPEC.md).
  * `frontend/` minimal browser mic test client (see note below).
  * Load test script simulating 10 concurrent WebSocket audio sessions.
* **Exit / Acceptance Criteria:**
  * Single-hop voice turn achieves `TTFA <= 1,200 ms` (p95) and deep-research turn emits spoken ack `< 1,000 ms` (p95).
  * Interrupting mid-sentence cancels active TTS playback within `<= 150 ms` (p95) with zero stale audio frames leaking from previous `generation_id`.
  * 10 concurrent simulated WebSocket sessions run for 5 minutes with `0` dropped audio frames.

> [!NOTE]
> **Minimal Browser Client Scope (Milestone 3):** Build a lightweight, zero-framework HTML/JS (or Vite + vanilla TS) test harness in `frontend/` — **not** a production SPA. It needs exactly five capabilities: (1) mic capture via `AudioWorklet` resampling to 16 kHz / 16-bit mono PCM with `echoCancellation: true`, (2) binary WebSocket audio send/receive parsing the 12-byte `>III` header (`turn_id`, `generation_id`, `seq`) with a jitter/playback ring buffer cleared on `tts_cancel`, (3) visual turn state indicator (`idle` / `listening` / `thinking` / `speaking`), (4) live transcript + rendered Markdown `research_memo` panel with clickable citations, and (5) simple drag-and-drop file upload calling `POST /api/v1/documents/ingest`.

### Milestone 4 — Evaluation Harness & Observability
* **Scope:** Golden dataset (`evals/golden_dataset.json`), automated RAGAS/DeepEval + deterministic runner, OpenTelemetry span instrumentation exported to Arize Phoenix (default) / LangSmith (optional), and CI/CD regression gate workflow.
* **Dependencies:** Milestones 1–3 operational.
* **Concrete Deliverables:**
  * `evals/golden_dataset.schema.json`, `evals/golden_dataset.json` (40 curated cases across all 4 categories), and `evals/fixtures/`.
  * `src/voxscholar/evals/` (deterministic validators, RAGAS/DeepEval runner, latency benchmark harness).
  * `src/voxscholar/observability/` (OTel setup, span hierarchy from [EVAL_AND_OBSERVABILITY.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/EVAL_AND_OBSERVABILITY.md)).
  * `.github/workflows/eval.yml` PR fast gate + nightly full gate.
* **Exit / Acceptance Criteria:**
  * Full golden dataset run achieves `faithfulness >= 0.95`, `contradiction_detection_accuracy >= 0.90`, `abstention_accuracy = 1.00`, `0` invalid citations, and `0` Markdown chars in TTS buffers.
  * Complete span tree (`turn` -> `vad` -> `stt` -> `router_ack` -> `langgraph.*` -> `speech_sanitizer` -> `tts`) visible in Arize Phoenix UI (`localhost:6006`).
  * Synthetic PR injecting a hallucinated citation or `*` character in TTS buffer is automatically blocked by CI.
