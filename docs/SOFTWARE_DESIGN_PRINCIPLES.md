# Software Design Principles: Applying *A Philosophy of Software Design* to VoxScholar
**Source Philosophy:** John Ousterhout, *A Philosophy of Software Design* (APoSD)  
**Scope:** Architectural & implementation guidelines for [ARCHITECTURE.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/ARCHITECTURE.md), [DATABASE_SCHEMA.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/DATABASE_SCHEMA.md), [API_AND_WEBSOCKET_SPEC.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/API_AND_WEBSOCKET_SPEC.md), and [REPO_BLUEPRINT.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/REPO_BLUEPRINT.md).

---

## 1. Diagnosing Complexity in VoxScholar

Ousterhout defines complexity as anything that makes a system hard to understand and modify. Here is where VoxScholar's three symptoms would appear if designed poorly—and our architectural antidote:

| Symptom | Where It Threatens VoxScholar | Architectural Antidote |
| :--- | :--- | :--- |
| **Change Amplification** | Swapping an embedding model or TTS vendor forcing edits across routes, agent nodes, SQL queries, and tests. | Isolate all vendor SDKs and sample-rate conversions inside `providers/`. Enforce a single canonical internal audio format (`16 kHz / 16-bit LE mono PCM`) and startup fail-fast validation for `EMBEDDING_DIM`. |
| **Cognitive Load** | Every API route or voice handler needing to track LangGraph retry counts, `pgvector` HNSW params, `tsvector` weighting, and `(turn_id, generation_id)` fencing rules. | Hide each concern behind a **deep module** with a small, obvious interface (`ResearchEngine.run()`, `DocumentStore.search()`, `VoiceTurnController.push_audio()`). |
| **Unknown Unknowns** | A developer adding a new Markdown formatting rule in the synthesizer prompt without realizing the TTS sanitizer and golden-dataset validator also assume a fixed forbidden-character set. | Single source of truth for invariants (shared `FORBIDDEN_TTS_CHARS` constant, shared `EmbeddingConfig`, shared wire-frame codec) imported by runtime **and** evaluators. |

---

## 2. Deep Modules vs. Shallow Modules

A **deep module** has a minimal interface that hides substantial internal complexity. A **shallow module** exposes a wide interface while doing very little work (pass-through wrappers, premature 5-line helpers, redundant service layers).

### Concrete VoxScholar Module Map

| Module | Depth | Public Interface (Minimal) | Hidden Complexity (Substantial) |
| :--- | :---: | :--- | :--- |
| **`DocumentIngestor`** | Deep | `ingest(file_stream, filename, mime_type) -> IngestResult` | Magic-byte validation, SHA-256 deduplication, Docling layout parsing, OCR fallback, table-header repetition, parent-child chunking, batched embeddings, atomic DB swap. |
| **`HybridRetriever`** | Deep | `search(query, filters, top_k) -> list[ParentContext]` | Dense cosine search (`pgvector`), BM25-style `ts_rank_cd`, RRF fusion (`k=60`), small-corpus exact-scan fallback, per-parent deduplication, citation provenance metadata. |
| **`ResearchEngine`** | Deep | `stream_turn(query, session_id) -> AsyncIterator[TurnEvent]` | Router fast-path ack (`< 1.0 s`), Planner decomposition, parallel local + ArXiv retrieval with circuit breakers, Critic self-correction (`retry_count ≤ 2`), dual-format synthesis, `SpeechSanitizer`, `CitationValidator`. |
| **`VoiceTurnController`** | Deep | `on_pcm_frame(pcm_bytes)` · `cancel()` | Silero VAD windowing, false barge-in debouncing (`≥ 150 ms`), monotonic `(turn_id, generation_id)` fencing, `12-byte >III` binary header packing, stale chunk dropping, TTS sentence chunking. |
| **`SpeechSanitizer`** | Deep | `sanitize(text) -> str` | Stripping Markdown AST/syntax, URLs, citation brackets, LaTeX/symbols, expanding acronyms/abbreviations for natural speech, asserting zero forbidden chars. |

### Shallow Modules to Actively Avoid (Anti-Patterns)
* **Pass-Through Service Classes:** Do **not** create `DocumentController -> DocumentService -> DocumentManager -> DocumentRepository` where intermediate layers only forward parameters unchanged.
* **Fragmented 5-Line Helpers:** Do **not** split `SpeechSanitizer` or `VoiceTurnController` into dozens of tiny one-use functions across separate files. Keep cohesive logic together so a reader understands the full invariant on one screen.

---

## 3. Information Hiding & Leakage Audit

**Rule:** A design decision should live in **one** module. When two modules both depend on the same internal format or detail, that is **information leakage**.

| Leakage Found in Early Drafts | Fix Applied |
| :--- | :--- |
| **`EMBEDDING_DIM` leaked across 4 docs & startup assumptions** (`1024`, `768`, `384`). | Canonicalized on `768` (`BAAI/bge-base-en-v1.5`) as MVP default, and enforced via a **single config source** (`EmbeddingConfig`) that validates DB schema compatibility at boot. |
| **TTS cancellation event name leaked differently across layers** (`tts.clear`, `playback.clear`, `tts_cancel`). | Standardized on one canonical constant/event: **`tts_cancel`**. |
| **TTS binary header format duplicated in prose** (`4-byte` vs. `12-byte >III`). | Standardized on one **`AudioFrameCodec`** encapsulating `struct.pack(">III", turn_id, generation_id, seq)`. Neither the WebSocket handler nor the TTS worker should manually slice bytes. |
| **Kokoro-82M `24 kHz` native sample rate leaking upward** into `voice/` and client logic. | Absorbed **inside** `providers/tts/kokoro.py`. Every internal component sees only canonical `16 kHz / 16-bit LE mono PCM`. |

---

## 4. Pull Complexity Downwards

> *It is more important for a module to have a simple interface than a simple implementation.*

Callers (API routes, LangGraph nodes, tests) should not be burdened with internal knobs, flags, or cleanup duties:

* **Provider Adapters Absorb Weirdness:** Rate limits, retries, backoff, audio resampling, and streaming chunk normalization live **inside** `providers/{llm,stt,tts,search}/`, never inside `agent/` or `api/`.
* **Safe Defaults Over Flag Explosion:** `HybridRetriever.search(query)` chooses RRF fusion, `ef_search`, and small-corpus exact-scan switching automatically based on corpus size—callers do not pass `use_exact_scan`, `rrf_k`, or `ef_search`.
* **Automatic Barge-In Fencing:** Callers call `turn_controller.on_pcm_frame(pcm)`. They do **not** manually track `generation_id`, cancel background tasks, or flush stale audio buffers.

---

## 5. Define Errors Out of Existence

Instead of forcing callers to catch exceptions for harmless edge cases, shape APIs so those states are naturally valid:

| Operation | Traditional (Exception-Heavy) | APoSD (Error Defined Out of Existence) |
| :--- | :--- | :--- |
| **`DELETE /api/v1/documents/{doc_id}`** | Throws `404 DOCUMENT_NOT_FOUND` if already deleted, forcing callers to catch/ignore retries. | **Idempotent delete:** Deleting a missing `doc_id` succeeds cleanly (`deleted: false`, `200 OK`) unless syntax is invalid (`400 INVALID_UUID`). |
| **`tts_cancel` when idle** | Throws `409 NO_ACTIVE_TURN` if the server finishes speaking milliseconds before barge-in arrives. | **Safe no-op:** Cancelling an inactive or already-completed turn simply returns cleanly and leaves the session ready for input. |
| **Duplicate file upload (same SHA-256)** | Throws `409 CONFLICT` forcing the user to look up the existing document manually. | Returns the existing indexed `doc_id` with `status: "already_indexed"` (preserving idempotency). |
| **External ArXiv timeout** | Fails the entire research turn with `504 GATEWAY_TIMEOUT`. | Degrades gracefully to local corpus hits and records `external_status: "degraded"` in metadata/memo. |
| **`SpeechSanitizer` encountering unknown symbols** | Raises `ValueError` during live audio playback, dropping the user's answer. | Strips/normalizes unknown symbols defensively so TTS always receives clean prose (strict assertion runs in CI/evals). |

*(Exceptions remain appropriate for genuine invariant violations—e.g., corrupted PDF magic bytes, DB down, or mismatched `EMBEDDING_DIM` at startup.)*

---

## 6. Strategic vs. Tactical Programming

* **Invest 10–20% upfront** in clean module interfaces, provider `Protocol`s, and deterministic eval gates (`evals/golden_dataset.json`). That small investment compounds across Milestones 1–4.
* **Reject "tactical tornadoes":** Do not bypass `providers/` to import `openai` directly in a LangGraph node "just to demo faster," and do not ship a prompt tweak without running the deterministic citation + zero-Markdown gates.

---

## 7. Commenting Standard (Why & Abstractions, Not What)

Good comments capture information that **cannot** be read from Python syntax or type hints:
* **Interface docstrings** explain invariants, units, ownership, and edge-case semantics (e.g., *"Always yields `16 kHz / 16-bit LE mono PCM`; drops frames from superseded `generation_id` silently"*).
* **Implementation comments** explain **why** a non-obvious threshold or order matters (e.g., *"`>= 150 ms` sustained speech prevents coughs/backchannels from triggering false barge-in"*).
* **Never** write comments that merely restate code (e.g., `# increment retry count`).
