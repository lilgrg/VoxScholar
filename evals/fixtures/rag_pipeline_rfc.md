# RAG Ingestion & Voice Pipeline Specification (RFC-012)

## 1. Hierarchical Chunking Parameters

Documents are parsed with Docling into parent sections and indexed into PostgreSQL 16 with `pgvector`. Child chunks target 384 tokens with a sliding window overlap capped at 64 tokens to preserve boundary semantics without inflating vector storage. Parent sections retain full heading context up to 1,200 tokens.

## 2. Embedding & Retrieval Configuration

The canonical embedding model is `BAAI/bge-base-en-v1.5` producing 768-dimensional float32 vectors indexed with HNSW (`m = 16`, `ef_construction = 64`, cosine distance). Hybrid search combines dense cosine similarity and `tsvector` lexical ranking via Reciprocal Rank Fusion (RRF) with `k = 60`.

## 3. Real-Time Audio Contract

Internal voice transport uses 16 kHz, 16-bit signed little-endian mono PCM (`s16le`) in 32 ms frames (512 samples, 1,024 payload bytes). Server-to-client binary audio frames prepend a 12-byte big-endian fencing header (`>III`: `turn_id`, `generation_id`, `seq`). On barge-in, the server emits `tts_cancel` and clients immediately clear the playback ring buffer.

## 4. Voice Latency & Quality Budgets

Time-to-First-Audio (TTFA) MUST be at or below 1,200 ms for conversational acknowledgments and single-hop turns. Spoken briefs passed to TTS buffers MUST contain zero raw Markdown characters (`*`, `#`, `|`, `[`).
