# Product & Technical Requirements Document (PRD / SRS)
**Project Name:** VoxScholar  
**Alternative Code Name:** `doc-pilot-research`  
**Version:** 1.0 (MVP Prototype)  
**Date:** December 21, 2026  

---

## 1. Executive Summary
**VoxScholar** is a voice-first, research-grade AI document assistant that enables users to interrogate local document repositories and live scholarly sources through natural, low-latency spoken conversation. Unlike basic single-hop RAG chatbots, VoxScholar employs a multi-agent reasoning engine to decompose complex queries, cross-reference multiple files, detect contradictions, and deliver concise spoken executive briefs alongside verifiable, page-cited research memos on screen.

---

## 2. Target Users & Core Use Cases
* **Researchers & Academics:** Hands-free literature review, comparing methodologies across dozens of PDFs, and cross-checking claims against live ArXiv/Semantic Scholar papers.
* **Software Architects & Engineers:** Querying dense RFCs, API specs, and system design docs while coding or whiteboarding.
* **Analysts & Legal/Financial Teams:** Due diligence across multi-document data rooms, spotting conflicting numbers, and extracting cited evidence.

---

## 3. Functional Requirements (FR)

### 3.1 Document Ingestion & Indexing
* **FR-1.1 Multi-Format Parsing:** Support PDF, DOCX, TXT, and Markdown uploads via `POST /api/v1/documents/ingest`, preserving multi-column layouts, headings, and tables using **Docling**.
* **FR-1.2 Hierarchical Chunking:** Store small child chunks (for dense semantic retrieval) linked to full parent sections (for contextual synthesis) in PostgreSQL (`pgvector`).
* **FR-1.3 Metadata Preservation:** Tag every indexed chunk with `doc_id`, `filename`, `page_number`, and `section_title`.

### 3.2 Multi-Agent Research Engine (LangGraph)
* **FR-2.1 Query Decomposition (Planner):** Break complex or comparative questions into 2–6 targeted sub-queries.
* **FR-2.2 Hybrid & External Retrieval:** Combine local hybrid search (vector similarity + BM25 keyword search) with live external connectors (ArXiv / web search APIs).
* **FR-2.3 Contradiction & Gap Analysis (Critic):** Evaluate retrieved evidence across sources, flag conflicting claims or missing data, and trigger up to 2 self-correction search loops.
* **FR-2.4 Dual-Format Output:** Generate both a **spoken-friendly brief** (concise, natural prose with zero Markdown/symbols) and a **full research memo** (structured Markdown with inline `[filename, p. X]` citations).

### 3.3 Real-Time Voice Interface
* **FR-3.1 Bi-Directional Audio Streaming:** Establish a low-latency WebSocket connection (`/ws/voice`) streaming raw PCM audio between client and server.
* **FR-3.2 Voice Activity Detection (VAD) & Barge-In:** Use Silero VAD to detect end-of-speech and immediately cancel active TTS playback if the user interrupts mid-sentence.
* **FR-3.3 Speech-to-Text (STT) & Text-to-Speech (TTS):** Transcribe user speech via Faster-Whisper (or cloud STT) and stream sentence-chunked neural audio back via Kokoro/Piper (or cloud TTS).
* **FR-3.4 Conversational Pacing ("Think-Out-Loud"):** Emit an immediate spoken acknowledgment (< 1.0s) when deep multi-hop research is triggered so users never experience dead air.

### 3.4 Evaluation & Observability
* **FR-4.1 Offline Golden Dataset Suite:** Run automated CI/CD evaluations against curated single-hop, multi-hop, contradiction, and unanswerable test cases.
* **FR-4.2 Deterministic & LLM-as-a-Judge Metrics:** Enforce citation existence checks, zero-Markdown speech validation, and RAGAS/DeepEval faithfulness scoring.
* **FR-4.3 Live Telemetry:** Log span-level latency traces (`VAD -> STT -> Agent -> TTS`) and user interruption rates.

---

## 4. Non-Functional Requirements (NFR)

| Category | Requirement / Target Threshold |
| :--- | :--- |
| **Voice Latency (TTFA)** | Time-to-First-Audio **≤ 1,200 ms** for conversational acknowledgments and single-hop turns. |
| **Hallucination & Grounding** | **≥ 95% Faithfulness** score on golden dataset; 100% of factual claims must map to verified source metadata. |
| **Spoken Output Cleanliness** | **0 raw Markdown characters** (`*`, `#`, `|`, `[`) in TTS input buffers. |
| **Modularity / Swappability** | LLM, Embedding, STT, and TTS providers must be configurable via `.env` (supporting both 100% local and cloud API modes). |
| **Concurrency** | Support at least 10 concurrent WebSocket voice sessions per worker instance without audio frame drops. |

---

## 5. System Architecture & Tech Stack

| Layer | Technology Choice | Role |
| :--- | :--- | :--- |
| **Backend & Streaming** | Python 3.11+, FastAPI, Uvicorn, WebSockets | REST ingestion APIs + real-time bi-directional audio transport |
| **Agent Orchestration** | LangGraph | Stateful cyclic multi-agent research & self-correction workflow |
| **Document Parsing** | Docling | Layout-aware PDF/DOCX extraction into structured Markdown |
| **Vector & Relational DB** | PostgreSQL 16 + `pgvector` | Unified storage for parent-child chunks, embeddings, and session state |
| **Voice Pipeline** | Silero VAD + Faster-Whisper + Kokoro-82M | Turn detection, transcription, and low-latency neural speech synthesis |
| **Evaluation & Tracing** | RAGAS / DeepEval + Arize Phoenix / LangSmith | Offline regression gates and online span-level observability |

---

## 6. Milestone Delivery Plan

* **Milestone 1 — Ingestion & Hybrid Storage:** Dockerized Postgres (`pgvector`), Docling parser, and parent-child chunk indexing.
* **Milestone 2 — Multi-Agent Research Graph:** LangGraph planner, local + ArXiv retrieval tools, critic loop, and dual output formatter.
* **Milestone 3 — Real-Time Voice Loop:** WebSocket server, Silero VAD barge-in handling, STT/TTS streaming, and browser mic test client.
* **Milestone 4 — Evaluation Harness:** Golden dataset (`evals/golden_dataset.json`), automated RAGAS + latency test runner, and trace logging.
