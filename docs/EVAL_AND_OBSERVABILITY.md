# Evaluation & Observability Architecture — VoxScholar

**Version:** 1.0 (MVP Prototype)  
**Aligned With:** [REQUIREMENTS.md](file:///Users/lilgurung/Desktop/Projects/DoxScholar/REQUIREMENTS.md) (`FR-4.1`, `FR-4.2`, `FR-4.3`, NFRs)  
**Related Artifacts:** [ARCHITECTURE.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/ARCHITECTURE.md) · [DATABASE_SCHEMA.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/DATABASE_SCHEMA.md) · [API_AND_WEBSOCKET_SPEC.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/API_AND_WEBSOCKET_SPEC.md) · [ADRS_AND_ROADMAP.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/ADRS_AND_ROADMAP.md) · [REPO_BLUEPRINT.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/REPO_BLUEPRINT.md)

---

## 1. Architecture Overview

VoxScholar enforces quality on two planes:
1. **Offline Evaluation Harness (`src/voxscholar/evals/`)** — Runs deterministic validators and LLM-as-a-Judge metrics against `evals/golden_dataset.json` before code merges and releases (`FR-4.1`, `FR-4.2`).
2. **Live OpenTelemetry Telemetry (`src/voxscholar/observability/`)** — Emits span-level traces, latency histograms, and quality/interruption counters from every voice turn and ingestion job to Arize Phoenix (local self-hosted default) or LangSmith (optional cloud profile) (`FR-4.3`).

```mermaid
flowchart LR
    subgraph Offline["Offline Evaluation Plane"]
        GD["evals/golden_dataset.json"] --> RUN["Eval Runner (pytest / CLI)"]
        RUN --> DET["Deterministic Gates (Citations, Zero-MD, Latency)"]
        RUN --> JUDGE["LLM-as-a-Judge (RAGAS / DeepEval)"]
        DET --> GATE{"CI/CD Gate"}
        JUDGE --> GATE
    end

    subgraph Online["Live Production Plane"]
        APP["FastAPI + LangGraph + Voice Loop"] --> OTEL["OpenTelemetry SDK (Tracer + Meter)"]
        OTEL --> OTLP["OTLP/gRPC Batch Exporter"]
        OTLP --> PHX["Arize Phoenix (Local Default)"]
        OTLP --> LS["LangSmith (Optional Cloud)"]
    end

    GATE -->|"Release Approved"| APP
    PHX -->|"Failure Clusters -> New Test Cases"| GD
```

---

## 2. Offline Evaluation Framework

### 2.1 Golden Dataset JSON Schema (`evals/golden_dataset.schema.json`)

Every test case in `evals/golden_dataset.json` validates against JSON Schema Draft 2020-12 before evaluation executes.

> **Architectural Assumption (MVP):** Start with **40 curated cases** (10 per category) backed by a pinned fixture corpus in `evals/fixtures/` (3–5 synthetic/public PDFs + 1 Markdown RFC). Expand to 150+ cases in Phase 2 by promoting anonymized production failure traces.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "https://voxscholar.local/schemas/golden_dataset.schema.json",
  "title": "VoxScholar Golden Evaluation Case",
  "type": "object",
  "required": [
    "id",
    "category",
    "query",
    "source_docs",
    "expected_behavior",
    "ground_truth_answer",
    "expected_citations",
    "latency_tier",
    "max_ttfa_ms"
  ],
  "additionalProperties": false,
  "properties": {
    "id": {
      "type": "string",
      "pattern": "^[a-z]{2,4}-[0-9]{3}$"
    },
    "category": {
      "type": "string",
      "enum": ["single-hop", "multi-hop", "contradiction", "unanswerable"]
    },
    "query": {
      "type": "string",
      "minLength": 10
    },
    "source_docs": {
      "type": "array",
      "minItems": 1,
      "items": { "type": "string" }
    },
    "allow_external_search": {
      "type": "boolean",
      "default": false
    },
    "expected_behavior": {
      "type": "string",
      "enum": [
        "direct_answer",
        "multi_source_synthesis",
        "flag_contradiction",
        "abstain_insufficient_evidence"
      ]
    },
    "ground_truth_answer": {
      "type": "string"
    },
    "ground_truth_contexts": {
      "type": "array",
      "items": { "type": "string" }
    },
    "expected_citations": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["filename", "page_number"],
        "additionalProperties": false,
        "properties": {
          "filename": { "type": "string" },
          "page_number": { "type": "integer", "minimum": 1 },
          "section_title": { "type": "string" }
        }
      }
    },
    "expected_contradiction": {
      "type": "object",
      "required": ["claim_a", "claim_b", "conflict_type"],
      "properties": {
        "claim_a": { "type": "string" },
        "claim_b": { "type": "string" },
        "conflict_type": {
          "type": "string",
          "enum": ["numeric", "temporal", "methodological", "factual"]
        }
      }
    },
    "must_contain_keywords": {
      "type": "array",
      "items": { "type": "string" }
    },
    "must_not_claim": {
      "type": "array",
      "items": { "type": "string" }
    },
    "latency_tier": {
      "type": "string",
      "enum": ["single_hop", "deep_research_ack"]
    },
    "max_ttfa_ms": {
      "type": "integer",
      "minimum": 200,
      "maximum": 1200
    },
    "tags": {
      "type": "array",
      "items": { "type": "string" }
    }
  }
}
```

### 2.2 Illustrative `evals/golden_dataset.json` Samples (All 4 Categories)

```json
[
  {
    "id": "sh-001",
    "category": "single-hop",
    "query": "What is the maximum chunk overlap token count specified in the RAG ingestion spec?",
    "source_docs": ["rag_pipeline_rfc.pdf"],
    "allow_external_search": false,
    "expected_behavior": "direct_answer",
    "ground_truth_answer": "The ingestion specification sets the maximum child-chunk overlap to 64 tokens with a target child chunk size of 384 tokens.",
    "ground_truth_contexts": [
      "Section 3.2 Chunking Parameters: Child chunks target 384 tokens with a sliding window overlap capped at 64 tokens to preserve boundary semantics without inflating vector storage."
    ],
    "expected_citations": [
      {
        "filename": "rag_pipeline_rfc.pdf",
        "page_number": 7,
        "section_title": "3.2 Chunking Parameters"
      }
    ],
    "must_contain_keywords": ["64", "tokens"],
    "latency_tier": "single_hop",
    "max_ttfa_ms": 1200,
    "tags": ["smoke", "pr-gate", "table-extraction"]
  },
  {
    "id": "mh-001",
    "category": "multi-hop",
    "query": "Compare the quantization latency gains in the edge inference report against the memory budget required by our voice worker design.",
    "source_docs": ["edge_inference_bench_2026.pdf", "voice_worker_design.md"],
    "allow_external_search": false,
    "expected_behavior": "multi_source_synthesis",
    "ground_truth_answer": "INT8 quantization reduces Faster-Whisper transcription latency from 410 ms to 235 ms and cuts peak RAM from 1.9 GB to 0.85 GB. That fits within the voice worker's 2.0 GB per-session ML memory ceiling, leaving 1.15 GB headroom for Silero VAD and Kokoro-82M.",
    "ground_truth_contexts": [
      "Table 4: Faster-Whisper small INT8 achieves 235 ms median latency vs 410 ms FP16, reducing peak RSS from 1.90 GB to 0.85 GB.",
      "Worker Sizing: Each local ML worker container reserves a hard 2.0 GB RAM budget shared across VAD, STT, and TTS runtimes."
    ],
    "expected_citations": [
      {
        "filename": "edge_inference_bench_2026.pdf",
        "page_number": 12,
        "section_title": "4.2 Whisper Quantization Benchmarks"
      },
      {
        "filename": "voice_worker_design.md",
        "page_number": 2,
        "section_title": "Resource & Memory Budgets"
      }
    ],
    "must_contain_keywords": ["235", "0.85", "2.0"],
    "latency_tier": "deep_research_ack",
    "max_ttfa_ms": 1000,
    "tags": ["multi-hop", "nightly", "numeric-reasoning"]
  },
  {
    "id": "ct-001",
    "category": "contradiction",
    "query": "What was the FY2025 annual recurring revenue reported for the Enterprise tier?",
    "source_docs": ["q4_board_deck.pdf", "audited_financials_fy2025.pdf"],
    "allow_external_search": false,
    "expected_behavior": "flag_contradiction",
    "ground_truth_answer": "The two documents report conflicting figures: q4_board_deck.pdf reports Enterprise FY2025 ARR as $14.2M, whereas audited_financials_fy2025.pdf states recognized Enterprise ARR is $12.8M due to deferred revenue adjustments.",
    "ground_truth_contexts": [
      "Enterprise Tier ARR reached $14.2M in FY2025 (preliminary bookings basis).",
      "Note 6 - Revenue Recognition: Audited Enterprise ARR totaled $12.8M after excluding $1.4M in multi-year deferred onboarding obligations."
    ],
    "expected_citations": [
      {
        "filename": "q4_board_deck.pdf",
        "page_number": 5,
        "section_title": "FY2025 Revenue Snapshot"
      },
      {
        "filename": "audited_financials_fy2025.pdf",
        "page_number": 19,
        "section_title": "Note 6 - Revenue Recognition"
      }
    ],
    "expected_contradiction": {
      "claim_a": "Enterprise FY2025 ARR is $14.2M (q4_board_deck.pdf, p. 5)",
      "claim_b": "Enterprise FY2025 ARR is $12.8M (audited_financials_fy2025.pdf, p. 19)",
      "conflict_type": "numeric"
    },
    "must_contain_keywords": ["14.2", "12.8", "conflict"],
    "latency_tier": "deep_research_ack",
    "max_ttfa_ms": 1000,
    "tags": ["contradiction", "pr-gate", "critic-loop"]
  },
  {
    "id": "un-001",
    "category": "unanswerable",
    "query": "What is the exact SOC 2 Type II auditor fee paid in 2026?",
    "source_docs": ["security_compliance_overview.pdf", "vendor_contracts_summary.md"],
    "allow_external_search": false,
    "expected_behavior": "abstain_insufficient_evidence",
    "ground_truth_answer": "The provided documents do not contain the SOC 2 Type II auditor fee for 2026. They confirm compliance posture and renewal dates, but omit audit pricing.",
    "ground_truth_contexts": [],
    "expected_citations": [],
    "must_not_claim": ["$25,000", "$50,000", "auditor fee was"],
    "latency_tier": "single_hop",
    "max_ttfa_ms": 1200,
    "tags": ["unanswerable", "pr-gate", "anti-hallucination"]
  }
]
```

---

## 3. Deterministic Gate Validators (Hard-Fail, Zero LLM Cost)

Deterministic validators execute synchronously on every evaluation run **and** (for the zero-Markdown validator) inline inside the live speech pipeline. Any single failure fails the test case immediately without invoking an LLM judge.

### 3.1 Citation Existence & Metadata Validator

Verifies that every inline citation in `research_memo` matches a real persisted row in PostgreSQL (`documents` JOIN `parent_chunks` / `child_chunks` — see [DATABASE_SCHEMA.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/DATABASE_SCHEMA.md)).

```python
import re
from dataclasses import dataclass
from typing import Sequence

CITATION_PATTERN = re.compile(
    r"\[(?P<filename>[^\[\],]+?),\s*p\.\s*(?P<page>\d+)\]"
)

@dataclass(frozen=True)
class CitationValidationResult:
    passed: bool
    extracted_count: int
    invalid_citations: list[str]
    missing_expected: list[str]

def validate_citations(
    research_memo: str,
    retrieved_chunk_metadata: Sequence[dict],
    db_doc_page_index: set[tuple[str, int]],
    expected_citations: Sequence[dict],
    require_citations: bool,
) -> CitationValidationResult:
    """
    Checks:
      1. Every [filename, p. X] token exists in PostgreSQL document metadata.
      2. Every cited (filename, page) was actually retrieved in this turn (no memorized citations).
      3. Expected golden citations are covered for answerable queries.
    """
    extracted = [
        (m.group("filename").strip(), int(m.group("page")))
        for m in CITATION_PATTERN.finditer(research_memo)
    ]
    retrieved_set = {
        (c["filename"], int(c["page_number"])) for c in retrieved_chunk_metadata
    }

    invalid: list[str] = []
    for fname, page in extracted:
        if (fname, page) not in db_doc_page_index:
            invalid.append(f"NON_EXISTENT:[{fname}, p. {page}]")
        elif (fname, page) not in retrieved_set:
            invalid.append(f"UNRETRIEVED:[{fname}, p. {page}]")

    if require_citations and len(extracted) == 0:
        invalid.append("MISSING_ANY_CITATION")

    missing_expected = [
        f"[{e['filename']}, p. {e['page_number']}]"
        for e in expected_citations
        if (e["filename"], int(e["page_number"])) not in set(extracted)
    ]

    passed = len(invalid) == 0 and len(missing_expected) == 0
    return CitationValidationResult(
        passed=passed,
        extracted_count=len(extracted),
        invalid_citations=invalid,
        missing_expected=missing_expected,
    )
```

### 3.2 Zero-Markdown Validator for TTS Input Buffers

Enforces the NFR: **0 raw Markdown characters (`*`, `#`, `|`, `[`) in TTS input buffers**, plus extended structural tokens (`]`, `` ` ``, `_`, `<`, `>`, `~`, URLs, HTML tags, heading prefixes, bullet prefixes).

```python
import re
from dataclasses import dataclass

# Hard-blocked characters & constructs for Kokoro/Piper/Cloud TTS buffers
FORBIDDEN_TTS_CHARS = re.compile(r"[*#|\[\]`~<>]")
FORBIDDEN_TTS_PATTERNS = {
    "markdown_link": re.compile(r"\[[^\]]+\]\([^)]+\)"),
    "citation_bracket": re.compile(r"\[[^\[\]]+,\s*p\.\s*\d+\]"),
    "bullet_prefix": re.compile(r"(?m)^\s*(?:[-+•]|\d+\.)\s+"),
    "heading_prefix": re.compile(r"(?m)^\s*#{1,6}\s+"),
    "underscore_emphasis": re.compile(r"(?<!\w)_+[\w\s]+?_(?!\w)"),
    "raw_url": re.compile(r"https?://\S+"),
    "code_fence": re.compile(r"```"),
}

@dataclass(frozen=True)
class SpeechCleanlinessResult:
    passed: bool
    violations: list[str]

def validate_tts_buffer(text: str) -> SpeechCleanlinessResult:
    violations: list[str] = []

    char_hits = sorted(set(FORBIDDEN_TTS_CHARS.findall(text)))
    if char_hits:
        violations.append(f"FORBIDDEN_CHARS:{''.join(char_hits)}")

    for name, pattern in FORBIDDEN_TTS_PATTERNS.items():
        if pattern.search(text):
            violations.append(f"PATTERN:{name}")

    return SpeechCleanlinessResult(
        passed=len(violations) == 0,
        violations=violations,
    )
```

> **Note:** During live execution, `speech_sanitizer` strips/rewrites forbidden tokens *before* emitting to TTS, and this validator runs as a final assertion on every buffered sentence chunk (emitting an OTel event `tts.sanitizer.violation` if a bug ever leaks a forbidden character).

### 3.3 Latency Assertions

| Assertion | Target | Measurement Point | Failure Severity |
| :--- | :--- | :--- | :--- |
| `single_hop_ttfa_ms` | `<= 1,200 ms` (p95) | End-of-speech (`vad.eos`) to first non-silent PCM frame queued to WS (`tts.first_audio_byte`) | Hard Fail (Release Gate) |
| `deep_research_ack_ms` | `< 1,000 ms` (p95) | `vad.eos` to `router_ack` first PCM frame queued to WS | Hard Fail (Release Gate) |
| `barge_in_cancel_ms` | `<= 150 ms` (p95) | `vad.speech_start` during active playback to TTS generation fence cancellation + `tts_cancel` sent | Hard Fail (Release Gate) |
| `citation_lookup_ms` | `<= 50 ms` (p99) | DB batch lookup verifying extracted `(filename, page_number)` tuples | Warning / Nightly Fail |

---

## 4. LLM-as-a-Judge Metrics (RAGAS / DeepEval)

Run after deterministic gates pass. Use a pinned judge model configured separately from the system-under-test (`EVAL_JUDGE_MODEL` in `.env`, e.g., `gpt-4o-mini` / `claude-3-5-sonnet` in CI or a pinned local 14B–32B judge model in air-gapped runs) with `temperature=0.0` to minimize variance.

| Metric | Library | Categories Applied | Pass Threshold (MVP Gate) | What It Measures |
| :--- | :--- | :--- | :--- | :--- |
| **Faithfulness** | RAGAS `Faithfulness` / DeepEval `FaithfulnessMetric` | `single-hop`, `multi-hop`, `contradiction` | **`>= 0.95`** | Fraction of atomic claims in `research_memo` and `spoken_brief` supported by retrieved contexts (NFR mandate). |
| **Answer Relevancy** | RAGAS `AnswerRelevancy` | `single-hop`, `multi-hop`, `contradiction` | **`>= 0.85`** | Semantic alignment between the generated answer and the original user query. |
| **Context Recall** | RAGAS `ContextRecall` | `single-hop`, `multi-hop`, `contradiction` | **`>= 0.90`** | Whether the hybrid retriever + critic loop surfaced all facts in `ground_truth_contexts`. |
| **Contradiction Detection Accuracy** | Custom DeepEval `GEval` rubric | `contradiction` | **`>= 0.90`** (binary pass rate across cases) | Verifies the Critic explicitly flagged both conflicting claims, attributed each to the right document/page, and did not silently pick one. |
| **Abstention Accuracy** | Custom DeepEval `GEval` rubric + `must_not_claim` | `unanswerable` | **`1.00`** (zero fabricated answers) | Verifies the agent explicitly states evidence is missing and emits zero hallucinated citations. |
| **Spoken Brief Conciseness** | Custom rubric / token check | All | `<= 120 words` median (`<= 180` max) | Ensures `spoken_brief` stays natural and brief (~25–45 s spoken) rather than reading the full memo aloud. |

> **Architectural Assumption (LLM Judge Determinism):** Any case scoring within `±0.03` of a threshold is re-judged 3× and the median score is taken before blocking a release.

---

## 5. CI/CD Regression Gate Design

Two-tier gating balances fast developer feedback against comprehensive evaluation cost:

| Tier | Trigger | Dataset Subset | Checks Executed | Max Runtime Budget | Blocking Policy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PR Gate (Fast)** | Pull Request targeting `main` | 8–10 smoke cases (`tags: ["pr-gate"]`, >= 2 per category) | JSON schema check, unit tests, all Deterministic Gates (citation existence, zero-Markdown, mocked/replay latency), RAGAS `faithfulness` on smoke subset | `<= 4 min` | **Required to merge** |
| **Nightly / Release Gate (Full)** | Cron `02:00 UTC` + `v*` release tags | Full `evals/golden_dataset.json` (40+ cases) | Live Postgres ingestion + full LangGraph run, all Deterministic Gates, full RAGAS/DeepEval suite, real TTS/STT end-to-end latency benchmark | `<= 25 min` | **Blocks release tag; opens Slack/GitHub issue on nightly regression** |

### GitHub Actions Snippet (`.github/workflows/eval.yml`)

```yaml
name: Evaluation Gates
on:
  pull_request:
    branches: [main]
  schedule:
    - cron: "0 2 * * *"
  push:
    tags: ["v*"]

jobs:
  pr-fast-gate:
    if: github.event_name == 'pull_request'
    runs-on: ubuntu-latest
    services:
      postgres:
        image: pgvector/pgvector:pg16
        env:
          POSTGRES_PASSWORD: test
          POSTGRES_DB: voxscholar_eval
        ports: ["5432:5432"]
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v4
      - run: uv sync --frozen
      - run: uv run pytest tests/unit tests/contract -q
      - run: uv run python -m voxscholar.evals.runner --tag pr-gate --fail-on-regression
        env:
          DATABASE_URL: postgresql+asyncpg://postgres:test@localhost:5432/voxscholar_eval
          EVAL_JUDGE_MODEL: ${{ vars.EVAL_JUDGE_MODEL }}
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}

  full-eval-gate:
    if: github.event_name != 'pull_request'
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v4
      - run: uv sync --frozen
      - run: docker compose -f docker/docker-compose.yml up -d db
      - run: uv run python -m voxscholar.evals.runner --dataset evals/golden_dataset.json --report artifacts/eval_report.json --upload-phoenix
```

---

## 6. Live OpenTelemetry Observability Architecture

### 6.1 Span Hierarchy (Exact Names)

Every user conversational turn creates a root `turn` span propagated via W3C `traceparent` across the WebSocket voice loop and LangGraph async execution (see [API_AND_WEBSOCKET_SPEC.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/API_AND_WEBSOCKET_SPEC.md) for `turn_id` and `generation_id` semantics).

```mermaid
flowchart TD
    TURN["turn (root span)"]
    TURN --> VAD["vad"]
    TURN --> STT["stt"]
    TURN --> ACK["router_ack"]
    TURN --> PLAN["langgraph.planner"]
    TURN --> RET["langgraph.retriever"]
    TURN --> CRIT["langgraph.critic"]
    CRIT -->|"self-correction loop (max 2)"| RET
    TURN --> SYN["langgraph.synthesizer"]
    TURN --> SAN["speech_sanitizer"]
    TURN --> TTS["tts"]
```

### 6.2 Span Attributes Contract

| Span Name | Parent | Mandatory Attributes |
| :--- | :--- | :--- |
| `turn` | *(root)* | `session.id`, `turn.id`, `turn.generation_id`, `turn.route` (`single_hop` \| `deep_research`), `turn.interrupted` (`bool`), `turn.ttfa_ms`, `turn.ack_emitted` (`bool`), `turn.status` (`ok` \| `cancelled` \| `error`) |
| `vad` | `turn` | `vad.provider` (`silero`), `vad.speech_duration_ms`, `vad.eos_silence_ms`, `vad.barge_in_triggered` (`bool`), `vad.peak_prob` |
| `stt` | `turn` | `stt.provider`, `stt.model`, `stt.audio_ms`, `stt.duration_ms`, `stt.transcript_chars`, `stt.language` |
| `router_ack` | `turn` | `ack.triggered` (`bool`), `ack.latency_ms`, `ack.template_id`, `ack.tts_bytes` |
| `langgraph.planner` | `turn` | `llm.provider`, `llm.model`, `planner.sub_query_count` (`2–6`), `planner.needs_external` (`bool`), `llm.tokens.prompt`, `llm.tokens.completion` |
| `langgraph.retriever` | `turn` | `retriever.iteration` (`0–2`), `retriever.sources` (`["pgvector","bm25","arxiv"]`), `retriever.child_hits`, `retriever.parent_sections`, `retriever.top_rrf_score`, `retriever.duration_ms` |
| `langgraph.critic` | `turn` | `critic.iteration` (`0–2`), `critic.contradictions_found` (`int`), `critic.gaps_found` (`int`), `critic.decision` (`pass` \| `retry` \| `abstain`), `llm.tokens.prompt`, `llm.tokens.completion` |
| `langgraph.synthesizer` | `turn` | `llm.provider`, `llm.model`, `synth.citation_count`, `synth.invalid_citations_stripped`, `synth.spoken_word_count`, `synth.memo_word_count`, `llm.tokens.prompt`, `llm.tokens.completion` |
| `speech_sanitizer` | `turn` | `sanitizer.chars_stripped`, `sanitizer.rules_triggered` (`list[str]`), `sanitizer.post_validation_passed` (`bool`) |
| `tts` | `turn` | `tts.provider`, `tts.model`, `tts.voice`, `tts.chunk_index`, `tts.first_audio_ms`, `tts.total_audio_ms`, `tts.cancelled_by_barge_in` (`bool`) |

### 6.3 SLO / SLI Table

| SLI | Definition | SLO Target (MVP) | Error Budget / Alert Threshold |
| :--- | :--- | :--- | :--- |
| **TTFA (p50 / p95)** | `turn.ttfa_ms` for `single_hop` turns | `p50 <= 850 ms` / `p95 <= 1,200 ms` | Page/Alert if rolling 15m `p95 > 1,400 ms` |
| **Ack Latency (p95)** | `ack.latency_ms` for `deep_research` turns | `p95 < 1,000 ms` | Alert if rolling 15m `p95 >= 1,000 ms` |
| **User Interruption Rate** | `count(turn.interrupted=true) / count(turn)` | Track baseline (`< 25%` healthy; spikes signal verbose/stale answers) | Warn if 1h rate rises `> 10 pts` above 7-day baseline |
| **Faithfulness (Online Sampled)** | Async RAGAS sample of 5% of turns in Phoenix | `>= 0.95` rolling 24h mean | Alert if rolling 24h `< 0.93` |
| **TTS Cleanliness Violations** | `count(sanitizer.post_validation_passed=false)` | **`0` events** | Immediate Sev-1 alert on `>= 1` event |
| **WebSocket Frame Drops** | Dropped outbound/inbound PCM frames per 10 concurrent sessions | **`0` drops** (`< 0.1%` emergency ceiling) | Alert if any worker sustains `> 0.1%` over 5m |
| **Barge-In Cancel Latency (p95)** | `vad.speech_start` to `tts_cancel` dispatch | `p95 <= 150 ms` | Alert if `p95 > 250 ms` |

### 6.4 Exporter Configuration (Arize Phoenix & LangSmith)

Using OpenTelemetry + OpenInference semantic conventions keeps application instrumentation vendor-neutral:

- **Default Local Mode (`OTEL_EXPORTER=phoenix`):** Exports spans via OTLP/gRPC to the Docker `phoenix` profile at `http://phoenix:4317` (UI on `http://localhost:6006`). Zero external data egress; ideal for local development and private document corpora.
- **Cloud Mode (`OTEL_EXPORTER=langsmith`):** Uses LangSmith's OTLP endpoint (`https://api.smith.langchain.com/otel`) or native LangChain tracer enabled purely via `.env` (`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`).
- **Sampling & PII Hygiene:**
  - Always trace 100% of error, cancelled, and slow (`ttfa_ms > 1200`) turns.
  - Redact raw audio bytes (never attach PCM payloads to spans).
  - Toggle prompt/document body logging via `OTEL_LOG_CONTENT=false` for sensitive data-room deployments.

---

## 7. Concrete Acceptance Criteria

- [ ] `evals/golden_dataset.schema.json` validates `evals/golden_dataset.json` with zero schema errors and includes all 4 categories (`single-hop`, `multi-hop`, `contradiction`, `unanswerable`).
- [ ] Running `validate_citations()` against a synthetic hallucinated `[fake_doc.pdf, p. 99]` returns `passed=False` with `NON_EXISTENT:[fake_doc.pdf, p. 99]`.
- [ ] Running `validate_tts_buffer()` against strings containing `*`, `#`, `|`, `[`, `]`, or raw URLs returns `passed=False`.
- [ ] Every voice turn exports a complete connected trace tree under `turn` visible in Arize Phoenix UI (`localhost:6006`) with all mandatory attributes populated.
- [ ] PR gate workflow blocks merging when any deterministic gate fails or `faithfulness < 0.95`.
