# VoxScholar (`doc-pilot-research`)

A voice-first, research-grade multi-agent AI document assistant that lets you interrogate local document repositories and live scholarly sources through low-latency spoken conversation.

VoxScholar delivers **dual-format outputs** on every turn:
- **Spoken brief:** concise, natural prose sanitized to contain zero raw Markdown (`*`, `#`, `|`, `[`, etc.) for clean TTS playback.
- **Research memo:** structured Markdown with verified inline `[filename, p. X]` citations and detected cross-source contradictions.

## Key Features
- **Hierarchical ingestion & hybrid retrieval:** Parent-child chunking with metadata preservation (`doc_id`, `filename`, `page_number`, `section_title`), SHA-256 deduplication, and Reciprocal Rank Fusion (`k=60`) combining dense vector similarity (`pgvector`, 768d `BAAI/bge-base-en-v1.5`) and lexical ranking (`tsvector` GIN).
- **Multi-agent research engine:** Query decomposition (2–6 sub-queries), parallel local + external (ArXiv) retrieval with graceful timeout degradation, contradiction/gap analysis (`retry_count <= 2`), and strict `(filename, page_number)` citation validation.
- **Real-time voice loop (`/ws/voice`):** Canonical `16 kHz / 16-bit LE mono PCM` streaming, 12-byte big-endian `>III` (`turn_id`, `generation_id`, `seq`) binary TTS headers, generation-fenced barge-in cancellation (`tts_cancel`), and overlapped `< 1.0s` spoken acknowledgments.
- **Swappable providers via `.env`:** All vendor/ML SDKs are isolated inside `src/voxscholar/providers/`. Ships with zero-external-dependency mock/in-memory adapters so the full app, voice client, tests, and evals run offline without Docker or API keys.
- **Built-in evaluation harness:** Automated checks against `evals/golden_dataset.json` covering `single-hop`, `multi-hop`, `contradiction`, and `unanswerable` cases.

## Quickstart (Local / Zero-Docker)

```bash
uv venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run the API + browser voice test client
.venv/bin/uvicorn voxscholar.main:app --reload
```

Open `http://127.0.0.1:8000` for the minimal AudioWorklet voice & memo test client.

## Verification

```bash
# Run unit, contract, integration, and 10-session WS concurrency tests
.venv/bin/pytest -v

# Run golden dataset evaluation harness
.venv/bin/python -m voxscholar.evals.runner
```

## Production Stack (Docker + PostgreSQL 16 / `pgvector`)

```bash
cp .env.example .env
# Set STORAGE_BACKEND=postgres and configure your LLM/STT/TTS providers
docker compose -f docker/docker-compose.yml up --build
```

Optional observability profile (Arize Phoenix):
```bash
docker compose -f docker/docker-compose.yml --profile observability up --build
```

## Documentation
- [REQUIREMENTS.md](REQUIREMENTS.md)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/DATABASE_SCHEMA.md](docs/DATABASE_SCHEMA.md)
- [docs/API_AND_WEBSOCKET_SPEC.md](docs/API_AND_WEBSOCKET_SPEC.md)
- [docs/EVAL_AND_OBSERVABILITY.md](docs/EVAL_AND_OBSERVABILITY.md)
- [docs/ADRS_AND_ROADMAP.md](docs/ADRS_AND_ROADMAP.md)
- [docs/REPO_BLUEPRINT.md](docs/REPO_BLUEPRINT.md)
- [docs/SOFTWARE_DESIGN_PRINCIPLES.md](docs/SOFTWARE_DESIGN_PRINCIPLES.md)

## License

Released under the [MIT License](LICENSE).
