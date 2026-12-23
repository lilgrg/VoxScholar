"""Integration tests for REST endpoints and bounded ResearchEngine behavior."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from voxscholar.agent.engine import ResearchEngine
from voxscholar.ingestion.pipeline import DocumentIngestor
from voxscholar.providers.embedding.mock import MockEmbeddingProvider
from voxscholar.providers.search.mock import MockSearchProvider
from voxscholar.storage.repository import InMemoryDocumentStore
from voxscholar.voice.speech_sanitizer import validate_tts_buffer


class _AlwaysInsufficientLLM:
    """Stub LLM that always requests follow-up queries to test critic retry cap."""

    def __init__(self) -> None:
        self.critic_calls = 0

    @property
    def model_name(self) -> str:
        return "stub-loop-llm"

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> str:
        _ = system_prompt, temperature, max_tokens, json_mode
        if "TASK: PLAN" in prompt:
            return json.dumps({"sub_queries": ["q1", "q2"]})
        if "TASK: CRITIC" in prompt:
            self.critic_calls += 1
            return json.dumps(
                {
                    "answerability": "partial",
                    "sufficient": False,
                    "gaps": ["missing detail"],
                    "follow_up_queries": [f"follow up {self.critic_calls}"],
                    "contradictions": [],
                }
            )
        return json.dumps(
            {
                "answerability": "partial",
                "spoken_brief": "Partial evidence was found.",
                "research_memo": "## Summary\nPartial evidence was found.",
                "contradictions": [],
            }
        )

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> AsyncIterator[str]:
        yield await self.generate(prompt, system_prompt=system_prompt, temperature=temperature)


@pytest.mark.integration
def test_health_live_and_ready_endpoints(client: TestClient) -> None:
    live = client.get("/api/v1/health/live")
    assert live.status_code == 200
    assert live.json()["status"] == "ok"
    assert live.json()["uptime_seconds"] >= 0

    ready = client.get("/api/v1/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["checks"]["storage"]["ok"] is True
    assert body["checks"]["embedding_dim"] == 768


@pytest.mark.integration
def test_document_ingest_list_detail_and_idempotent_delete(client: TestClient) -> None:
    content = (
        b"# Hierarchical Chunking Parameters\n"
        b"Child chunks target 384 tokens with a sliding window overlap capped at 64 tokens.\n"
    )
    ingest_res = client.post(
        "/api/v1/documents/ingest",
        files={"file": ("rag_pipeline_rfc.md", content, "text/markdown")},
        data={"collection": "default"},
    )
    assert ingest_res.status_code == 200
    ingest_body = ingest_res.json()
    doc_id = ingest_body["doc_id"]
    assert ingest_body["status"] == "completed"
    assert ingest_body["stats"]["parent_chunks"] >= 1
    assert ingest_body["stats"]["child_chunks"] >= 1

    # Duplicate upload deduplicates cleanly
    dup_res = client.post(
        "/api/v1/documents/ingest",
        files={"file": ("rag_pipeline_rfc.md", content, "text/markdown")},
    )
    assert dup_res.status_code == 200
    assert dup_res.json()["doc_id"] == doc_id

    # List documents
    list_res = client.get("/api/v1/documents")
    assert list_res.status_code == 200
    list_body = list_res.json()
    assert list_body["pagination"]["total"] == 1
    assert list_body["items"][0]["doc_id"] == doc_id

    # Detail
    detail_res = client.get(f"/api/v1/documents/{doc_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["filename"] == "rag_pipeline_rfc.md"
    assert len(detail_res.json()["sections"]) >= 1

    # Delete once -> 200 deleted: true
    del1 = client.delete(f"/api/v1/documents/{doc_id}")
    assert del1.status_code == 200
    assert del1.json()["deleted"] is True
    assert del1.json()["deleted_parent_chunks"] >= 1

    # Delete again -> idempotent 200 deleted: false
    del2 = client.delete(f"/api/v1/documents/{doc_id}")
    assert del2.status_code == 200
    assert del2.json()["deleted"] is False
    assert del2.json()["deleted_parent_chunks"] == 0
    assert del2.json()["deleted_child_chunks"] == 0

    # Delete nonexistent random UUID -> 200 deleted: false
    del_missing = client.delete(f"/api/v1/documents/{uuid4()}")
    assert del_missing.status_code == 200
    assert del_missing.json()["deleted"] is False


@pytest.mark.integration
def test_research_query_dual_output_and_clean_speech(client: TestClient) -> None:
    content = (
        b"# Hierarchical Chunking Parameters\n"
        b"Child chunks target 384 tokens with a sliding window overlap capped at 64 tokens.\n"
    )
    ingest_res = client.post(
        "/api/v1/documents/ingest",
        files={"file": ("rag_pipeline_rfc.md", content, "text/markdown")},
    )
    assert ingest_res.status_code == 200

    res = client.post(
        "/api/v1/research/query",
        json={
            "query": "What is the maximum child-chunk overlap token count?",
            "enable_external_search": False,
            "include_debug_trace": True,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["answerability"] in {"answered", "partial"}
    assert body["spoken_brief_clean"] is True
    assert validate_tts_buffer(body["spoken_brief"]) == (True, [])
    assert body["critic_loops_used"] <= 2
    assert "64" in body["research_memo"]
    assert len(body["citations"]) >= 1
    assert body["sub_queries"] is not None
    assert len(body["sub_queries"]) >= 2

    # Session turn persisted
    session_id = body["session_id"]
    turns = client.get(f"/api/v1/sessions/{session_id}/turns")
    assert turns.status_code == 200
    assert turns.json()["pagination"]["total"] == 1


@pytest.mark.integration
async def test_critic_retry_loop_is_capped_at_two(
    store: InMemoryDocumentStore,
    mock_embedding: MockEmbeddingProvider,
) -> None:
    stub_llm = _AlwaysInsufficientLLM()
    engine = ResearchEngine(
        store=store,
        llm=stub_llm,
        embedding=mock_embedding,
        default_max_critic_loops=5,  # Engine must clamp to <= 2
    )
    result = await engine.run("Compare A and B across the docs", enable_external_search=False)
    assert result.critic_loops_used == 2
    assert stub_llm.critic_calls == 3  # initial + 2 retries


@pytest.mark.integration
async def test_external_search_timeout_degrades_gracefully(
    store: InMemoryDocumentStore,
    ingestor: DocumentIngestor,
    mock_embedding: MockEmbeddingProvider,
) -> None:
    from voxscholar.providers.llm.mock import MockLLMProvider

    await ingestor.ingest_bytes(
        "rag_pipeline_rfc.md",
        b"# Embedding Config\n"
        b"The canonical embedding model is BAAI/bge-base-en-v1.5 with 768 dimensions.\n",
    )
    slow_search = MockSearchProvider(delay_s=1.0)
    engine = ResearchEngine(
        store=store,
        llm=MockLLMProvider(),
        embedding=mock_embedding,
        search=slow_search,
        external_search_timeout_s=0.05,
    )
    result = await engine.run(
        "Which canonical embedding model and dimension are specified?",
        enable_external_search=True,
    )
    assert result.external_hits == []
    assert result.answerability in {"answered", "partial"}
    assert "768" in result.research_memo
