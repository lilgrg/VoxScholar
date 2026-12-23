"""Shared pytest fixtures for VoxScholar tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from voxscholar.agent.engine import ResearchEngine
from voxscholar.config import Settings
from voxscholar.ingestion.pipeline import DocumentIngestor
from voxscholar.main import create_app
from voxscholar.providers.embedding.mock import MockEmbeddingProvider
from voxscholar.providers.llm.mock import MockLLMProvider
from voxscholar.providers.search.mock import MockSearchProvider
from voxscholar.providers.stt.mock import MockSTTProvider
from voxscholar.providers.tts.mock import MockTTSProvider
from voxscholar.storage.repository import InMemoryDocumentStore


@pytest.fixture
def test_settings() -> Settings:
    """Isolated zero-dependency settings for deterministic tests."""
    return Settings(
        APP_ENV="development",
        LOG_LEVEL="WARNING",
        STORAGE_BACKEND="memory",
        LLM_PROVIDER="mock",
        EMBEDDING_PROVIDER="mock",
        EMBEDDING_DIM=768,
        STT_PROVIDER="mock",
        TTS_PROVIDER="mock",
        SEARCH_PROVIDER="none",
        MAX_CRITIC_LOOPS=2,
        EXTERNAL_SEARCH_TIMEOUT_S=0.2,
    )


@pytest.fixture
def store() -> InMemoryDocumentStore:
    """Fresh in-memory document store."""
    return InMemoryDocumentStore()


@pytest.fixture
def mock_llm() -> MockLLMProvider:
    return MockLLMProvider()


@pytest.fixture
def mock_embedding() -> MockEmbeddingProvider:
    return MockEmbeddingProvider(dim=768)


@pytest.fixture
def mock_stt() -> MockSTTProvider:
    return MockSTTProvider()


@pytest.fixture
def mock_tts() -> MockTTSProvider:
    return MockTTSProvider()


@pytest.fixture
def mock_search() -> MockSearchProvider:
    return MockSearchProvider()


@pytest.fixture
def ingestor(
    store: InMemoryDocumentStore,
    mock_embedding: MockEmbeddingProvider,
) -> DocumentIngestor:
    return DocumentIngestor(store=store, embedding_provider=mock_embedding)


@pytest.fixture
def engine(
    store: InMemoryDocumentStore,
    mock_llm: MockLLMProvider,
    mock_embedding: MockEmbeddingProvider,
    mock_search: MockSearchProvider,
) -> ResearchEngine:
    return ResearchEngine(
        store=store,
        llm=mock_llm,
        embedding=mock_embedding,
        search=mock_search,
        external_search_timeout_s=0.2,
    )


@pytest.fixture
def client(test_settings: Settings) -> Iterator[TestClient]:
    """FastAPI TestClient with lifespan started and isolated in-memory state."""
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client
