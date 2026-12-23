"""Contract tests for provider protocols, golden dataset schema, and Pydantic models."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import jsonschema
import pytest
from pydantic import ValidationError

from voxscholar.api.schemas import (
    DocumentDeleteResponse,
    ResearchQueryRequest,
    WSClientPing,
    WSClientSessionStart,
    WSClientTextFallback,
    WSServerSessionAck,
    WSServerTTSCancel,
)
from voxscholar.providers.base import (
    EmbeddingProvider,
    ExternalSearchProvider,
    LLMProvider,
    STTProvider,
    TTSProvider,
)
from voxscholar.providers.embedding.mock import MockEmbeddingProvider
from voxscholar.providers.llm.mock import MockLLMProvider
from voxscholar.providers.search.mock import MockSearchProvider
from voxscholar.providers.stt.mock import MockSTTProvider
from voxscholar.providers.tts.mock import MockTTSProvider
from voxscholar.storage.repository import DocumentStore, InMemoryDocumentStore

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.contract
def test_mock_providers_and_store_conform_to_runtime_protocols() -> None:
    assert isinstance(MockLLMProvider(), LLMProvider)
    assert isinstance(MockEmbeddingProvider(), EmbeddingProvider)
    assert isinstance(MockSTTProvider(), STTProvider)
    assert isinstance(MockTTSProvider(), TTSProvider)
    assert isinstance(MockSearchProvider(), ExternalSearchProvider)
    assert isinstance(InMemoryDocumentStore(), DocumentStore)


@pytest.mark.contract
def test_golden_dataset_validates_against_json_schema() -> None:
    schema_path = REPO_ROOT / "evals" / "golden_dataset.schema.json"
    dataset_path = REPO_ROOT / "evals" / "golden_dataset.json"

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    assert isinstance(dataset, list)
    assert len(dataset) >= 1

    validator = jsonschema.Draft202012Validator(schema)
    for case in dataset:
        errors = list(validator.iter_errors(case))
        assert not errors, f"Case {case.get('id')} failed schema: {[e.message for e in errors]}"


@pytest.mark.contract
def test_golden_dataset_source_docs_exist_in_fixtures() -> None:
    dataset_path = REPO_ROOT / "evals" / "golden_dataset.json"
    fixtures_dir = REPO_ROOT / "evals" / "fixtures"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    for case in dataset:
        for fname in case["source_docs"]:
            assert (fixtures_dir / fname).is_file(), f"Missing fixture {fname} for {case['id']}"


@pytest.mark.contract
def test_pydantic_schemas_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ResearchQueryRequest(query="hello", unexpected_field="boom")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        DocumentDeleteResponse(doc_id=uuid4(), deleted=False, extra_key=1)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        WSClientSessionStart(ts=0, bogus=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        WSClientPing(seq=1, ts=0, extra="nope")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        WSClientTextFallback(text="hi", ts=0, unknown=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        WSServerSessionAck(session_id=uuid4(), ts=0, extra=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        WSServerTTSCancel(
            cancelled_turn_id=0,
            cancelled_generation_id=0,
            min_valid_generation_id=0,
            ts=0,
            forbidden=1,  # type: ignore[call-arg]
        )
