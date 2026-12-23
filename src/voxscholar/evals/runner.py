"""Golden dataset evaluation runner: ``python -m voxscholar.evals.runner``."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voxscholar.agent.engine import ResearchEngine
from voxscholar.config import Settings
from voxscholar.evals.validators import validate_citations, validate_tts_buffer
from voxscholar.ingestion.pipeline import DocumentIngestor
from voxscholar.providers.factory import build_providers
from voxscholar.storage.repository import InMemoryDocumentStore


@dataclass(slots=True)
class EvalCaseResult:
    """Single golden test-case evaluation outcome."""

    case_id: str
    category: str
    passed: bool
    answerability: str
    spoken_clean: bool
    citations_valid: bool
    keyword_hits: int
    keyword_total: int
    contradiction_found: bool
    latency_ms: int
    notes: list[str] = field(default_factory=list)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


async def run_eval(
    *,
    dataset_path: Path | None = None,
    fixtures_dir: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Ingest golden fixtures and evaluate all cases against the configured pipeline."""
    root = _default_repo_root()
    ds_path = dataset_path or (root / "evals" / "golden_dataset.json")
    fx_dir = fixtures_dir or (root / "evals" / "fixtures")
    cfg = settings or Settings(
        STORAGE_BACKEND="memory",
        LLM_PROVIDER="mock",
        EMBEDDING_PROVIDER="mock",
        STT_PROVIDER="mock",
        TTS_PROVIDER="mock",
        SEARCH_PROVIDER="none",
    )

    cases: list[dict[str, Any]] = json.loads(ds_path.read_text(encoding="utf-8"))
    store = InMemoryDocumentStore()
    providers = build_providers(cfg)
    ingestor = DocumentIngestor(store=store, embedding_provider=providers.embedding)
    engine = ResearchEngine(
        store=store,
        llm=providers.llm,
        embedding=providers.embedding,
        search=providers.search,
        external_search_timeout_s=cfg.EXTERNAL_SEARCH_TIMEOUT_S,
        default_max_critic_loops=cfg.MAX_CRITIC_LOOPS,
    )

    for fx_file in sorted(fx_dir.glob("*.md")):
        await ingestor.ingest_bytes(fx_file.name, fx_file.read_bytes(), collection="evals")

    results: list[EvalCaseResult] = []
    for case in cases:
        res = await engine.run(
            case["query"],
            collection="evals",
            enable_external_search=bool(case.get("allow_external_search", False)),
            max_critic_loops=cfg.MAX_CRITIC_LOOPS,
        )
        notes: list[str] = []
        spoken_clean, offending = validate_tts_buffer(res.spoken_brief)
        if not spoken_clean:
            notes.append(f"forbidden TTS chars: {offending}")

        citations_valid, bad_cites = validate_citations(res.research_memo, res.citations)
        if not citations_valid:
            notes.append(f"unverified citations: {bad_cites}")

        behavior = case.get("expected_behavior")
        combined_text = f"{res.spoken_brief} {res.research_memo}".lower()
        keywords: list[str] = list(case.get("must_contain_keywords", []))
        kw_hits = sum(1 for kw in keywords if kw.lower() in combined_text)
        contradiction_found = len(res.contradictions) > 0

        passed = spoken_clean and citations_valid
        if behavior == "abstain_insufficient_evidence":
            if res.answerability != "unanswerable":
                passed = False
                notes.append(f"expected unanswerable, got {res.answerability}")
            for bad_claim in case.get("must_not_claim", []):
                if bad_claim.lower() in combined_text:
                    passed = False
                    notes.append(f"hallucinated forbidden claim: {bad_claim}")
        else:
            if res.answerability == "unanswerable":
                passed = False
                notes.append("falsely abstained on answerable query")
            if kw_hits < len(keywords):
                missing = [kw for kw in keywords if kw.lower() not in combined_text]
                notes.append(f"missing keywords: {missing}")
                passed = False
            if behavior == "flag_contradiction" and not contradiction_found:
                passed = False
                notes.append("expected contradiction flag but none emitted")

        results.append(
            EvalCaseResult(
                case_id=str(case["id"]),
                category=str(case["category"]),
                passed=passed,
                answerability=res.answerability,
                spoken_clean=spoken_clean,
                citations_valid=citations_valid,
                keyword_hits=kw_hits,
                keyword_total=len(keywords),
                contradiction_found=contradiction_found,
                latency_ms=res.latency_ms.total,
                notes=notes,
            )
        )

    passed_count = sum(1 for r in results if r.passed)
    tts_clean_count = sum(1 for r in results if r.spoken_clean)
    cite_valid_count = sum(1 for r in results if r.citations_valid)
    summary = {
        "total": len(results),
        "passed": passed_count,
        "pass_rate": round(passed_count / max(1, len(results)), 4),
        "tts_clean_rate": round(tts_clean_count / max(1, len(results)), 4),
        "citation_validity_rate": round(cite_valid_count / max(1, len(results)), 4),
        "cases": [
            {
                "id": r.case_id,
                "category": r.category,
                "passed": r.passed,
                "answerability": r.answerability,
                "spoken_clean": r.spoken_clean,
                "citations_valid": r.citations_valid,
                "keywords": f"{r.keyword_hits}/{r.keyword_total}",
                "contradiction_found": r.contradiction_found,
                "latency_ms": r.latency_ms,
                "notes": r.notes,
            }
            for r in results
        ],
    }
    return summary


def main() -> int:
    summary = asyncio.run(run_eval())
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
