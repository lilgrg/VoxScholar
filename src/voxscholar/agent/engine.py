"""Deep multi-agent research engine implementing VoxScholar's grounded loop.

Flow:
    Router/Ack -> Planner (2-6 sub-queries) -> Parallel Hybrid Local + Bounded
    External Search -> Critic (gap & contradiction detection, retry_count <= 2)
    -> Dual Synthesizer -> SpeechSanitizer -> CitationValidator.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Literal
from uuid import UUID

from voxscholar.agent.citations import validate_and_strip_citations
from voxscholar.agent.prompts import (
    build_critic_prompt,
    build_planner_prompt,
    build_synthesizer_prompt,
)
from voxscholar.agent.state import ContradictionRecord, LatencyBreakdown, ResearchResult
from voxscholar.observability.logging import get_logger
from voxscholar.observability.metrics import metrics_registry
from voxscholar.observability.tracing import start_span
from voxscholar.providers.base import (
    EmbeddingProvider,
    ExternalSearchProvider,
    LLMProvider,
    SearchHit,
)
from voxscholar.storage.models import ParentContext
from voxscholar.storage.repository import DocumentStore
from voxscholar.voice.router_ack import classify_query
from voxscholar.voice.speech_sanitizer import sanitize_for_tts, validate_tts_buffer

_logger = get_logger("voxscholar.agent")


def _safe_json_loads(raw: str) -> dict[str, Any]:
    """Parse JSON defensively even if an LLM wraps output in code fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").lstrip("json").strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def _parse_contradictions(raw_items: Any) -> list[ContradictionRecord]:
    if not isinstance(raw_items, list):
        return []
    out: list[ContradictionRecord] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity", "medium")).lower()
        sev_lit: Literal["low", "medium", "high"] = (
            severity if severity in {"low", "medium", "high"} else "medium"  # type: ignore[assignment]
        )
        topic = str(item.get("topic", "Conflicting claims")).strip()
        claim_a = str(item.get("claim_a", "")).strip()
        claim_b = str(item.get("claim_b", "")).strip()
        if claim_a and claim_b:
            out.append(
                ContradictionRecord(topic=topic, claim_a=claim_a, claim_b=claim_b, severity=sev_lit)
            )
    return out


class ResearchEngine:
    """Bounded, grounded, citation-verified research orchestrator."""

    def __init__(
        self,
        store: DocumentStore,
        llm: LLMProvider,
        embedding: EmbeddingProvider,
        search: ExternalSearchProvider | None = None,
        *,
        external_search_timeout_s: float = 4.0,
        external_search_max_results: int = 5,
        default_max_critic_loops: int = 2,
    ) -> None:
        self._store = store
        self._llm = llm
        self._embedding = embedding
        self._search = search
        self._external_timeout_s = external_search_timeout_s
        self._external_max_results = external_search_max_results
        self._default_max_critic_loops = max(0, min(2, default_max_critic_loops))

    async def _retrieve_parallel(
        self,
        sub_queries: list[str],
        *,
        doc_ids: list[UUID] | None,
        collection: str | None,
        enable_external_search: bool,
    ) -> tuple[list[ParentContext], list[SearchHit]]:
        async def _local_one(q: str) -> list[ParentContext]:
            vec = await self._embedding.embed_query(q)
            return await self._store.hybrid_search(
                q,
                vec,
                top_k=5,
                doc_ids=doc_ids,
                collection=collection,
            )

        async def _external_one(q: str) -> list[SearchHit]:
            if not enable_external_search or self._search is None:
                return []
            try:
                return await asyncio.wait_for(
                    self._search.search(q, max_results=self._external_max_results),
                    timeout=self._external_timeout_s,
                )
            except (TimeoutError, Exception) as exc:
                _logger.warning("external_search_degraded", query=q, error=str(exc))
                return []

        local_tasks = [_local_one(q) for q in sub_queries]
        ext_task = _external_one(sub_queries[0]) if sub_queries else None

        gather_items = await asyncio.gather(
            *local_tasks,
            *([] if ext_task is None else [ext_task]),
        )
        local_lists = gather_items[: len(local_tasks)]
        external_hits: list[SearchHit] = gather_items[-1] if ext_task is not None else []

        # Deduplicate parent contexts keeping highest fused score
        by_parent: dict[UUID, ParentContext] = {}
        for ctx_list in local_lists:
            for ctx in ctx_list:
                prev = by_parent.get(ctx.parent_chunk_id)
                if prev is None or ctx.score > prev.score:
                    by_parent[ctx.parent_chunk_id] = ctx
        merged_local = sorted(by_parent.values(), key=lambda c: c.score, reverse=True)
        return merged_local[:8], external_hits

    async def run(
        self,
        query: str,
        *,
        doc_ids: list[UUID] | None = None,
        collection: str | None = None,
        enable_external_search: bool = True,
        max_critic_loops: int | None = None,
    ) -> ResearchResult:
        """Execute a full bounded research turn and return verified dual outputs."""
        total_start = time.perf_counter()
        cap_loops = max(
            0,
            min(
                2, self._default_max_critic_loops if max_critic_loops is None else max_critic_loops
            ),
        )
        latency = LatencyBreakdown()

        with start_span("router_ack") as span:
            decision = classify_query(query)
            span.set_attribute("route", decision.route)

        if not decision.needs_research:
            spoken = sanitize_for_tts("Hello! Ask me anything about your uploaded documents.")
            clean, _ = validate_tts_buffer(spoken)
            latency.total = int((time.perf_counter() - total_start) * 1000)
            return ResearchResult(
                query=query,
                route=decision.route,
                ack_text=None,
                spoken_brief=spoken,
                research_memo=spoken,
                answerability="answered",
                spoken_brief_clean=clean,
                latency_ms=latency,
            )

        # 1. Planner (2-6 sub-queries)
        t0 = time.perf_counter()
        with start_span("langgraph.planner") as span:
            plan_raw = await self._llm.generate(build_planner_prompt(query), json_mode=True)
            plan_data = _safe_json_loads(plan_raw)
            raw_sqs = plan_data.get("sub_queries")
            sub_queries = (
                [str(s).strip() for s in raw_sqs if str(s).strip()]
                if isinstance(raw_sqs, list)
                else []
            )
            if not sub_queries:
                sub_queries = [query]
            sub_queries = sub_queries[:6]
            span.set_attribute("sub_query_count", len(sub_queries))
        latency.planner = int((time.perf_counter() - t0) * 1000)

        # 2. Parallel Retrieval + Bounded Critic Loop
        local_contexts: list[ParentContext] = []
        external_hits: list[SearchHit] = []
        contradictions: list[ContradictionRecord] = []
        critic_loops_used = 0
        answerability: Literal["answered", "partial", "unanswerable"] = "answered"
        active_queries = list(sub_queries)

        for loop_idx in range(cap_loops + 1):
            r0 = time.perf_counter()
            with start_span("langgraph.retriever", attributes={"loop": loop_idx}) as span:
                new_local, new_ext = await self._retrieve_parallel(
                    active_queries,
                    doc_ids=doc_ids,
                    collection=collection,
                    enable_external_search=enable_external_search and loop_idx == 0,
                )
                merged: dict[UUID, ParentContext] = {c.parent_chunk_id: c for c in local_contexts}
                for c in new_local:
                    prev = merged.get(c.parent_chunk_id)
                    if prev is None or c.score > prev.score:
                        merged[c.parent_chunk_id] = c
                local_contexts = sorted(merged.values(), key=lambda c: c.score, reverse=True)[:8]
                if new_ext:
                    external_hits = new_ext
                span.set_attribute("local_hits", len(local_contexts))
                span.set_attribute("external_hits", len(external_hits))
            latency.retrieval += int((time.perf_counter() - r0) * 1000)

            c0 = time.perf_counter()
            with start_span("langgraph.critic", attributes={"loop": loop_idx}) as span:
                critic_raw = await self._llm.generate(
                    build_critic_prompt(query, local_contexts, external_hits),
                    json_mode=True,
                )
                critic_data = _safe_json_loads(critic_raw)
                raw_ans = str(critic_data.get("answerability", "answered")).lower()
                if raw_ans in {"answered", "partial", "unanswerable"}:
                    answerability = raw_ans  # type: ignore[assignment]
                contradictions = _parse_contradictions(critic_data.get("contradictions"))
                sufficient = bool(critic_data.get("sufficient", True))
                follow_ups = critic_data.get("follow_up_queries")
                next_queries = (
                    [str(s).strip() for s in follow_ups if str(s).strip()]
                    if isinstance(follow_ups, list)
                    else []
                )
                span.set_attribute("answerability", answerability)
                span.set_attribute("sufficient", sufficient)
                span.set_attribute("contradictions", len(contradictions))
            latency.critic += int((time.perf_counter() - c0) * 1000)

            if sufficient or not next_queries or loop_idx >= cap_loops:
                break
            critic_loops_used += 1
            active_queries = next_queries[:3]

        # 3. Dual Synthesizer
        s0 = time.perf_counter()
        with start_span("langgraph.synthesizer") as span:
            synth_raw = await self._llm.generate(
                build_synthesizer_prompt(query, local_contexts, external_hits),
                json_mode=True,
            )
            synth_data = _safe_json_loads(synth_raw)
            raw_ans = str(synth_data.get("answerability", answerability)).lower()
            if raw_ans in {"answered", "partial", "unanswerable"}:
                answerability = raw_ans  # type: ignore[assignment]
            raw_spoken = str(synth_data.get("spoken_brief", "")).strip()
            raw_memo = str(synth_data.get("research_memo", "")).strip()
            synth_contradictions = _parse_contradictions(synth_data.get("contradictions"))
            if synth_contradictions:
                contradictions = synth_contradictions
            span.set_attribute("answerability", answerability)
        latency.synthesizer = int((time.perf_counter() - s0) * 1000)

        # 4. SpeechSanitizer + CitationValidator
        with start_span("speech_sanitizer") as span:
            spoken_brief = sanitize_for_tts(raw_spoken or raw_memo)
            spoken_clean, offending = validate_tts_buffer(spoken_brief)
            span.set_attribute("clean", spoken_clean)
            if offending:
                _logger.warning("tts_buffer_sanitization_residual", offending=offending)

        verified_memo, verified_citations = validate_and_strip_citations(
            raw_memo or spoken_brief,
            local_contexts,
            external_hits,
        )

        # Unanswerable queries must never claim citations.
        if answerability == "unanswerable":
            verified_citations = []

        latency.total = int((time.perf_counter() - total_start) * 1000)
        metrics_registry.inc("research_turns_total")
        metrics_registry.observe_ms("research_turn_ms", float(latency.total))

        return ResearchResult(
            query=query,
            route=decision.route,
            ack_text=decision.ack_text,
            spoken_brief=spoken_brief,
            research_memo=verified_memo,
            citations=verified_citations,
            contradictions=contradictions,
            answerability=answerability,
            critic_loops_used=critic_loops_used,
            spoken_brief_clean=spoken_clean,
            latency_ms=latency,
            sub_queries=sub_queries,
            retrieved_contexts=local_contexts,
            external_hits=external_hits,
        )
