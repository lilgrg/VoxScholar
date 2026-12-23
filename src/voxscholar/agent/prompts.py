"""Prompt builders formatting structured evidence blocks for the research nodes."""

from __future__ import annotations

from voxscholar.providers.base import SearchHit
from voxscholar.storage.models import ParentContext


def format_evidence_blocks(
    local_contexts: list[ParentContext],
    external_hits: list[SearchHit],
) -> str:
    """Serialize retrieved local and external sources into explicit evidence blocks."""
    blocks: list[str] = []
    for idx, ctx in enumerate(local_contexts, start=1):
        sec = ctx.section_title.replace("]", "").strip() if ctx.section_title else "Section"
        blocks.append(
            f"[EVIDENCE id=L{idx} source={ctx.filename} page={ctx.page_number} section={sec}]\n"
            f"{ctx.content.strip()}"
        )
    for idx, hit in enumerate(external_hits, start=1):
        arxiv_id = hit.metadata.get("arxiv_id") or hit.title
        blocks.append(
            f"[EVIDENCE id=E{idx} source=arXiv:{arxiv_id} page={hit.page_number} section=Abstract]\n"
            f"{hit.snippet.strip()}"
        )
    if not blocks:
        return "---NO_EVIDENCE---\n---END_EVIDENCE---"
    return "\n\n".join(blocks) + "\n---END_EVIDENCE---"


def build_planner_prompt(query: str) -> str:
    """Prompt asking the LLM to decompose ``query`` into 2-6 focused sub-queries."""
    return (
        "TASK: PLAN\n"
        "Decompose the user query into 2 to 6 focused retrieval sub-queries. "
        'Return strict JSON: {"sub_queries": ["..."]}.\n'
        f"QUERY: {query}"
    )


def build_critic_prompt(
    query: str,
    local_contexts: list[ParentContext],
    external_hits: list[SearchHit],
) -> str:
    """Prompt asking the Critic node to evaluate coverage and contradictions."""
    evidence = format_evidence_blocks(local_contexts, external_hits)
    return (
        "TASK: CRITIC\n"
        "Assess whether the evidence below suffices to answer the query and detect "
        "any numeric or factual contradictions between distinct sources. "
        "Return strict JSON with keys: answerability, sufficient, gaps, "
        "follow_up_queries, contradictions.\n"
        f"QUERY: {query}\n\n"
        f"{evidence}"
    )


def build_synthesizer_prompt(
    query: str,
    local_contexts: list[ParentContext],
    external_hits: list[SearchHit],
) -> str:
    """Prompt asking the Synthesizer node for dual spoken + Markdown outputs."""
    evidence = format_evidence_blocks(local_contexts, external_hits)
    return (
        "TASK: SYNTHESIZE\n"
        "Produce a dual response strictly grounded in the evidence below:\n"
        "1. spoken_brief: concise plain English (zero Markdown symbols).\n"
        "2. research_memo: structured Markdown with inline [filename, p. X] citations.\n"
        'If evidence is insufficient, set answerability="unanswerable" and abstain.\n'
        "Return strict JSON with keys: answerability, spoken_brief, research_memo, contradictions.\n"
        f"QUERY: {query}\n\n"
        f"{evidence}"
    )
