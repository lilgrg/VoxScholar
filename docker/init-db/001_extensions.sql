-- ============================================================================
-- VoxScholar (doc-pilot-research) — PostgreSQL 16 Required Extensions & Schema
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Dedicated schema for LangGraph PostgresSaver checkpoint tables
CREATE SCHEMA IF NOT EXISTS langgraph;
